package translation

import (
	"errors"
	"strconv"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Builds a native named call with ordered operands.
func nativeCall(name string, arguments ...*planpb.Expr) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_CallExpr{CallExpr: &planpb.CallExpr{FunctionName: name, FunctionParameters: arguments}}}
}

// Resolve generic result bounds and effective nullability without invoking an evaluator or exposing children.
func TestTranslateNamedCall(t *testing.T) {
	text := declarations.NewParameterizedTypeSignature(semantics.NewVarCharType(nil, false), []declarations.TypeSignatureParameter{declarations.VariableParameter("n")}, false)
	definition := declarations.NewFunctionDeclaration(functionutils.NewFunctionName(NativeFunctionNamespace, "identity"),
		declarations.NewDeclarationSignature([]*declarations.TypeSignature{text}, text), "identity", utils.Optional[functionutils.BuiltInFunctionName]{},
		utils.Optional[functionutils.OperatorType]{}, []functionutils.NullPolicy{functionutils.PropagateNull})
	for _, bound := range []uint64{32, 64} {
		for _, nullable := range []bool{false, true} {
			translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "text", DataType: schemapb.DataType_VarChar, Nullable: nullable,
				TypeParams: []*commonpb.KeyValuePair{{Key: "max_length", Value: strconv.FormatUint(bound, 10)}}})
			translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{definition}), nil)
			column := &planpb.Expr{Expr: &planpb.Expr_ColumnExpr{ColumnExpr: &planpb.ColumnExpr{Info: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_VarChar, Nullable: nullable}}}}
			source := nativeCall("identity", nativeCall("identity", column))
			snapshot := proto.Clone(source)
			typ := semantics.NewVarCharType(&bound, nullable)
			result, err := translator.FromExpr(source, typ)
			require.NoError(t, err)
			require.Equal(t, expressions.OpaqueKind, result.Kind())
			require.True(t, result.Type().Equal(typ))
			require.Zero(t, result.ChildCount())
			require.True(t, proto.Equal(snapshot, source))
			if assertions.Enabled {
				require.Panics(t, func() { _, _ = translator.FromExpr(source, typ.WithNullability(!nullable)) })
			}
			// A known scalar result cannot acquire Boolean semantics from its parent.
			parent := &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: source}}}
			failed, err := translator.FromExpr(parent, nil)
			require.Nil(t, failed)
			require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
			column.GetColumnExpr().Info.Reset()
			source.Reset()
			exported, err := result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(snapshot, exported))
			proto.Clone(exported).(*planpb.Expr).GetCallExpr().FunctionParameters[0].Reset()
			exported, err = result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(snapshot, exported))
		}
	}
}

// Use Boolean context only for unresolved calls, retaining stronger registered Types and scalar refusal.
func TestCallContextTyping(t *testing.T) {
	translator := referenceTranslator(t)
	known := functions.DeclarationFromMetadata(functionutils.NewFunctionName(NativeFunctionNamespace, "known"), functions.NewFunctionMetadata(
		functions.NewFunctionSignature(nil, semantics.BoolType), "known", utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Optional[functionutils.OperatorType]{}, nil))
	translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{known}), nil)
	// The second fixture lacks an argument Type: the enclosing call can still be kept as a Boolean region.
	for _, unknown := range []*planpb.Expr{nativeCall("unknown"), nativeCall("unknown", nativeCall("untyped_argument"))} {
		source := &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: planpb.BinaryExpr_LogicalAnd, Left: nativeCall("known"), Right: unknown}}}
		result, err := translator.FromExpr(source, semantics.BoolTypeNullable)
		require.NoError(t, err)
		require.True(t, result.ChildAt(0).Type().Equal(semantics.BoolType))
		require.True(t, result.ChildAt(1).Type().Equal(semantics.BoolTypeNullable))
		require.Zero(t, result.ChildAt(1).ChildCount())
		result, err = translator.FromExpr(unknown, nil)
		require.Nil(t, result)
		var unavailable *unavailableTypeError
		require.ErrorAs(t, err, &unavailable)
		result, err = translator.FromExpr(unknown, semantics.Int64Type)
		require.NoError(t, err)
		require.True(t, result.Type().Equal(semantics.Int64Type))
	}
}

// Preserve ambiguity and source failures even when an outer call has enough contextual typing to be opaque.
func TestCallTypingFailures(t *testing.T) {
	translator := referenceTranslator(t)
	name := functionutils.NewFunctionName(NativeFunctionNamespace, "ambiguous")
	parameter := declarations.NewParameterizedTypeSignature(semantics.Int64Type, nil, false)
	generic := declarations.NewFunctionDeclaration(name, declarations.NewDeclarationSignature([]*declarations.TypeSignature{parameter}, parameter), "", utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Optional[functionutils.OperatorType]{}, []functionutils.NullPolicy{functionutils.PropagateNull})
	fixed := functions.DeclarationFromMetadata(name, functions.NewFunctionMetadata(functions.NewFunctionSignature([]*semantics.Type{semantics.Int64Type}, semantics.Int64Type), "", utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Optional[functionutils.OperatorType]{}, []functionutils.NullPolicy{functionutils.PropagateNull}))
	translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{generic, fixed}), nil)
	ambiguous := nativeCall("ambiguous", arithmeticLiteral(semantics.NewInteger(semantics.Int64Type, 1)))
	for _, source := range []*planpb.Expr{ambiguous, nativeCall("outer", nativeCall("untyped"), ambiguous)} {
		result, err := translator.FromExpr(source, semantics.BoolTypeNullable)
		require.Nil(t, result)
		var lookup *functioncontext.CatalogError
		require.ErrorAs(t, err, &lookup)
		require.Equal(t, functioncontext.AmbiguousLookup, lookup.Category())
	}
	pending := nativeCall("pending")
	pending.IsTemplate = true
	result, err := translator.FromExpr(nativeCall("outer", pending), semantics.BoolTypeNullable)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	var unavailable *unavailableTypeError
	require.False(t, errors.As(err, &unavailable))
}
