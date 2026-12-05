package translation

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Preserve typed regions as owned occurrence leaves, including beneath Boolean composition.
func TestOpaqueFallback(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64, Nullable: true})
	column := &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64, Nullable: true}
	value := semantics.NewInteger(semantics.Int64Type, 18).ToGenericValue()
	for _, source := range []*planpb.Expr{
		{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: &planpb.BinaryRangeExpr{ColumnInfo: column, LowerValue: value, UpperValue: semantics.NewInteger(semantics.Int64Type, 21).ToGenericValue(), LowerInclusive: true}}},
		{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: column, Op: planpb.OpType_GreaterThan, Value: value}}},
		{Expr: &planpb.Expr_CompareExpr{CompareExpr: &planpb.CompareExpr{LeftColumnInfo: column, RightColumnInfo: column, Op: planpb.OpType_Equal}}},
	} {
		original := proto.Clone(source)
		result, err := translator.FromExpr(source, nil)
		require.NoError(t, err)
		require.Equal(t, expressions.OpaqueKind, result.Kind())
		require.True(t, result.Type().Equal(semantics.BoolTypeNullable))
		require.Empty(t, result.Children())
		another, err := translator.FromExpr(source, semantics.BoolTypeNullable)
		require.NoError(t, err)
		require.False(t, result.Equal(another))
		rebuilt, err := result.WithChildren(nil)
		require.NoError(t, err)
		require.Same(t, result, rebuilt)
		parent := &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: source}}}
		logical, err := translator.FromExpr(parent, nil)
		require.NoError(t, err)
		require.Equal(t, expressions.OpaqueKind, logical.ChildAt(0).Kind())
		source.Reset()
		exported, err := result.ToExpr()
		require.NoError(t, err)
		require.True(t, proto.Equal(original, exported))
		exported.Reset()
		again, err := result.ToExpr()
		require.NoError(t, err)
		require.True(t, proto.Equal(original, again))
	}
}

// A supplied Type alone cannot admit an unknown function, scoped reference or unknown typing metadata.
func TestOpaqueFallbackRefusals(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64})
	rangeExpr := &planpb.BinaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64, NestedPath: []string{"x"}}, LowerValue: semantics.NewInteger(semantics.Int64Type, 1).ToGenericValue(), UpperValue: semantics.NewInteger(semantics.Int64Type, 2).ToGenericValue()}
	for _, source := range []*planpb.Expr{
		{Expr: &planpb.Expr_CallExpr{CallExpr: &planpb.CallExpr{FunctionName: "unknown"}}},
		{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: rangeExpr}},
	} {
		result, err := translator.FromExpr(source, semantics.BoolType)
		require.Nil(t, result)
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	}
	rangeExpr.ColumnInfo.NestedPath = nil
	rangeExpr.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
	result, err := translator.FromExpr(&planpb.Expr{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: rangeExpr}}, nil)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
}

// Ambiguity shares the unsupported sentinel but must propagate rather than silently becoming opaque.
func TestOpaqueFallbackPreservesCatalogFailure(t *testing.T) {
	metadata := functions.NewFunctionMetadata(functions.NewFunctionSignature([]*semantics.Type{semantics.Int64Type, semantics.Int64Type}, semantics.BoolType), "equal", utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Some(functionutils.Equal), []functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull})
	catalog := functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{
		functions.DeclarationFromMetadata(functionutils.NewFunctionName("test", "first"), metadata),
		functions.DeclarationFromMetadata(functionutils.NewFunctionName("test", "second"), metadata),
	})
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64})
	translator.functions = functioncontext.NewFunctionContext(catalog, nil)
	source := &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64}, Op: planpb.OpType_Equal, Value: semantics.NewInteger(semantics.Int64Type, 18).ToGenericValue()}}}
	result, err := translator.FromExpr(source, nil)
	require.Nil(t, result)
	var lookup *functioncontext.CatalogError
	require.ErrorAs(t, err, &lookup)
	require.Equal(t, functioncontext.AmbiguousLookup, lookup.Category())
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
}
