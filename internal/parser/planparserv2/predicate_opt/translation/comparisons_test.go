package translation

import (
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

// Register native-compatible strict comparisons without evaluators, so translation cannot rely on evaluation.
func comparisonContext(operator functionutils.OperatorType, typ *semantics.Type) *functioncontext.FunctionContext {
	metadata := functions.NewFunctionMetadata(
		functions.NewFunctionSignature([]*semantics.Type{typ, typ}, semantics.BoolType),
		"comparison", utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Some(operator),
		[]functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull},
	)
	declaration := functions.DeclarationFromMetadata(functionutils.NewFunctionName("test", "comparison"), metadata)
	return functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{declaration}), nil)
}

// Verify explicit operator mapping, field-first ordering and effective typing without native export.
func TestTranslateUnaryRange(t *testing.T) {
	bound := uint64(8)
	for _, test := range []struct {
		native   planpb.OpType
		operator functionutils.OperatorType
		value    *semantics.Value
	}{
		{planpb.OpType_Equal, functionutils.Equal, semantics.NewInteger(semantics.Int64Type, 18)},
		{planpb.OpType_NotEqual, functionutils.NotEqual, semantics.NewInteger(semantics.Int64Type, 18)},
		{planpb.OpType_LessThan, functionutils.LessThan, semantics.NewInteger(semantics.Int64Type, 18)},
		{planpb.OpType_LessEqual, functionutils.LessThanOrEqual, semantics.NewInteger(semantics.Int64Type, 18)},
		{planpb.OpType_GreaterThan, functionutils.GreaterThan, semantics.NewInteger(semantics.Int64Type, 18)},
		{planpb.OpType_GreaterEqual, functionutils.GreaterThanOrEqual, semantics.NewFloat(semantics.Float32Type, 1.5)},
		{planpb.OpType_Equal, functionutils.Equal, semantics.NewBool(semantics.BoolType, true)},
		{planpb.OpType_NotEqual, functionutils.NotEqual, semantics.NewVarChar(semantics.NewVarCharType(&bound, false), "value")},
	} {
		t.Run(test.value.Type().String()+test.native.String(), func(t *testing.T) {
			field := &schemapb.FieldSchema{FieldID: 100, Name: "field", DataType: test.value.Type().Kind(), Nullable: true}
			if field.DataType == schemapb.DataType_VarChar {
				field.TypeParams = []*commonpb.KeyValuePair{{Key: "max_length", Value: "8"}}
			}
			translator := referenceTranslator(t, field)
			translator.functions = comparisonContext(test.operator, test.value.Type())
			node := &planpb.UnaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: field.DataType, Nullable: true}, Op: test.native, Value: test.value.ToGenericValue()}
			source := &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: node}}
			result, err := translator.FromExpr(source, semantics.BoolTypeNullable)
			require.NoError(t, err)
			call := result.(*expressions.CallExpression)
			require.True(t, call.Type().Equal(semantics.BoolTypeNullable))
			require.Equal(t, 2, call.ChildCount())
			reference := call.ChildAt(0).(*expressions.ReferenceExpression)
			require.True(t, reference.Type().Equal(test.value.Type().WithNullability(true)))
			require.True(t, call.ChildAt(1).(*expressions.LiteralExpression).Value().Equal(test.value))
			handle, err := translator.functions.ComparisonFunction(test.operator, reference.Type(), test.value.Type())
			require.NoError(t, err)
			require.True(t, handle.Equal(call.Handle()))
			require.False(t, call.Handle().Signature().ResultType().Nullable())
			if assertions.Enabled {
				require.Panics(t, func() { _, _ = translator.FromExpr(source, semantics.BoolType) })
			}
			node.ColumnInfo.FieldId = 999
			node.Value.Reset()
			require.Equal(t, int64(100), reference.FieldID())
			require.True(t, call.ChildAt(1).(*expressions.LiteralExpression).Value().Equal(test.value))
		})
	}
}

// Preserve capability errors and assert trusted comparison metadata in debug builds.
func TestUnaryRangeRefusals(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64})
	node := &planpb.UnaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64}, Op: planpb.OpType_GreaterThan, Value: semantics.NewInteger(semantics.Int64Type, 18).ToGenericValue()}
	result, err := translator.translateUnaryRange(node, nil)
	require.Nil(t, result)
	var lookup *functioncontext.CatalogError
	require.ErrorAs(t, err, &lookup)
	require.Equal(t, functioncontext.UnsupportedLookup, lookup.Category())
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	translator.functions = comparisonContext(functionutils.GreaterThan, semantics.Int64Type)
	unsupported := proto.Clone(node).(*planpb.UnaryRangeExpr)
	unsupported.Op = planpb.OpType(999)
	result, err = translator.translateUnaryRange(unsupported, nil)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	if assertions.Enabled {
		for _, edit := range []func(*planpb.UnaryRangeExpr){
			func(n *planpb.UnaryRangeExpr) { n.TemplateVariableName = "value" },
			func(n *planpb.UnaryRangeExpr) { n.ExtraValues = []*planpb.GenericValue{n.Value} },
			func(n *planpb.UnaryRangeExpr) { n.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01}) },
		} {
			copy := proto.Clone(node).(*planpb.UnaryRangeExpr)
			edit(copy)
			require.Panics(t, func() { _, _ = translator.translateUnaryRange(copy, nil) })
		}
	}
	translator = referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "flag", DataType: schemapb.DataType_Bool})
	translator.functions = comparisonContext(functionutils.GreaterThan, semantics.BoolType)
	node.ColumnInfo.DataType = schemapb.DataType_Bool
	node.Value = semantics.NewBool(semantics.BoolType, true).ToGenericValue()
	result, err = translator.translateUnaryRange(node, nil)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
}
