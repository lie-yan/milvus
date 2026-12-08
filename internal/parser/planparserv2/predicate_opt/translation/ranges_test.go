package translation

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Cover all endpoint mappings and retain equal inclusive intervals without simplification.
func TestTranslateBinaryRange(t *testing.T) {
	for _, test := range []struct {
		lowerInclusive, upperInclusive bool
		lowerOp, upperOp               functionutils.OperatorType
		lower, upper                   int64
	}{
		{false, false, functionutils.GreaterThan, functionutils.LessThan, 2, 8},
		{true, false, functionutils.GreaterThanOrEqual, functionutils.LessThan, 2, 8},
		{false, true, functionutils.GreaterThan, functionutils.LessThanOrEqual, 2, 8},
		{true, true, functionutils.GreaterThanOrEqual, functionutils.LessThanOrEqual, 2, 8},
		{true, true, functionutils.GreaterThanOrEqual, functionutils.LessThanOrEqual, 8, 8},
	} {
		translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64, Nullable: true})
		lower := arithmeticDeclaration("lower", test.lowerOp, semantics.Int64Type, semantics.Int64Type, semantics.BoolType)
		upper := arithmeticDeclaration("upper", test.upperOp, semantics.Int64Type, semantics.Int64Type, semantics.BoolType)
		translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{lower, upper}), nil)
		node := &planpb.BinaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64, Nullable: true}, LowerInclusive: test.lowerInclusive, UpperInclusive: test.upperInclusive, LowerValue: semantics.NewInteger(semantics.Int64Type, test.lower).GetGenericValue(), UpperValue: semantics.NewInteger(semantics.Int64Type, test.upper).GetGenericValue()}
		source := &planpb.Expr{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: node}}
		result, err := translator.FromExpr(source, semantics.BoolTypeNullable)
		require.NoError(t, err)
		and := result.(*expressions.LogicalExpression)
		require.Equal(t, expressions.And, and.Operator())
		require.True(t, and.Type().Equal(semantics.BoolTypeNullable))
		require.Same(t, and.ChildAt(0).ChildAt(0), and.ChildAt(1).ChildAt(0))
		for i, operator := range []functionutils.OperatorType{test.lowerOp, test.upperOp} {
			call := and.ChildAt(i).(*expressions.CallExpression)
			handle, err := translator.functions.ComparisonFunction(operator, semantics.Int64TypeNullable, semantics.Int64Type)
			require.NoError(t, err)
			require.True(t, handle.Equal(call.Handle()))
			require.Equal(t, []int64{test.lower, test.upper}[i], call.ChildAt(1).(*expressions.LiteralExpression).Value().Integer())
		}
		// A missing second overload preserves both bounds, not a lower-only partial result.
		translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{lower}), nil)
		result, err = translator.FromExpr(source, nil)
		require.NoError(t, err)
		require.Equal(t, expressions.OpaqueKind, result.Kind())
		exported, err := result.ToExpr()
		require.NoError(t, err)
		require.True(t, proto.Equal(source, exported))
		if assertions.Enabled {
			node.LowerValue = semantics.NewInteger(semantics.Int64Type, 9).GetGenericValue()
			require.Panics(t, func() { _, _ = translator.FromExpr(source, nil) })
		}
	}
}

// Native-only numeric bounds preserve their complete source payload instead of narrowing or canonicalizing it.
func TestRangeBoundFallback(t *testing.T) {
	for _, test := range []struct {
		typ          *semantics.Type
		lower, upper *planpb.GenericValue
	}{
		{semantics.Float32Type, semantics.NewInteger(semantics.Int64Type, 1).GetGenericValue(), semantics.NewFloat(semantics.Float64Type, 2).GetGenericValue()},
		{semantics.Float32Type, semantics.NewFloat(semantics.Float64Type, 0.1).GetGenericValue(), semantics.NewFloat(semantics.Float64Type, 2).GetGenericValue()},
		{semantics.Float64Type, &planpb.GenericValue{Val: &planpb.GenericValue_FloatVal{FloatVal: math.Float64frombits(0x7ff8000000000001)}}, semantics.NewFloat(semantics.Float64Type, 2).GetGenericValue()},
		{semantics.Int8Type, semantics.NewInteger(semantics.Int64Type, -200).GetGenericValue(), semantics.NewInteger(semantics.Int64Type, 200).GetGenericValue()},
	} {
		translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "value", DataType: test.typ.Kind()})
		source := &planpb.Expr{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: &planpb.BinaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: test.typ.Kind()}, LowerValue: test.lower, UpperValue: test.upper}}}
		result, err := translator.FromExpr(source, semantics.BoolType)
		require.NoError(t, err)
		require.Equal(t, expressions.OpaqueKind, result.Kind())
		exported, err := result.ToExpr()
		require.NoError(t, err)
		// Wire bytes distinguish NaN payload preservation from Value's canonicalization.
		before, err := proto.Marshal(source)
		require.NoError(t, err)
		after, err := proto.Marshal(exported)
		require.NoError(t, err)
		require.Equal(t, before, after)
	}
}

// Exercise exact floating bounds through expansion rather than only through opaque fallback.
func TestFloatingRange(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "value", DataType: schemapb.DataType_Float})
	translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{
		arithmeticDeclaration("lower", functionutils.GreaterThan, semantics.Float32Type, semantics.Float32Type, semantics.BoolType),
		arithmeticDeclaration("upper", functionutils.LessThan, semantics.Float32Type, semantics.Float32Type, semantics.BoolType),
	}), nil)
	source := &planpb.Expr{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: &planpb.BinaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Float}, LowerValue: semantics.NewFloat(semantics.Float64Type, 1.5).GetGenericValue(), UpperValue: semantics.NewFloat(semantics.Float64Type, 2.5).GetGenericValue()}}}
	result, err := translator.FromExpr(source, semantics.BoolType)
	require.NoError(t, err)
	require.Equal(t, expressions.LogicalKind, result.Kind())
	require.True(t, result.Type().Equal(semantics.BoolType))
	for i, value := range []float64{1.5, 2.5} {
		literal := result.ChildAt(i).ChildAt(1).(*expressions.LiteralExpression)
		require.True(t, literal.Type().Equal(semantics.Float32Type))
		require.Equal(t, value, literal.Value().Float())
	}
}
