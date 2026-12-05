package translation

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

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

// Register exact operand domains and native promotion without evaluator implementations.
func arithmeticDeclaration(name string, operator functionutils.OperatorType, left, right, result *semantics.Type) declarations.FunctionDeclaration {
	metadata := functions.NewFunctionMetadata(functions.NewFunctionSignature([]*semantics.Type{left, right}, result), name,
		utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Some(operator), []functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull})
	return functions.DeclarationFromMetadata(functionutils.NewFunctionName("test", name), metadata)
}

// Build native arithmetic fixtures with ordered expression operands.
func arithmeticSource(op planpb.ArithOpType, left, right *planpb.Expr) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_BinaryArithExpr{BinaryArithExpr: &planpb.BinaryArithExpr{Op: op, Left: left, Right: right}}}
}

// Build a native literal without supplying a Type on its expression carrier.
func arithmeticLiteral(value *semantics.Value) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_ValueExpr{ValueExpr: &planpb.ValueExpr{Value: value.ToGenericValue()}}}
}

// Verify arithmetic operator identity, literal typing and ordered nested calls without folding.
func TestTranslateArithmetic(t *testing.T) {
	for _, test := range []struct {
		native   planpb.ArithOpType
		operator functionutils.OperatorType
	}{
		{planpb.ArithOpType_Add, functionutils.Add}, {planpb.ArithOpType_Sub, functionutils.Subtract},
		{planpb.ArithOpType_Mul, functionutils.Multiply}, {planpb.ArithOpType_Div, functionutils.Divide},
		{planpb.ArithOpType_Mod, functionutils.Modulus},
	} {
		for _, typ := range []*semantics.Type{semantics.Int64Type, semantics.Float64Type} {
			if test.operator == functionutils.Modulus && typ == semantics.Float64Type {
				continue
			}
			translator := referenceTranslator(t)
			declaration := arithmeticDeclaration("arithmetic", test.operator, typ, typ, typ)
			translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{declaration}), nil)
			leftValue, rightValue := semantics.NewInteger(semantics.Int64Type, 8), semantics.NewInteger(semantics.Int64Type, 2)
			if typ == semantics.Float64Type {
				leftValue, rightValue = semantics.NewFloat(typ, 8), semantics.NewFloat(typ, 2)
			}
			left, right := arithmeticLiteral(leftValue), arithmeticLiteral(rightValue)
			source := arithmeticSource(test.native, arithmeticSource(test.native, left, right), right)
			result, err := translator.FromExpr(source, typ)
			require.NoError(t, err)
			call := result.(*expressions.CallExpression)
			require.True(t, call.Type().Equal(typ))
			inner := call.ChildAt(0).(*expressions.CallExpression)
			require.True(t, inner.ChildAt(0).(*expressions.LiteralExpression).Value().Equal(leftValue))
			require.True(t, inner.ChildAt(1).(*expressions.LiteralExpression).Value().Equal(rightValue))
			require.True(t, call.ChildAt(1).(*expressions.LiteralExpression).Value().Equal(rightValue))
			handle, err := translator.functions.ArithmeticFunction(test.operator, []*semantics.Type{typ, typ})
			require.NoError(t, err)
			require.True(t, handle.Equal(call.Handle()))
		}
	}
}

// Preserve a narrow reference while promoting arithmetic through an explicit overload or typed fallback.
func TestArithmeticPromotion(t *testing.T) {
	for _, literal := range []*semantics.Value{semantics.NewInteger(semantics.Int64Type, 256), semantics.NewFloat(semantics.Float64Type, 1.5)} {
		translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "narrow", DataType: schemapb.DataType_Int8, Nullable: true})
		column := &planpb.Expr{Expr: &planpb.Expr_ColumnExpr{ColumnExpr: &planpb.ColumnExpr{Info: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int8, Nullable: true}}}}
		source := arithmeticSource(planpb.ArithOpType_Sub, column, arithmeticLiteral(literal))
		expected := literal.Type().WithNullability(true)
		result, err := translator.FromExpr(source, expected)
		require.NoError(t, err)
		require.Equal(t, expressions.OpaqueKind, result.Kind())
		require.True(t, result.Type().Equal(expected))
		exported, err := result.ToExpr()
		require.NoError(t, err)
		require.True(t, proto.Equal(source, exported))
		declaration := arithmeticDeclaration("promote", functionutils.Subtract, semantics.Int8Type, literal.Type(), literal.Type())
		translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{declaration}), nil)
		result, err = translator.FromExpr(source, expected)
		require.NoError(t, err)
		require.Equal(t, expressions.CallKind, result.Kind())
		require.True(t, result.Type().Equal(expected))
		require.True(t, result.ChildAt(0).Type().Equal(semantics.Int8TypeNullable))
		require.True(t, result.ChildAt(1).Type().Equal(literal.Type()))
	}
}

// Keep typed integer bitwise regions opaque; unknown/shape-specific operators and ambiguous lookups remain errors.
func TestArithmeticFallbackBoundaries(t *testing.T) {
	translator := referenceTranslator(t)
	left := arithmeticLiteral(semantics.NewInteger(semantics.Int64Type, 8))
	right := arithmeticLiteral(semantics.NewInteger(semantics.Int64Type, 2))
	for _, op := range []planpb.ArithOpType{planpb.ArithOpType_BitAnd, planpb.ArithOpType_Shr} {
		result, err := translator.FromExpr(arithmeticSource(op, left, right), nil)
		require.NoError(t, err)
		require.Equal(t, expressions.OpaqueKind, result.Kind())
		require.True(t, result.Type().Equal(semantics.Int64Type))
	}
	for _, op := range []planpb.ArithOpType{planpb.ArithOpType(99), planpb.ArithOpType_ArrayLength} {
		result, err := translator.FromExpr(arithmeticSource(op, left, nil), nil)
		require.Nil(t, result)
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	}
	floating := arithmeticLiteral(semantics.NewFloat(semantics.Float64Type, 1.5))
	if assertions.Enabled {
		require.Panics(t, func() { _, _ = translator.FromExpr(arithmeticSource(planpb.ArithOpType_Mod, left, floating), nil) })
	}
	declarations := []declarations.FunctionDeclaration{
		arithmeticDeclaration("one", functionutils.Add, semantics.Int64Type, semantics.Int64Type, semantics.Int64Type),
		arithmeticDeclaration("two", functionutils.Add, semantics.Int64Type, semantics.Int64Type, semantics.Int64Type),
	}
	translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog(declarations), nil)
	result, err := translator.FromExpr(arithmeticSource(planpb.ArithOpType_Add, left, right), nil)
	require.Nil(t, result)
	var lookup *functioncontext.CatalogError
	require.ErrorAs(t, err, &lookup)
	require.Equal(t, functioncontext.AmbiguousLookup, lookup.Category())
	if assertions.Enabled {
		require.Panics(t, func() {
			_, _ = translator.FromExpr(arithmeticSource(planpb.ArithOpType_Add, left, right), semantics.Float64Type)
		})
	}
}
