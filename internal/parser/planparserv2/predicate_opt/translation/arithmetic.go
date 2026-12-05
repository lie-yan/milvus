package translation

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Translates ordered numeric arithmetic, preserving the whole region when its compatible overload is unavailable.
func (t *Translator) translateArithmetic(source *planpb.Expr, expectedType *semantics.Type) (expressions.Expression, error) {
	node := source.GetBinaryArithExpr()
	assertions.True(node != nil, "expected a binary arithmetic payload")
	if assertions.Enabled {
		assertions.True(len(node.ProtoReflect().GetUnknown()) == 0, "expected known arithmetic metadata")
	}
	operator, err := arithmeticOperator(node.Op)
	if err != nil {
		return nil, err
	}
	left, err := t.FromExpr(node.Left, nil)
	if err != nil {
		return nil, err
	}
	right, err := t.FromExpr(node.Right, nil)
	if err != nil {
		return nil, err
	}
	_, leftFloat := left.Type().FloatWidth()
	_, rightFloat := right.Type().FloatWidth()
	if assertions.Enabled {
		_, leftInteger := left.Type().IntegerWidth()
		_, rightInteger := right.Type().IntegerWidth()
		assertions.True((leftInteger || leftFloat) && (rightInteger || rightFloat), "expected numeric arithmetic operands")
		assertions.True((operator != 0 && operator != functionutils.Modulus) || (leftInteger && rightInteger), "expected integer operands for modulo or bitwise arithmetic")
	}
	resultType := semantics.Int64Type
	if leftFloat || rightFloat {
		resultType = semantics.Float64Type
	}
	resultType = resultType.WithNullability(left.Type().Nullable() || right.Type().Nullable())
	if assertions.Enabled {
		assertions.True(expectedType == nil || resultType.Equal(expectedType), "expected native arithmetic result Type")
	}

	if operator == 0 {
		return expressions.NewOpaqueExpression(source, resultType, "integer bitwise arithmetic"), nil
	}
	handle, err := t.functions.ArithmeticFunction(operator, []*semantics.Type{left.Type(), right.Type()})
	if err != nil {
		if missingOverload(err) {
			return expressions.NewOpaqueExpression(source, resultType, "arithmetic without overload"), nil
		}
		return nil, err
	}
	if assertions.Enabled {
		assertions.True(handle.Signature().ResultType().Equal(resultType.WithNullability(false)), "expected a native-compatible arithmetic result signature")
	}
	call, err := expressions.NewCallExpression(t.functions, handle, []expressions.Expression{left, right})
	if err != nil {
		return nil, err
	}
	return call, nil
}

// Maps scalar arithmetic; zero denotes known integer operations retained as opaque pending dedicated operators.
func arithmeticOperator(operator planpb.ArithOpType) (functionutils.OperatorType, error) {
	switch operator {
	case planpb.ArithOpType_Add:
		return functionutils.Add, nil
	case planpb.ArithOpType_Sub:
		return functionutils.Subtract, nil
	case planpb.ArithOpType_Mul:
		return functionutils.Multiply, nil
	case planpb.ArithOpType_Div:
		return functionutils.Divide, nil
	case planpb.ArithOpType_Mod:
		return functionutils.Modulus, nil
	case planpb.ArithOpType_BitAnd, planpb.ArithOpType_BitOr, planpb.ArithOpType_BitXor, planpb.ArithOpType_Shl, planpb.ArithOpType_Shr:
		return 0, nil
	default:
		return 0, merr.Wrapf(merr.ErrServiceUnimplemented, "predicate translation: unsupported arithmetic operator %s", operator)
	}
}
