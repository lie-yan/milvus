package expressions

import (
	"math"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Maps typed semantic identities independently of registered and display names.
var comparisonBuiltIns = map[functionutils.BuiltInFunctionName]struct {
	operator functionutils.OperatorType
	kind     schemapb.DataType
}{
	functionutils.BuiltInBoolEqual:                 {functionutils.Equal, schemapb.DataType_Bool},
	functionutils.BuiltInInt64Equal:                {functionutils.Equal, schemapb.DataType_Int64},
	functionutils.BuiltInInt64NotEqual:             {functionutils.NotEqual, schemapb.DataType_Int64},
	functionutils.BuiltInInt64LessThan:             {functionutils.LessThan, schemapb.DataType_Int64},
	functionutils.BuiltInInt64LessThanOrEqual:      {functionutils.LessThanOrEqual, schemapb.DataType_Int64},
	functionutils.BuiltInInt64GreaterThan:          {functionutils.GreaterThan, schemapb.DataType_Int64},
	functionutils.BuiltInInt64GreaterThanOrEqual:   {functionutils.GreaterThanOrEqual, schemapb.DataType_Int64},
	functionutils.BuiltInFloat32Equal:              {functionutils.Equal, schemapb.DataType_Float},
	functionutils.BuiltInFloat32NotEqual:           {functionutils.NotEqual, schemapb.DataType_Float},
	functionutils.BuiltInFloat32LessThan:           {functionutils.LessThan, schemapb.DataType_Float},
	functionutils.BuiltInFloat32LessThanOrEqual:    {functionutils.LessThanOrEqual, schemapb.DataType_Float},
	functionutils.BuiltInFloat32GreaterThan:        {functionutils.GreaterThan, schemapb.DataType_Float},
	functionutils.BuiltInFloat32GreaterThanOrEqual: {functionutils.GreaterThanOrEqual, schemapb.DataType_Float},
	functionutils.BuiltInFloat64Equal:              {functionutils.Equal, schemapb.DataType_Double},
	functionutils.BuiltInFloat64NotEqual:           {functionutils.NotEqual, schemapb.DataType_Double},
	functionutils.BuiltInFloat64LessThan:           {functionutils.LessThan, schemapb.DataType_Double},
	functionutils.BuiltInFloat64LessThanOrEqual:    {functionutils.LessThanOrEqual, schemapb.DataType_Double},
	functionutils.BuiltInFloat64GreaterThan:        {functionutils.GreaterThan, schemapb.DataType_Double},
	functionutils.BuiltInFloat64GreaterThanOrEqual: {functionutils.GreaterThanOrEqual, schemapb.DataType_Double},
	functionutils.BuiltInVarCharEqual:              {functionutils.Equal, schemapb.DataType_VarChar},
	functionutils.BuiltInVarCharNotEqual:           {functionutils.NotEqual, schemapb.DataType_VarChar},
}

// Chooses inline comparison carriers without changing semantic operand order.
func (e *CallExpression) exportComparison(operator functionutils.OperatorType) (*planpb.Expr, error) {
	assertions.True(len(e.arguments) == 2, "expected two comparison operands")
	left, right := e.arguments[0], e.arguments[1]
	typ := left.Type()
	if assertions.Enabled {
		assertions.True(typ.EqualIgnoringOuterNullability(right.Type()), "expected matching comparison domains")
		assertions.True(e.typ.Equal(semantics.BoolType.WithNullability(left.Type().Nullable() || right.Type().Nullable())), "expected native comparison result Type")
	}
	switch typ.Kind() {
	case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Float, schemapb.DataType_Double:
	case schemapb.DataType_Bool, schemapb.DataType_VarChar:
		if operator != functionutils.Equal && operator != functionutils.NotEqual {
			return nil, unsupportedCall("ordered Bool/VarChar comparison is unsupported")
		}
	default:
		return nil, unsupportedCall("comparison domain has no native mapping")
	}
	op := map[functionutils.OperatorType]planpb.OpType{
		functionutils.Equal: planpb.OpType_Equal, functionutils.NotEqual: planpb.OpType_NotEqual,
		functionutils.LessThan: planpb.OpType_LessThan, functionutils.LessThanOrEqual: planpb.OpType_LessEqual,
		functionutils.GreaterThan: planpb.OpType_GreaterThan, functionutils.GreaterThanOrEqual: planpb.OpType_GreaterEqual,
	}[operator]
	if _, ok := left.(*LiteralExpression); ok {
		left, right = right, left
		switch op {
		case planpb.OpType_LessThan:
			op = planpb.OpType_GreaterThan
		case planpb.OpType_LessEqual:
			op = planpb.OpType_GreaterEqual
		case planpb.OpType_GreaterThan:
			op = planpb.OpType_LessThan
		case planpb.OpType_GreaterEqual:
			op = planpb.OpType_LessEqual
		}
	}
	reference, ok := left.(*ReferenceExpression)
	if !ok {
		return nil, unsupportedCall("comparison requires a plain reference")
	}
	column := reference.ColumnInfo()
	if len(column.NestedPath) != 0 || column.IsElementLevel {
		return nil, unsupportedCall("path and element-level comparisons are unsupported")
	}
	switch operand := right.(type) {
	case *ReferenceExpression:
		other := operand.ColumnInfo()
		if len(other.NestedPath) != 0 || other.IsElementLevel {
			return nil, unsupportedCall("path and element-level comparisons are unsupported")
		}
		return &planpb.Expr{Expr: &planpb.Expr_CompareExpr{CompareExpr: &planpb.CompareExpr{LeftColumnInfo: column, RightColumnInfo: other, Op: op}}}, nil
	case *LiteralExpression:
		if _, floating := operand.Type().FloatWidth(); floating && math.IsNaN(operand.Value().Float()) {
			return nil, unsupportedCall("NaN comparison literal is unsupported")
		}
		return &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: column, Op: op, Value: operand.Value().ToGenericValue()}}}, nil
	default:
		return nil, unsupportedCall("comparison operand has no supported native shape")
	}
}

// Reports a valid call outside the native encoding subset.
func unsupportedCall(reason string) error {
	return &ExpressionError{category: UnsupportedExpression, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: "+reason)}
}
