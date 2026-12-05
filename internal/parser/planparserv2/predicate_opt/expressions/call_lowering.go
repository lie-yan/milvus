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
var operatorBuiltIns = map[functionutils.BuiltInFunctionName]struct {
	operator functionutils.OperatorType
	kind     schemapb.DataType
}{
	functionutils.BuiltInInt64Modulus:              {functionutils.Modulus, schemapb.DataType_Int64},
	functionutils.BuiltInInt64Divide:               {functionutils.Divide, schemapb.DataType_Int64},
	functionutils.BuiltInInt64Multiply:             {functionutils.Multiply, schemapb.DataType_Int64},
	functionutils.BuiltInInt64Subtract:             {functionutils.Subtract, schemapb.DataType_Int64},
	functionutils.BuiltInInt64Add:                  {functionutils.Add, schemapb.DataType_Int64},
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
	if arithmetic, ok := left.(*CallExpression); ok {
		literal, ok := right.(*LiteralExpression)
		if !ok {
			return nil, unsupportedCall("computed comparison requires a literal")
		}
		return arithmetic.exportArithmeticComparison(op, literal)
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

// Maps binary arithmetic while preserving numeric promotion and rejecting unsupported domains.
func (e *CallExpression) nativeArithmetic(operator functionutils.OperatorType) (planpb.ArithOpType, error) {
	op, ok := map[functionutils.OperatorType]planpb.ArithOpType{
		functionutils.Add: planpb.ArithOpType_Add, functionutils.Subtract: planpb.ArithOpType_Sub,
		functionutils.Multiply: planpb.ArithOpType_Mul, functionutils.Divide: planpb.ArithOpType_Div,
		functionutils.Modulus: planpb.ArithOpType_Mod,
	}[operator]
	if !ok {
		return 0, unsupportedCall("arithmetic operator has no native mapping")
	}
	assertions.True(len(e.arguments) == 2, "expected binary arithmetic operands")
	floating, nullable := false, false
	for _, argument := range e.arguments {
		_, integer := argument.Type().IntegerWidth()
		_, real := argument.Type().FloatWidth()
		if !integer && !real || operator == functionutils.Modulus && !integer {
			return 0, unsupportedCall("arithmetic operand domain is unsupported")
		}
		floating = floating || real
		nullable = nullable || argument.Type().Nullable()
		if literal, ok := argument.(*LiteralExpression); ok && real && math.IsNaN(literal.Value().Float()) {
			return 0, unsupportedCall("NaN arithmetic literal is unsupported")
		}
	}
	if assertions.Enabled {
		typ := semantics.Int64Type
		if floating {
			typ = semantics.Float64Type
		}
		assertions.True(e.typ.Equal(typ.WithNullability(nullable)), "expected promoted native arithmetic result Type")
	}
	if operator == functionutils.Divide || operator == functionutils.Modulus {
		if literal, ok := e.arguments[1].(*LiteralExpression); ok {
			value := literal.Value()
			_, integer := value.Type().IntegerWidth()
			if integer && value.Integer() == 0 || !integer && value.Float() == 0 {
				return 0, unsupportedCall("literal division or modulus by zero")
			}
		}
	}
	return op, nil
}

// Builds a scalar carrier in operand order; parent predicates decide whether its shape is executable.
func (e *CallExpression) exportArithmetic(operator functionutils.OperatorType) (*planpb.Expr, error) {
	op, err := e.nativeArithmetic(operator)
	if err != nil {
		return nil, err
	}
	left, err := e.arguments[0].ToExpr()
	if err != nil {
		return nil, err
	}
	right, err := e.arguments[1].ToExpr()
	if err != nil {
		return nil, err
	}
	return &planpb.Expr{Expr: &planpb.Expr_BinaryArithExpr{BinaryArithExpr: &planpb.BinaryArithExpr{Op: op, Left: left, Right: right}}}, nil
}

// Specializes field arithmetic comparisons directly from semantic operands and inline values.
func (e *CallExpression) exportArithmeticComparison(comparison planpb.OpType, literal *LiteralExpression) (*planpb.Expr, error) {
	if _, real := literal.Type().FloatWidth(); real && math.IsNaN(literal.Value().Float()) {
		return nil, unsupportedCall("NaN comparison literal is unsupported")
	}
	metadata, err := e.context.Metadata(e.handle)
	if err != nil {
		return nil, err
	}
	operator, hasOperator := metadata.Operator().Get()
	name, _ := metadata.BuiltInName().Get()
	if !hasOperator {
		if mapping, present := operatorBuiltIns[name]; present {
			if len(e.arguments) != 2 || e.arguments[0].Type().Kind() != mapping.kind || e.arguments[1].Type().Kind() != mapping.kind {
				return nil, unsupportedCall("built-in has no supported operator signature")
			}
			operator = mapping.operator
		}
	}
	if operator == 0 && name == functionutils.BuiltInArrayLength {
		column, err := e.arrayLengthColumn()
		if err != nil {
			return nil, err
		}
		return &planpb.Expr{Expr: &planpb.Expr_BinaryArithOpEvalRangeExpr{BinaryArithOpEvalRangeExpr: &planpb.BinaryArithOpEvalRangeExpr{
			ColumnInfo: column, ArithOp: planpb.ArithOpType_ArrayLength, Op: comparison, Value: literal.Value().ToGenericValue(),
		}}}, nil
	}
	op, err := e.nativeArithmetic(operator)
	if err != nil {
		return nil, err
	}
	left, right := e.arguments[0], e.arguments[1]
	if _, ok := left.(*LiteralExpression); ok && (operator == functionutils.Add || operator == functionutils.Multiply) {
		left, right = right, left
	}
	reference, isReference := left.(*ReferenceExpression)
	operand, isLiteral := right.(*LiteralExpression)
	if !isReference || !isLiteral {
		return nil, unsupportedCall("arithmetic comparison requires field-first literal arithmetic")
	}
	column := reference.ColumnInfo()
	if len(column.NestedPath) != 0 || column.IsElementLevel {
		return nil, unsupportedCall("scoped arithmetic comparison is unsupported")
	}
	value := operand.Value().ToGenericValue()
	if _, integer := operand.Type().IntegerWidth(); integer && e.typ.Kind() == schemapb.DataType_Double {
		value = &planpb.GenericValue{Val: &planpb.GenericValue_FloatVal{FloatVal: float64(operand.Value().Integer())}}
	}
	return &planpb.Expr{Expr: &planpb.Expr_BinaryArithOpEvalRangeExpr{BinaryArithOpEvalRangeExpr: &planpb.BinaryArithOpEvalRangeExpr{
		ColumnInfo: column, ArithOp: op, RightOperand: value, Op: comparison, Value: literal.Value().ToGenericValue(),
	}}}, nil
}

// Uses dedicated native carriers for recognized built-ins, never their display spelling.
func (e *CallExpression) exportBuiltIn(name functionutils.BuiltInFunctionName) (*planpb.Expr, error) {
	switch name {
	case functionutils.BuiltInArrayLength:
		column, err := e.arrayLengthColumn()
		if err != nil {
			return nil, err
		}
		return &planpb.Expr{Expr: &planpb.Expr_BinaryArithExpr{BinaryArithExpr: &planpb.BinaryArithExpr{
			Op: planpb.ArithOpType_ArrayLength, Left: &planpb.Expr{Expr: &planpb.Expr_ColumnExpr{ColumnExpr: &planpb.ColumnExpr{Info: column}}},
		}}}, nil
	case functionutils.BuiltInArrayContains, functionutils.BuiltInArrayContainsAny, functionutils.BuiltInArrayContainsAll:
		return e.exportArrayContains(name)
	default:
		return nil, unsupportedCall("function has no supported native mapping")
	}
}

// Requires a plain physical array without exposing paths or element scopes.
func plainArrayColumn(argument Expression) (*planpb.ColumnInfo, error) {
	reference, ok := argument.(*ReferenceExpression)
	if !ok || reference.Type().Kind() != schemapb.DataType_Array {
		return nil, unsupportedCall("expected a plain array reference")
	}
	column := reference.ColumnInfo()
	if column.DataType != schemapb.DataType_Array || len(column.NestedPath) != 0 || column.IsElementLevel {
		return nil, unsupportedCall("scoped array reference is unsupported")
	}
	return column, nil
}

// Supplies the same array descriptor for scalar and specialized comparison encodings.
func (e *CallExpression) arrayLengthColumn() (*planpb.ColumnInfo, error) {
	assertions.True(len(e.arguments) == 1, "expected one array length operand")
	if assertions.Enabled {
		assertions.True(e.typ.Equal(semantics.Int64Type.WithNullability(e.arguments[0].Type().Nullable())), "expected native array length result Type")
	}
	return plainArrayColumn(e.arguments[0])
}

// Copies homogeneous scalar candidates, preserving their order and duplicates.
func (e *CallExpression) exportArrayContains(name functionutils.BuiltInFunctionName) (*planpb.Expr, error) {
	assertions.True(len(e.arguments) == 2, "expected two containment operands")
	column, err := plainArrayColumn(e.arguments[0])
	if err != nil {
		return nil, err
	}
	element, _ := e.arguments[0].Type().Element()
	if element.Nullable() {
		return nil, unsupportedCall("nullable containment elements are unsupported")
	}
	switch element.Kind() {
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Float, schemapb.DataType_Double, schemapb.DataType_VarChar:
	default:
		return nil, unsupportedCall("containment element domain is unsupported")
	}
	literal, ok := e.arguments[1].(*LiteralExpression)
	if !ok || literal.Type().Nullable() {
		return nil, unsupportedCall("containment requires nonnullable literal candidates")
	}
	if assertions.Enabled {
		assertions.True(e.typ.Equal(semantics.BoolType.WithNullability(e.arguments[0].Type().Nullable())), "expected native containment result Type")
	}
	node := &planpb.JSONContainsExpr{ColumnInfo: column, ElementsSameType: true}
	values := []*semantics.Value{literal.Value()}
	if name == functionutils.BuiltInArrayContains {
		if !literal.Type().Equal(element) {
			return nil, unsupportedCall("containment candidate domain differs")
		}
		node.Op = planpb.JSONContainsExpr_Contains
	} else {
		if !literal.Type().EqualIgnoringOuterNullability(e.arguments[0].Type()) {
			return nil, unsupportedCall("containment candidate array domain differs")
		}
		values = literal.Value().Elements()
		node.Op = planpb.JSONContainsExpr_ContainsAny
		if name == functionutils.BuiltInArrayContainsAll {
			node.Op = planpb.JSONContainsExpr_ContainsAll
		}
	}
	node.Elements = make([]*planpb.GenericValue, len(values))
	for i, value := range values {
		if _, real := value.Type().FloatWidth(); real && math.IsNaN(value.Float()) {
			return nil, unsupportedCall("NaN containment candidate is unsupported")
		}
		node.Elements[i] = value.ToGenericValue()
	}
	return &planpb.Expr{Expr: &planpb.Expr_JsonContainsExpr{JsonContainsExpr: node}}, nil
}
