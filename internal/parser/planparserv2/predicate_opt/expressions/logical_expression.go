package expressions

import (
	"strings"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Selects Boolean composition; zero is invalid.
type LogicalOperator uint8

const (
	// Binary conjunction, preserving operand order and grouping.
	And LogicalOperator = iota + 1
	// Binary disjunction, preserving operand order and grouping.
	Or
	// Unary Boolean negation.
	Not
)

// Returns the diagnostic operator name; callers use defined constants only.
func (o LogicalOperator) String() string {
	switch o {
	case And:
		return "AND"
	case Or:
		return "OR"
	case Not:
		return "NOT"
	default:
		assertions.True(false, "expected a defined logical operator")
		return ""
	}
}

// Represents immutable ordered Boolean composition without evaluating or simplifying operands.
// Result nullability is conservative: any nullable operand makes the result nullable.
type LogicalExpression struct {
	// Complete Boolean result Type.
	typ *semantics.Type
	// Boolean operation with fixed arity.
	operator LogicalOperator
	// Privately owned ordered slice of immutable operands.
	children []Expression
}

var _ Expression = (*LogicalExpression)(nil)

// Copies Boolean operands, requiring two for AND/OR or one for NOT.
// The operator and operands must be constructed; incompatible arity and Types return typed errors.
func NewLogicalExpression(operator LogicalOperator, children []Expression) (*LogicalExpression, error) {
	assertions.True(operator == And || operator == Or || operator == Not, "expected a defined logical operator")
	arity := 2
	if operator == Not {
		arity = 1
	}
	if len(children) != arity {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: logical operand count does not match operator")}
	}
	nullable := false
	for _, child := range children {
		assertions.True(child != nil, "expected a constructed logical operand")
		if child.Type().Kind() != schemapb.DataType_Bool {
			return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: logical operands must be Boolean")}
		}
		nullable = nullable || child.Type().Nullable()
	}
	return &LogicalExpression{typ: semantics.BoolType.WithNullability(nullable), operator: operator, children: append([]Expression(nil), children...)}, nil
}

// Returns the Boolean operation.
func (e *LogicalExpression) Operator() LogicalOperator { return e.operator }

// Returns the complete conservative Boolean result Type.
func (e *LogicalExpression) Type() *semantics.Type { return e.typ }

// Identifies Boolean composition.
func (e *LogicalExpression) Kind() ExpressionKind { return LogicalKind }

// Returns ordered immutable operands in a caller-owned slice.
func (e *LogicalExpression) Children() []Expression { return append([]Expression(nil), e.children...) }

// Returns the fixed operand count without copying them.
func (e *LogicalExpression) ChildCount() int { return len(e.children) }

// Returns an existing operand; the index must be in range.
func (e *LogicalExpression) ChildAt(index int) Expression {
	assertions.True(index >= 0 && index < len(e.children), "logical operand index out of bounds")
	return e.children[index]
}

// Preserves the operator and complete result Type; unchanged operand pointers reuse the receiver.
func (e *LogicalExpression) WithChildren(children []Expression) (Expression, error) {
	replacement, err := NewLogicalExpression(e.operator, children)
	if err != nil {
		return nil, err
	}
	if !e.typ.Equal(replacement.typ) {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: replacement changes logical result Type")}
	}
	unchanged := true
	for i, child := range children {
		unchanged = unchanged && child == e.children[i]
	}
	if unchanged {
		return e, nil
	}
	return replacement, nil
}

// Compares operator, complete Type and ordered operands independently of native encoding.
func (e *LogicalExpression) Equal(other Expression) bool {
	logical, ok := other.(*LogicalExpression)
	if !ok || e.operator != logical.operator || !e.typ.Equal(logical.typ) || len(e.children) != len(logical.children) {
		return false
	}
	for i, child := range e.children {
		if !child.Equal(logical.children[i]) {
			return false
		}
	}
	return true
}

// Returns diagnostic text without flattening the expression tree.
func (e *LogicalExpression) String() string {
	children := make([]string, len(e.children))
	for i, child := range e.children {
		children[i] = child.String()
	}
	return e.operator.String() + "(" + strings.Join(children, ", ") + "): " + e.typ.String()
}

// Builds an owned native tree from the operator and children, preserving operand export failures.
func (e *LogicalExpression) ToExpr() (*planpb.Expr, error) {
	operands := make([]*planpb.Expr, len(e.children))
	for i, child := range e.children {
		operand, err := child.ToExpr()
		if err != nil {
			return nil, merr.Wrapf(err, "predicate_opt: export logical operand %d", i)
		}
		operands[i] = operand
	}
	if e.operator == Not {
		return &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: operands[0]}}}, nil
	}
	op := planpb.BinaryExpr_LogicalAnd
	if e.operator == Or {
		op = planpb.BinaryExpr_LogicalOr
	}
	return &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: op, Left: operands[0], Right: operands[1]}}}, nil
}

// Marks a package-owned expression variant.
func (*LogicalExpression) isExpression() {}
