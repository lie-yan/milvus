package concrete_rewriter

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Reassociates AND/OR regions into balanced binary trees, preserving operand order, duplicates and Types.
// NOT and other region boundaries receive ordinary traversal.
type LogicalFlatteningRewriter struct {
	rewriter.BaseExpressionRewriter[struct{}]
}

var _ rewriter.ExpressionRewriter[struct{}] = (*LogicalFlatteningRewriter)(nil)

// Creates a stateless rule without evaluating expressions or querying functions.
func NewLogicalFlatteningRewriter() *LogicalFlatteningRewriter {
	return &LogicalFlatteningRewriter{}
}

// Rewrites each region boundary once before rebuilding the ordered binary group.
func (r *LogicalFlatteningRewriter) RewriteLogical(node *expressions.LogicalExpression, context struct{}, tree *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	assertions.True(r != nil && node != nil && tree != nil, "expected a rule, expression and tree service")
	absent := utils.Optional[expressions.Expression]{}
	operator := node.Operator()
	if operator != expressions.And && operator != expressions.Or {
		return absent, nil
	}

	pending := node.Children()
	for i, j := 0, len(pending)-1; i < j; i, j = i+1, j-1 {
		pending[i], pending[j] = pending[j], pending[i]
	}
	operands := make([]expressions.Expression, 0, len(pending))
	changed := false
	for len(pending) > 0 {
		last := len(pending) - 1
		operand := pending[last]
		pending[last] = nil
		pending = pending[:last]
		if nested, ok := operand.(*expressions.LogicalExpression); ok && nested.Operator() == operator {
			changed = true
			for i := nested.ChildCount() - 1; i >= 0; i-- {
				pending = append(pending, nested.ChildAt(i))
			}
			continue
		}
		rewritten, err := tree.Rewrite(operand, context)
		if err != nil {
			return absent, err
		}
		changed = changed || rewritten != operand
		operands = append(operands, rewritten)
	}
	// A present result prevents a second traversal of the processed boundaries.
	if !changed {
		return utils.Some[expressions.Expression](node), nil
	}
	rebuilt, err := buildLogicalRegion(operator, operands, node)
	if err != nil {
		return absent, err
	}
	return utils.Some(rebuilt), nil
}

// Builds a midpoint-split binary region from nonempty operands, reusing unchanged nodes at their original positions.
func buildLogicalRegion(operator expressions.LogicalOperator, operands []expressions.Expression, original expressions.Expression) (expressions.Expression, error) {
	if len(operands) == 1 {
		return operands[0], nil
	}
	var oldLeft, oldRight expressions.Expression
	group, matching := original.(*expressions.LogicalExpression)
	matching = matching && group.Operator() == operator
	if matching {
		oldLeft, oldRight = group.ChildAt(0), group.ChildAt(1)
	}
	midpoint := len(operands) / 2
	left, err := buildLogicalRegion(operator, operands[:midpoint], oldLeft)
	if err != nil {
		return nil, err
	}
	right, err := buildLogicalRegion(operator, operands[midpoint:], oldRight)
	if err != nil {
		return nil, err
	}
	if matching && left == oldLeft && right == oldRight {
		return original, nil
	}
	return expressions.NewLogicalExpression(operator, []expressions.Expression{left, right})
}
