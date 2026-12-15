package reconstruction

import (
	"slices"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
)

// Reports structural counts, not execution cost or encoded bytes. Shared subtrees are counted at each occurrence rather than once by identity.
type ExpressionSize struct {
	// Counts all expression node occurrences, including the root.
	NodeCount int
	// Counts literal nodes, including those outside IN lists.
	LiteralOccurrences int
	// Counts IN candidate positions, excluding the target operand.
	InPredicateEntries int
}

// Reports sizes for either a candidate or its original source. It traverses a valid immutable expression without evaluating it or memoizing shared nodes.
func MeasureExpression(expression expressions.Expression) ExpressionSize {
	assertions.True(expression != nil, "expected a constructed expression")
	var result ExpressionSize
	pending := []expressions.Expression{expression}
	for len(pending) != 0 {
		node := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		result.NodeCount++
		switch typed := node.(type) {
		case *expressions.LiteralExpression:
			result.LiteralOccurrences++
		case *expressions.SpecialFormExpression:
			if typed.Form() == expressions.In {
				result.InPredicateEntries += typed.ChildCount() - 1
			}
		}
		// Reserve once, preserving the original stack order without a child copy.
		count := node.ChildCount()
		pending = slices.Grow(pending, count)
		for i := 0; i < count; i++ {
			pending = append(pending, node.ChildAt(i))
		}
	}
	return result
}
