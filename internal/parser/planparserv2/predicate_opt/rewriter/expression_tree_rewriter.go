package rewriter

import "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"

// Binds a rule to the concrete tree service; context belongs to each caller occurrence.
// Thread safety depends on the supplied rule and context.
type ExpressionTreeRewriter[C any] struct {
	// Callback implementation retained for the service lifetime.
	rule ExpressionRewriter[C]
}

// Binds a nonnil rule without inspecting or evaluating an expression graph.
func NewExpressionTreeRewriter[C any](rule ExpressionRewriter[C]) *ExpressionTreeRewriter[C] {
	assertions.True(rule != nil, "expected a rewrite rule")
	return &ExpressionTreeRewriter[C]{rule: rule}
}
