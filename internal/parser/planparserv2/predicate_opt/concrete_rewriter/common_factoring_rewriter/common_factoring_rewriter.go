package common_factoring_rewriter

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Removes absorbed groups while preserving computation safety and complete types.
// Retains fingerprint memoization for its lifetime; not safe for concurrent use.
type CommonFactoringRewriter struct {
	rewriter.BaseExpressionRewriter[struct{}]
	// Shared scalar admission, matching and omission checks.
	admission *factorAdmission
}

var _ rewriter.ExpressionRewriter[struct{}] = (*CommonFactoringRewriter)(nil)

// Uses the supplied context for IN equality resolution.
func NewCommonFactoringRewriter(context *functioncontext.FunctionContext) *CommonFactoringRewriter {
	return &CommonFactoringRewriter{admission: newFactorAdmission(context)}
}

// Applies absorption after child rewrites, retaining child changes on a local miss.
func (r *CommonFactoringRewriter) RewriteLogical(node *expressions.LogicalExpression, context struct{}, tree *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	rebuilt, err := tree.DefaultRewrite(node, context)
	if err != nil {
		return utils.Optional[expressions.Expression]{}, err
	}
	result, err := r.absorb(rebuilt.(*expressions.LogicalExpression))
	if err != nil {
		return utils.Optional[expressions.Expression]{}, err
	}
	return utils.Some(result), nil
}
