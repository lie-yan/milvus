package concrete_rewriter

import (
	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// TermNormalizationRewriter lowers singleton membership and Boolean-domain
// membership to the native comparisons and constants the legacy term visitor
// produced, so the remaining passes operate on the reduced forms.
//
// Simplifications:
//   - IN [a] → == a (all scalar targets, including indexed array elements)
//   - IN [true, false] → true on a foldable Boolean column
//   - NOT IN [a] → != a where the negation is equivalently rewritable
//   - NOT IN [true, false] → false on a foldable Boolean column
//   - NOT (col == a) → col != a where the negation is equivalently rewritable
type TermNormalizationRewriter struct {
	rewriter.BaseExpressionRewriter[struct{}]
	context *functioncontext.FunctionContext
}

var _ rewriter.ExpressionRewriter[struct{}] = (*TermNormalizationRewriter)(nil)

// NewTermNormalizationRewriter borrows the shared function context for comparison lookups.
func NewTermNormalizationRewriter(context *functioncontext.FunctionContext) *TermNormalizationRewriter {
	return &TermNormalizationRewriter{context: context}
}

// RewriteSpecialForm lowers a positive IN predicate without recursing into its leaf operands.
func (r *TermNormalizationRewriter) RewriteSpecialForm(node *expressions.SpecialFormExpression, _ struct{}, _ *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	if node.Form() != expressions.In {
		return utils.Optional[expressions.Expression]{}, nil
	}
	reference, literals, ok := termOperands(node)
	if !ok || templated(literals) {
		return utils.Optional[expressions.Expression]{}, nil
	}
	if len(literals) == 1 {
		comparison, ok, err := r.comparison(functionutils.Equal, reference, literals[0])
		if err != nil {
			return utils.Optional[expressions.Expression]{}, err
		}
		if ok && comparison.Type().Equal(node.Type()) {
			return utils.Some[expressions.Expression](comparison), nil
		}
		return utils.Optional[expressions.Expression]{}, nil
	}
	if len(literals) == 2 && reference.Type().Kind() == schemapb.DataType_Bool && literalsCoverBoolDomain(literals) && foldableBoolReference(reference) {
		constant := expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, true))
		if constant.Type().Equal(node.Type()) {
			return utils.Some[expressions.Expression](constant), nil
		}
	}
	return utils.Optional[expressions.Expression]{}, nil
}

// RewriteLogical lowers negated IN and negated equality predicates before their
// child is independently rewritten, so a non-rewritable negation keeps its
// native NOT(...) shape.
func (r *TermNormalizationRewriter) RewriteLogical(node *expressions.LogicalExpression, _ struct{}, _ *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	if node.Operator() != expressions.Not || node.ChildCount() != 1 {
		return utils.Optional[expressions.Expression]{}, nil
	}
	switch child := node.ChildAt(0).(type) {
	case *expressions.SpecialFormExpression:
		return r.rewriteNegatedIn(node, child)
	case *expressions.CallExpression:
		return r.rewriteNegatedEqual(node, child)
	}
	return utils.Optional[expressions.Expression]{}, nil
}

// rewriteNegatedIn lowers NOT(IN) singleton and Boolean-domain memberships.
func (r *TermNormalizationRewriter) rewriteNegatedIn(node *expressions.LogicalExpression, in *expressions.SpecialFormExpression) (utils.Optional[expressions.Expression], error) {
	if in.Form() != expressions.In {
		return utils.Optional[expressions.Expression]{}, nil
	}
	reference, literals, ok := termOperands(in)
	if !ok || templated(literals) {
		return utils.Some[expressions.Expression](node), nil
	}
	if len(literals) == 1 {
		if canRewriteNotEqual(reference) {
			comparison, ok, err := r.comparison(functionutils.NotEqual, reference, literals[0])
			if err != nil {
				return utils.Optional[expressions.Expression]{}, err
			}
			if ok && comparison.Type().Equal(node.Type()) {
				return utils.Some[expressions.Expression](comparison), nil
			}
		}
		return utils.Some[expressions.Expression](node), nil
	}
	if len(literals) == 2 && reference.Type().Kind() == schemapb.DataType_Bool && literalsCoverBoolDomain(literals) && foldableBoolReference(reference) {
		constant := expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, false))
		if constant.Type().Equal(node.Type()) {
			return utils.Some[expressions.Expression](constant), nil
		}
	}
	return utils.Some[expressions.Expression](node), nil
}

// rewriteNegatedEqual lowers NOT(col == a) to col != a where the negation is
// equivalently rewritable.
func (r *TermNormalizationRewriter) rewriteNegatedEqual(node *expressions.LogicalExpression, call *expressions.CallExpression) (utils.Optional[expressions.Expression], error) {
	operator, present := call.Operator()
	if !present || operator != functionutils.Equal || call.ChildCount() != 2 {
		return utils.Optional[expressions.Expression]{}, nil
	}
	reference, ok := call.ChildAt(0).(*expressions.ReferenceExpression)
	literal, literalOK := call.ChildAt(1).(*expressions.LiteralExpression)
	if !ok || !literalOK || literal.TemplateVariableName() != "" || !canRewriteNotEqual(reference) {
		return utils.Some[expressions.Expression](node), nil
	}
	comparison, ok, err := r.comparison(functionutils.NotEqual, reference, literal)
	if err != nil {
		return utils.Optional[expressions.Expression]{}, err
	}
	if ok && comparison.Type().Equal(node.Type()) {
		return utils.Some[expressions.Expression](comparison), nil
	}
	return utils.Some[expressions.Expression](node), nil
}

// termOperands splits an IN predicate into its scalar reference and literal candidates.
func termOperands(node *expressions.SpecialFormExpression) (*expressions.ReferenceExpression, []*expressions.LiteralExpression, bool) {
	if node.ChildCount() < 2 {
		return nil, nil, false
	}
	reference, ok := node.ChildAt(0).(*expressions.ReferenceExpression)
	if !ok {
		return nil, nil, false
	}
	literals := make([]*expressions.LiteralExpression, node.ChildCount()-1)
	for i := 1; i < node.ChildCount(); i++ {
		literal, ok := node.ChildAt(i).(*expressions.LiteralExpression)
		if !ok {
			return nil, nil, false
		}
		literals[i-1] = literal
	}
	return reference, literals, true
}

// comparison resolves and builds a scalar comparison, treating only a missing
// catalog entry as an inapplicable simplification.
func (r *TermNormalizationRewriter) comparison(operator functionutils.OperatorType, reference *expressions.ReferenceExpression, literal *expressions.LiteralExpression) (expressions.Expression, bool, error) {
	handle, err := r.context.ComparisonFunction(operator, reference.Type(), literal.Type())
	if err != nil {
		var failure *functioncontext.CatalogError
		if errors.As(err, &failure) && failure.Category() == functioncontext.UnsupportedLookup {
			return nil, false, nil
		}
		return nil, false, err
	}
	call, err := expressions.NewCallExpression(r.context, handle, []expressions.Expression{reference, literal})
	if err != nil {
		return nil, false, err
	}
	return call, true, nil
}

// foldableBoolReference reports whether a Boolean target cannot carry NULL or a missing path.
func foldableBoolReference(reference *expressions.ReferenceExpression) bool {
	column := reference.GetExpr().GetColumnExpr().Info
	return column.DataType != schemapb.DataType_JSON && !column.Nullable && len(column.NestedPath) == 0
}

// canRewriteNotEqual reports whether NOT(IN [a]) is equivalent to != a.
// JSON scalar access preserves missing paths, nulls and type mismatches; keep the
// conservative non-JSON nested behavior.
func canRewriteNotEqual(reference *expressions.ReferenceExpression) bool {
	column := reference.GetExpr().GetColumnExpr().Info
	if column.DataType == schemapb.DataType_JSON {
		return true
	}
	return len(column.NestedPath) == 0
}

// literalsCoverBoolDomain reports whether the Boolean candidates include both TRUE and FALSE.
func literalsCoverBoolDomain(literals []*expressions.LiteralExpression) bool {
	hasTrue, hasFalse := false, false
	for _, literal := range literals {
		if literal.Value().Bool() {
			hasTrue = true
		} else {
			hasFalse = true
		}
	}
	return hasTrue && hasFalse
}

// templated reports whether the term's literals carry template provenance that
// must be preserved on the retained native term.
func templated(literals []*expressions.LiteralExpression) bool {
	for _, literal := range literals {
		if literal.TemplateVariableName() != "" {
			return true
		}
	}
	return false
}
