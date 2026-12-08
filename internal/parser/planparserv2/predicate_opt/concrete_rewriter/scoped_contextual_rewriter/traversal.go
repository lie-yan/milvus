package scoped_contextual_rewriter

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	scoped "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/scoped_reasoning"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"slices"
)

// Binds one conditional literal replacement to its original occurrence and proof.
type rewriteStep struct {
	// Owned path in the attempt source.
	path occurrencePath
	// Original predicate pointer at that path.
	source expressions.Expression
	// Exact-Type constant produced from the proof.
	literal *expressions.LiteralExpression
	// Uniform truth under this attempt's inputs.
	proof scoped.ScopedConclusion
	// Present only for nullable whole-conjunct neutralization.
	certificate *conjunctCertificate
}

// Keeps tentative children and evidence together so a refused parent rolls both back.
type rewriteResult struct {
	// Set only after a complete root traversal.
	owner *rewriteAttempt
	// Admission services retained for complete-region validation.
	rule *ScopedContextualRewriter
	// Tentative expression, never published before acceptance.
	expression expressions.Expression
	// Ordered, nonoverlapping replacement occurrences.
	steps []rewriteStep
}

// Returns only a validated and structurally beneficial rewrite.
func (a *rewriteAttempt) rewrite(rule *ScopedContextualRewriter) (utils.Optional[expressions.Expression], error) {
	result, err := a.rewriteTentative(rule)
	if err != nil {
		return utils.Optional[expressions.Expression]{}, err
	}
	return a.accept(result)
}

// Completes a private traversal without exposing conditional changes to the generic tree service.
func (a *rewriteAttempt) rewriteTentative(rule *ScopedContextualRewriter) (rewriteResult, error) {
	if err := a.checkAttempt(); err != nil {
		return rewriteResult{}, err
	}
	result, err := a.visit(rule, a.source, nil)
	if err != nil {
		return rewriteResult{}, err
	}
	result.owner = a
	result.rule = rule
	return result, nil
}

// Visits original children in order, freezing the guard and protecting its ancestors from substitution.
func (a *rewriteAttempt) visit(rule *ScopedContextualRewriter, source expressions.Expression, path occurrencePath) (rewriteResult, error) {
	original := rewriteResult{expression: source}
	if a.guard.path.isPrefixOf(path) {
		return original, nil
	}
	if a.guard.expression.Type().Nullable() {
		group, logical := source.(*expressions.LogicalExpression)
		if !logical || group.Operator() != expressions.And {
			return a.proveNullableConjunct(rule, source, path)
		}
	}
	if !a.guard.expression.Type().Nullable() && !path.isPrefixOf(a.guard.path) && source.Type().Kind() == schemapb.DataType_Bool {
		analysis := rule.extractor.Extract(source)
		if summary, exact := analysis.Summary().Get(); exact && summary.Operand().Equal(a.input.Operand()) {
			if proof, present := scoped.ProveUniformTruth(summary, a.input).Get(); present && proof.Kind() == scoped.KnownTruth {
				truth, _ := proof.Truth().Get()
				if truth != semantics.Null {
					eligible, err := rule.canOmit(source)
					if err != nil {
						return rewriteResult{}, err
					}
					if eligible {
						literal := expressions.NewLiteralExpression(semantics.NewBool(source.Type(), truth == semantics.True))
						return rewriteResult{expression: literal, steps: []rewriteStep{{path: slices.Clone(path), source: source, literal: literal, proof: proof}}}, nil
					}
				}
			}
		}
	}
	var children []expressions.Expression
	var steps []rewriteStep
	for i, count := 0, source.ChildCount(); i < count; i++ {
		child := source.ChildAt(i)
		result, err := a.visit(rule, child, path.extended(i))
		if err != nil {
			return rewriteResult{}, err
		}
		if result.expression != child {
			if children == nil {
				children = source.Children()
			}
			children[i] = result.expression
		}
		steps = append(steps, result.steps...)
	}
	if children == nil {
		return original, nil
	}
	admitted, err := canChangeScopedChildren(rule.context, source, children)
	if err != nil {
		return rewriteResult{}, err
	}
	if !admitted {
		return original, nil
	}
	rebuilt, err := source.WithChildren(children)
	if err != nil {
		return rewriteResult{}, err
	}
	return rewriteResult{expression: rebuilt, steps: steps}, nil
}

// Checks the scalar extraction subset for omission without executing any computations.
func (r *ScopedContextualRewriter) canOmit(source expressions.Expression) (bool, error) {
	invocations := true
	switch node := source.(type) {
	case *expressions.LiteralExpression, *expressions.ReferenceExpression:
		return true, nil
	case *expressions.LogicalExpression:
	case *expressions.CallExpression:
		metadata, err := node.Context().Metadata(node.Handle())
		if err != nil {
			return false, err
		}
		if node.ChildCount() != 2 {
			return false, nil
		}
		name, _ := metadata.BuiltInName().Get()
		if name == fu.BuiltInArrayContains || name == fu.BuiltInArrayContainsAny {
			return false, nil
		}
		if _, supported := functions.RecognizeScalarComparison(metadata, node.ChildAt(0).Type(), node.ChildAt(1).Type()); !supported {
			return false, nil
		}
	case *expressions.SpecialFormExpression:
		if node.Form() != expressions.In || !scopedMembershipShape(node.Children()) {
			return false, nil
		}
		// IN construction matches candidate domains; the shape check excludes nullable candidates.
		admitted, err := r.extractor.ComparisonAdmission().Check(r.context, fu.Equal, node.ChildAt(0).Type(), node.ChildAt(1).Type())
		if err != nil {
			return false, err
		}
		invocations = admitted
	default:
		return false, nil
	}
	admitted := invocations
	for i := 0; i < source.ChildCount(); i++ {
		eligible, err := r.canOmit(source.ChildAt(i))
		if err != nil {
			return false, err
		}
		admitted = admitted && eligible
	}
	return admitted, nil
}
