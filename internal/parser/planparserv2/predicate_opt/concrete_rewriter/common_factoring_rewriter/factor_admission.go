package common_factoring_rewriter

import (
	"math"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/boolean_cleanup"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
)

// Separates factor selection from safety checks on affected groups.
type factorAdmission struct {
	// Existing omission policy; its context resolves IN equality.
	cleanup *boolean_cleanup.BooleanCleanupAnalyzer
	// Collision-checked grouping of admitted factors.
	matcher *factorMatcher
}

// Uses the attempt's context for IN; comparison calls retain their own contexts.
func newFactorAdmission(context *functioncontext.FunctionContext) *factorAdmission {
	return &factorAdmission{
		cleanup: boolean_cleanup.NewBooleanCleanupAnalyzer(context),
		matcher: newFactorMatcher(),
	}
}

// Admits plain-column scalar comparisons and nonempty literal IN predicates.
// Unsupported shapes are misses; catalog failures propagate unchanged.
func (a *factorAdmission) canFactor(node expressions.Expression) (bool, error) {
	switch node := node.(type) {
	case *expressions.CallExpression:
		metadata, err := node.Context().Metadata(node.Handle())
		if err != nil {
			return false, err
		}
		if node.ChildCount() != 2 {
			return false, nil
		}
		if _, ok := functions.RecognizeScalarComparison(metadata, node.ChildAt(0).Type(), node.ChildAt(1).Type()); !ok {
			return false, nil
		}
		left, right := node.ChildAt(0), node.ChildAt(1)
		if (!plainFactorReference(left) || !scalarFactorLiteral(right)) &&
			(!plainFactorReference(right) || !scalarFactorLiteral(left)) {
			return false, nil
		}
	case *expressions.SpecialFormExpression:
		if node.Form() != expressions.In || node.ChildCount() < 2 || !plainFactorReference(node.ChildAt(0)) {
			return false, nil
		}
		for i := 1; i < node.ChildCount(); i++ {
			candidate := node.ChildAt(i)
			if !scalarFactorLiteral(candidate) || candidate.Type().Nullable() {
				return false, nil
			}
		}
	default:
		return false, nil
	}
	// Reuse the existing classified-operation and NULL-policy safety contract.
	return a.cleanup.CanOmit(node)
}

// Selects and groups candidates without changing source operands or admitting residuals.
func (a *factorAdmission) admittedFactors(operands []expressions.Expression) ([]expressions.Expression, error) {
	admitted := make([]expressions.Expression, 0, len(operands))
	for _, operand := range operands {
		ok, err := a.canFactor(operand)
		if err != nil {
			return nil, err
		}
		if ok {
			admitted = append(admitted, operand)
		}
	}
	return a.matcher.deduplicateFactors(admitted), nil
}

// Requires safe affected computations and unchanged complete type.
// The caller separately proves the proposed factoring or absorption identity.
func (a *factorAdmission) canReplace(source, candidate expressions.Expression) (bool, error) {
	safeSource, err := a.cleanup.CanOmit(source)
	if err != nil {
		return false, err
	}
	safeCandidate, err := a.cleanup.CanOmit(candidate)
	if err != nil {
		return false, err
	}
	return safeSource && safeCandidate && source.Type().Equal(candidate.Type()), nil
}

// Excludes paths, element scope and scalar domains outside the comparison contract.
func plainFactorReference(node expressions.Expression) bool {
	reference, ok := node.(*expressions.ReferenceExpression)
	if !ok || !functions.IsScalarComparisonDomain(functionutils.Equal, reference.Type(), reference.Type()) {
		return false
	}
	carrier, _ := reference.ToExpr()
	column := carrier.GetColumnExpr().Info
	return len(column.NestedPath) == 0 && !column.IsElementLevel
}

// Excludes NULL, composites and NaN without coercing values or signed zero.
func scalarFactorLiteral(node expressions.Expression) bool {
	literal, ok := node.(*expressions.LiteralExpression)
	if !ok || literal.Value().IsNull() || !functions.IsScalarComparisonDomain(functionutils.Equal, literal.Type(), literal.Type()) {
		return false
	}
	if _, floating := literal.Type().FloatWidth(); floating {
		return !math.IsNaN(literal.Value().Float())
	}
	return true
}
