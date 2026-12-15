package common_factoring_rewriter

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/expression_fingerprint"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
)

// Confirms factor candidates without deciding whether they may be omitted or shared.
// Inputs are constructed immutable expressions from the same column-binding scope.
type factorMatcher struct {
	// Memoized fingerprints; replaceable locally in tests to force collisions.
	hash func(expressions.Expression) expression_fingerprint.Fingerprint
}

// Retains one expression hasher for repeated candidate checks.
func newFactorMatcher() *factorMatcher {
	hasher := &expression_fingerprint.ExpressionHasher{}
	return &factorMatcher{hash: hasher.Hash}
}

// Filters by fingerprint and confirms an exact counterpart, ignoring multiplicity.
func (m *factorMatcher) contains(candidates []expressions.Expression, target expressions.Expression) bool {
	targetHash := m.hash(target)
	for _, candidate := range candidates {
		if m.hash(candidate) == targetHash && candidate.EquivalentConservatively(target) {
			return true
		}
	}
	return false
}

// Builds a set view with first-occurrence representatives; never changes source operands.
// A digest bucket can retain several unequal structures. This is not a rewrite.
func (m *factorMatcher) deduplicateFactors(operands []expressions.Expression) []expressions.Expression {
	buckets := make(map[expression_fingerprint.Fingerprint][]expressions.Expression)
	result := make([]expressions.Expression, 0, len(operands))
	for _, operand := range operands {
		fp := m.hash(operand)
		if m.contains(buckets[fp], operand) {
			continue
		}
		buckets[fp] = append(buckets[fp], operand)
		result = append(result, operand)
	}
	return result
}
