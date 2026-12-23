// Package normalization prepares native predicates independently of optional optimization.
package normalization

import "github.com/milvus-io/milvus/pkg/v3/proto/planpb"

// Normalize lowers membership and empty-array comparisons after binding.
// Predicate constants must already be executable. Retain the returned root.
func Normalize(expr *planpb.Expr) *planpb.Expr {
	expr = normalizeTermExprs(expr)
	return normalizeEmptyArrayComparisons(expr)
}
