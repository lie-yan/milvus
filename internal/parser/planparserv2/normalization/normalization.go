// Package normalization prepares native predicates independently of optional optimization.
package normalization

import "github.com/milvus-io/milvus/pkg/v3/proto/planpb"

// Lowers membership and empty-array comparisons, rewrites negated equalities,
// then orders term values in place. Call after template binding; callers must
// retain the returned root.
func Normalize(expr *planpb.Expr) *planpb.Expr {
	expr = normalizeTermExprs(expr)
	expr = normalizeEmptyArrayComparisons(expr)
	expr = normalizeNegatedEqualities(expr)
	orderTerms(expr)
	return expr
}

// Preserves the legacy visitor's narrower coverage; MATCH, calls and arithmetic remain boundaries.
func orderTerms(expr *planpb.Expr) {
	switch node := expr.GetExpr().(type) {
	case *planpb.Expr_BinaryExpr:
		orderTerms(node.BinaryExpr.GetLeft())
		orderTerms(node.BinaryExpr.GetRight())
	case *planpb.Expr_UnaryExpr:
		orderTerms(node.UnaryExpr.GetChild())
	case *planpb.Expr_RandomSampleExpr:
		orderTerms(node.RandomSampleExpr.GetPredicate())
	case *planpb.Expr_ElementFilterExpr:
		orderTerms(node.ElementFilterExpr.GetPredicate())
		orderTerms(node.ElementFilterExpr.GetElementExpr())
	case *planpb.Expr_TermExpr:
		if node.TermExpr != nil {
			node.TermExpr.Values = sortValues(node.TermExpr.GetValues())
		}
	}
}
