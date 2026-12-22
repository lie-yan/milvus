// Package normalization prepares native predicates independently of optional optimization.
package normalization

import "github.com/milvus-io/milvus/pkg/v3/proto/planpb"

// Lowers membership and empty-array comparisons, rewrites negated equalities,
// then prepares executable predicate leaves. Call after template binding; callers must
// retain the returned root.
func Normalize(expr *planpb.Expr) *planpb.Expr {
	expr = normalizeTermExprs(expr)
	expr = normalizeEmptyArrayComparisons(expr)
	expr = normalizeNegatedEqualities(expr)
	return normalizePredicate(expr)
}

// Only predicate positions accept executable Boolean constants. In particular,
// a Boolean argument to a function must remain a scalar ValueExpr.
func normalizePredicate(expr *planpb.Expr) *planpb.Expr {
	switch node := expr.GetExpr().(type) {
	case *planpb.Expr_BinaryExpr:
		node.BinaryExpr.Left = normalizePredicate(node.BinaryExpr.GetLeft())
		node.BinaryExpr.Right = normalizePredicate(node.BinaryExpr.GetRight())
	case *planpb.Expr_UnaryExpr:
		node.UnaryExpr.Child = normalizePredicate(node.UnaryExpr.GetChild())
	case *planpb.Expr_RandomSampleExpr:
		node.RandomSampleExpr.Predicate = normalizePredicate(node.RandomSampleExpr.GetPredicate())
	case *planpb.Expr_ElementFilterExpr:
		node.ElementFilterExpr.Predicate = normalizePredicate(node.ElementFilterExpr.GetPredicate())
		node.ElementFilterExpr.ElementExpr = normalizePredicate(node.ElementFilterExpr.GetElementExpr())
	case *planpb.Expr_MatchExpr:
		node.MatchExpr.Predicate = normalizePredicate(node.MatchExpr.GetPredicate())
	case *planpb.Expr_ValueExpr:
		if value, ok := node.ValueExpr.GetValue().GetVal().(*planpb.GenericValue_BoolVal); ok {
			truth := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
			if value.BoolVal {
				return truth
			}
			return &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{
				Op: planpb.UnaryExpr_Not, Child: truth,
			}}}
		}
	}
	return expr
}
