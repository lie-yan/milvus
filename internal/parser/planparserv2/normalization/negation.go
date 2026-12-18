package normalization

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Lowers NOT(col == value) to col != value where the negation is equivalently
// rewritable. JSON array equality is refused by the typed optimizer at import,
// so this native pass must own the flip to preserve the legacy visitor's output
// shape.
func normalizeNegatedEqualities(expr *planpb.Expr) *planpb.Expr {
	if expr == nil {
		return nil
	}

	switch real := expr.GetExpr().(type) {
	case *planpb.Expr_BinaryExpr:
		real.BinaryExpr.Left = normalizeNegatedEqualities(real.BinaryExpr.GetLeft())
		real.BinaryExpr.Right = normalizeNegatedEqualities(real.BinaryExpr.GetRight())
		return expr
	case *planpb.Expr_UnaryExpr:
		if real.UnaryExpr.GetOp() == planpb.UnaryExpr_Not {
			if flipped, ok := flipNegatedEqual(real.UnaryExpr.GetChild()); ok {
				return flipped
			}
		}
		real.UnaryExpr.Child = normalizeNegatedEqualities(real.UnaryExpr.GetChild())
		return expr
	case *planpb.Expr_BinaryArithExpr:
		real.BinaryArithExpr.Left = normalizeNegatedEqualities(real.BinaryArithExpr.GetLeft())
		real.BinaryArithExpr.Right = normalizeNegatedEqualities(real.BinaryArithExpr.GetRight())
		return expr
	case *planpb.Expr_CallExpr:
		for i, parameter := range real.CallExpr.GetFunctionParameters() {
			real.CallExpr.FunctionParameters[i] = normalizeNegatedEqualities(parameter)
		}
		return expr
	case *planpb.Expr_RandomSampleExpr:
		real.RandomSampleExpr.Predicate = normalizeNegatedEqualities(real.RandomSampleExpr.GetPredicate())
		return expr
	case *planpb.Expr_ElementFilterExpr:
		real.ElementFilterExpr.ElementExpr = normalizeNegatedEqualities(real.ElementFilterExpr.GetElementExpr())
		real.ElementFilterExpr.Predicate = normalizeNegatedEqualities(real.ElementFilterExpr.GetPredicate())
		return expr
	case *planpb.Expr_MatchExpr:
		real.MatchExpr.Predicate = normalizeNegatedEqualities(real.MatchExpr.GetPredicate())
		return expr
	default:
		return expr
	}
}

// Rewrites an Equal unary-range leaf into NotEqual in place, reporting whether
// the rewrite is semantically safe.
func flipNegatedEqual(child *planpb.Expr) (*planpb.Expr, bool) {
	if child == nil {
		return nil, false
	}
	unaryRange := child.GetUnaryRangeExpr()
	if unaryRange == nil || unaryRange.GetOp() != planpb.OpType_Equal {
		return nil, false
	}
	if !canRewriteNotEqual(unaryRange.GetColumnInfo(), unaryRange.GetValue()) {
		return nil, false
	}
	unaryRange.Op = planpb.OpType_NotEqual
	return child, true
}

// Reports whether NOT(col == value) can be rewritten as col != value without
// changing UNKNOWN results. JSON scalar and array comparisons preserve missing
// paths, nulls, and type mismatches as UNKNOWN. Keep the existing conservative
// behavior for non-JSON nested access.
func canRewriteNotEqual(col *planpb.ColumnInfo, value *planpb.GenericValue) bool {
	if col == nil {
		return false
	}
	switch valueCaseWithNil(value) {
	case "nil", "other":
		return false
	}
	if col.GetDataType() == schemapb.DataType_JSON {
		return true
	}
	return len(col.GetNestedPath()) == 0
}
