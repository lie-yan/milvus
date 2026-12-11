package rewriter

import (
	"testing"

	"github.com/bytedance/mockey"

	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// OmitLegacyRulesForTest bypasses selected scalar rules, constant cleanup or factoring in the real visitor,
// including recursive calls from factoring. It leaves normalization, traversal,
// other rules and configuration reads intact. Tests using it must not run in parallel.
// The returned counters distinguish an omitted invocation from an unreachable rule.
// Structural helpers and mixed-purpose unary traversal deliberately have no blanket hook:
// bypassing those functions would also remove responsibilities outside the candidate.
func OmitLegacyRulesForTest(t testing.TB, ids ...string) map[string]int {
	t.Helper()
	methods := map[string]interface{}{
		"C01": (*visitor).combineOrEqualsToIn,
		"C02": (*visitor).combineAndNotEqualsToNotIn,
		"C03": (*visitor).combineOrInWithIn,
		"C04": (*visitor).combineAndInWithIn,
		"C05": (*visitor).combineAndInWithEqual,
		"C06": (*visitor).combineOrInWithEqual,
		"C07": (*visitor).combineAndInWithNotEqual,
		"C08": (*visitor).combineOrInWithNotEqual,
		"C09": (*visitor).combineAndInWithRange,
		"C11": (*visitor).combineOrRangePredicates,
		"C12": (*visitor).combineAndBinaryRanges,
		"C13": (*visitor).combineOrBinaryRanges,
	}
	calls := make(map[string]int, len(ids))
	for _, id := range ids {
		if _, duplicate := calls[id]; duplicate {
			t.Fatalf("duplicate omission %s", id)
		}
		calls[id] = 0
		var patch *mockey.Mocker
		switch id {
		case "factor_or", "factor_and":
			target := (*visitor).factorCommonOrPredicates
			if id == "factor_and" {
				target = (*visitor).factorCommonAndPredicates
			}
			patch = mockey.Mock(target).To(func(_ *visitor, _ []*planpb.Expr) *planpb.Expr {
				calls[id]++
				return nil
			}).Build()
		case "C10":
			patch = mockey.Mock(combineAndRangePredicates).To(func(parts []*planpb.Expr, _ func(*planpb.ColumnInfo) bool) []*planpb.Expr {
				calls[id]++
				return parts
			}).Build()
		case "C14":
			patch = mockey.Mock((*visitor).visitValueExpr).To(func(_ *visitor, _ *planpb.ValueExpr, original *planpb.Expr) interface{} {
				calls[id]++
				return original
			}).Build()
		case "C16":
			patch = mockey.Mock(dropLogicalConstants).To(func(parts []*planpb.Expr, _ planpb.BinaryExpr_BinaryOp) ([]*planpb.Expr, bool) {
				calls[id]++
				return parts, false
			}).Build()
		case "C17":
			patch = mockey.Mock(foldBinary).To(func(op planpb.BinaryExpr_BinaryOp, parts []*planpb.Expr) *planpb.Expr {
				calls[id]++
				return buildBalancedBinary(op, parts)
			}).Build()
		default:
			if target, ok := methods[id]; ok {
				patch = mockey.Mock(target).To(func(_ *visitor, parts []*planpb.Expr) []*planpb.Expr {
					calls[id]++
					return parts
				}).Build()
			} else {
				t.Fatalf("no isolated omission hook for %s", id)
			}
		}
		t.Cleanup(func() { patch.UnPatch() })
	}
	return calls
}
