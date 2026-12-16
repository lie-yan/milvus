package rewriter

import (
	"fmt"
	"math/bits"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Patches retained visitor rules without bypassing normalization; tests must not run in parallel.
// Deleted C01–C13 IDs remain dataset labels and create neither patches nor counters.
func OmitLegacyRulesForTest(t testing.TB, ids ...string) map[string]int {
	t.Helper()
	calls := make(map[string]int, len(ids))
	requested := make(map[string]bool, len(ids))
	for _, id := range ids {
		if requested[id] {
			t.Fatalf("duplicate omission %s", id)
		}
		requested[id] = true
		switch id {
		case "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10", "C11", "C12", "C13":
			continue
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
			t.Fatalf("no isolated omission hook for %s", id)
		}
		t.Cleanup(func() { patch.UnPatch() })
	}
	return calls
}

// Uses opaque leaves to prevent scalar merging from masking flatten/export behavior.
// Direct Optimize intentionally supplies an unbalanced input without legacy C18-C21.
func TestLegacyOmissionTailStructure(t *testing.T) {
	schema, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{})
	require.NoError(t, err)
	for _, op := range []planpb.BinaryExpr_BinaryOp{planpb.BinaryExpr_LogicalAnd, planpb.BinaryExpr_LogicalOr} {
		for _, n := range []int{3, 17, 129} {
			t.Run(fmt.Sprintf("%s/%d", op, n), func(t *testing.T) {
				leaves := make([]*planpb.Expr, n)
				for i := range leaves {
					leaves[i] = &planpb.Expr{Expr: &planpb.Expr_ExistsExpr{ExistsExpr: &planpb.ExistsExpr{Info: &planpb.ColumnInfo{FieldId: 103, DataType: schemapb.DataType_JSON, NestedPath: []string{fmt.Sprint(i)}}}}}
				}
				chain := leaves[0]
				for _, leaf := range leaves[1:] {
					chain = &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: op, Left: chain, Right: leaf}}}
				}
				snapshot := proto.Clone(chain)
				// C18, C19, C20 preserve order when visited operands expose a new chain.
				require.Equal(t, leaves, flattenLogicalExpr(chain.GetBinaryExpr()))
				nested := buildBalancedBinary(op, leaves[1:])
				require.Equal(t, leaves, spliceLogicalParts([]*planpb.Expr{leaves[0], nested}, op))
				require.Equal(t, leaves, appendFlattened([]*planpb.Expr{leaves[0]}, nested, op))
				legacy := buildBalancedBinary(op, leaves)
				validations := 0
				candidate, err := builtin.Optimize(chain, schema, func(*planpb.Expr) error { validations++; return nil })
				require.NoError(t, err)
				require.Equal(t, 1, validations)
				require.True(t, proto.Equal(snapshot, chain))
				for _, result := range []*planpb.Expr{legacy, candidate} {
					require.LessOrEqual(t, treeDepth(result), bits.Len(uint(n-1))+1)
					actual := flattenLogicalExpr(result.GetBinaryExpr())
					require.Len(t, actual, n)
					for i := range leaves {
						require.True(t, proto.Equal(leaves[i], actual[i]), "operand %d", i)
					}
				}
			})
		}
	}
}

func TestLegacyOmissionTailTemplateAndMixedBoundary(t *testing.T) {
	a, b, c := newAlwaysTrueExpr(), newAlwaysFalseExpr(), newAlwaysTrueExpr()
	b.IsTemplate = true
	mixed := buildBalancedBinary(planpb.BinaryExpr_LogicalOr, []*planpb.Expr{b, c})
	parts := []*planpb.Expr{a, mixed}
	require.Equal(t, parts, spliceLogicalParts(parts, planpb.BinaryExpr_LogicalAnd))
	require.Equal(t, parts, appendFlattened([]*planpb.Expr{a}, mixed, planpb.BinaryExpr_LogicalAnd))
	balanced := BalanceLogicalExpr(buildBalancedBinary(planpb.BinaryExpr_LogicalAnd, parts))
	require.True(t, balanced.IsTemplate)
	require.Equal(t, parts, flattenLogicalExpr(balanced.GetBinaryExpr()))
	// Pre-binding balancing must keep constants and the template-bearing node.
	require.Same(t, mixed, balanced.GetBinaryExpr().Right)
}

// Both wrappers must bypass the retired equality and range schedules.
func TestLegacyOmissionScopedCallers(t *testing.T) {
	for _, scope := range []string{"match", "element_filter"} {
		for _, op := range []planpb.BinaryExpr_BinaryOp{planpb.BinaryExpr_LogicalAnd, planpb.BinaryExpr_LogicalOr} {
			t.Run(fmt.Sprintf("%s/%s", scope, op), func(t *testing.T) {
				column := &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Int64, IsElementLevel: true, Nullable: true}
				left, right := planpb.OpType_GreaterThan, planpb.OpType_LessThan
				if op == planpb.BinaryExpr_LogicalOr {
					left, right = planpb.OpType_Equal, planpb.OpType_Equal
				}
				body := buildBalancedBinary(op, []*planpb.Expr{
					newUnaryRangeExpr(column, left, &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: 1}}),
					newUnaryRangeExpr(column, right, &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: 4}}),
				})
				source := &planpb.Expr{Expr: &planpb.Expr_MatchExpr{MatchExpr: &planpb.MatchExpr{Predicate: body}}}
				if scope == "element_filter" {
					source = &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{ElementExpr: body}}}
				}
				calls := OmitLegacyRulesForTest(t, "C01", "C10")
				for _, enabled := range []bool{false, true} {
					result := RewriteExprWithConfig(proto.CloneOf(source), enabled)
					require.True(t, proto.Equal(source, result))
					require.NotContains(t, calls, "C01")
					require.NotContains(t, calls, "C10")
				}
			})
		}
	}
}
