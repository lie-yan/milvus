package orchestration

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Evaluates this fixture's native equality predicates independently of optimizer helpers.
func scheduledFactoringTruth(t *testing.T, node *planpb.Expr, values map[int64]int) int {
	t.Helper()
	if atom := node.GetUnaryRangeExpr(); atom != nil {
		require.Equal(t, planpb.OpType_Equal, atom.Op)
		require.Equal(t, int64(1), atom.Value.GetInt64Val())
		value, present := values[atom.ColumnInfo.FieldId]
		require.True(t, present)
		return value
	}
	if unary := node.GetUnaryExpr(); unary != nil {
		require.Equal(t, planpb.UnaryExpr_Not, unary.Op)
		return 2 - scheduledFactoringTruth(t, unary.Child, values)
	}
	binary := node.GetBinaryExpr()
	require.NotNil(t, binary)
	left, right := scheduledFactoringTruth(t, binary.Left, values), scheduledFactoringTruth(t, binary.Right, values)
	if binary.Op == planpb.BinaryExpr_LogicalAnd {
		return min(left, right)
	}
	require.Equal(t, planpb.BinaryExpr_LogicalOr, binary.Op)
	return max(left, right)
}

func TestScheduledFactoringThreeValuedSemantics(t *testing.T) {
	f, a, b, c := factoringComparison(100, 1), factoringComparison(101, 1), factoringComparison(102, 1), factoringComparison(103, 1)
	for _, outer := range []planpb.BinaryExpr_BinaryOp{planpb.BinaryExpr_LogicalAnd, planpb.BinaryExpr_LogicalOr} {
		inner := planpb.BinaryExpr_LogicalAnd
		if outer == planpb.BinaryExpr_LogicalAnd {
			inner = planpb.BinaryExpr_LogicalOr
		}
		for _, source := range []*planpb.Expr{
			factoringLogical(outer, factoringLogical(inner, f, a), factoringLogical(inner, f, b)),
			factoringLogical(outer, f, factoringLogical(inner, f, a)),
			factoringLogical(outer, factoringLogical(inner, f, a), factoringLogical(inner, f, factoringLogical(inner, a, c))),
		} {
			for _, negate := range []bool{false, true} {
				input := source
				if negate {
					input = &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: input}}}
				}
				before := proto.Clone(input)
				validations := 0
				result, err := Optimize(input, factoringSchema(t), func(*planpb.Expr) error { validations++; return nil })
				require.NoError(t, err)
				require.Equal(t, 1, validations)
				require.Less(t, logicalBranchCount(factoringImport(t, result)), logicalBranchCount(factoringImport(t, input)))
				require.True(t, factoringImport(t, input).Type().Equal(factoringImport(t, result).Type()))
				require.True(t, proto.Equal(before, input))
				for x := 0; x < 3; x++ {
					for y := 0; y < 3; y++ {
						for z := 0; z < 3; z++ {
							for w := 0; w < 3; w++ {
								values := map[int64]int{100: x, 101: y, 102: z, 103: w}
								require.Equal(t, scheduledFactoringTruth(t, input, values), scheduledFactoringTruth(t, result, values))
							}
						}
					}
				}
			}
		}
	}
}

func TestScheduledFactoringBalancedExport(t *testing.T) {
	f := factoringComparison(100, 1)
	var source *planpb.Expr
	for value := int64(0); value < 17; value++ {
		branch := factoringLogical(planpb.BinaryExpr_LogicalAnd, f, factoringComparison(101, value))
		if source == nil {
			source = branch
		} else {
			source = factoringLogical(planpb.BinaryExpr_LogicalOr, source, branch)
		}
	}
	result, err := Optimize(source, factoringSchema(t), func(*planpb.Expr) error { return nil })
	require.NoError(t, err)
	require.True(t, proto.Equal(f, result.GetBinaryExpr().Left))
	var depth func(*planpb.Expr) (int, int)
	depth = func(e *planpb.Expr) (int, int) {
		if b := e.GetBinaryExpr(); b != nil {
			require.Equal(t, planpb.BinaryExpr_LogicalOr, b.Op)
			ld, ln := depth(b.Left)
			rd, rn := depth(b.Right)
			require.LessOrEqual(t, max(ld, rd)-min(ld, rd), 1)
			return 1 + max(ld, rd), ln + rn
		}
		require.NotNil(t, e.GetUnaryRangeExpr())
		return 0, 1
	}
	d, n := depth(result.GetBinaryExpr().Right)
	require.Equal(t, 17, n)
	require.Equal(t, 5, d)
}
