package rewriter

import (
	"fmt"
	"math/bits"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/exprutil"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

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
				require.Equal(t, leaves, exprutil.FlattenLogicalExpr(chain.GetBinaryExpr()))
				nested := exprutil.BuildBalancedBinary(op, leaves[1:])
				require.Equal(t, leaves, spliceLogicalParts([]*planpb.Expr{leaves[0], nested}, op))
				require.Equal(t, leaves, appendFlattened([]*planpb.Expr{leaves[0]}, nested, op))
				legacy := exprutil.BuildBalancedBinary(op, leaves)
				validations := 0
				candidate, err := builtin.Optimize(chain, schema, func(*planpb.Expr) error { validations++; return nil })
				require.NoError(t, err)
				require.Equal(t, 1, validations)
				require.True(t, proto.Equal(snapshot, chain))
				for _, result := range []*planpb.Expr{legacy, candidate} {
					require.LessOrEqual(t, treeDepth(result), bits.Len(uint(n-1))+1)
					actual := exprutil.FlattenLogicalExpr(result.GetBinaryExpr())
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
	mixed := exprutil.BuildBalancedBinary(planpb.BinaryExpr_LogicalOr, []*planpb.Expr{b, c})
	parts := []*planpb.Expr{a, mixed}
	require.Equal(t, parts, spliceLogicalParts(parts, planpb.BinaryExpr_LogicalAnd))
	require.Equal(t, parts, appendFlattened([]*planpb.Expr{a}, mixed, planpb.BinaryExpr_LogicalAnd))
	balanced := exprutil.BalanceLogicalExpr(exprutil.BuildBalancedBinary(planpb.BinaryExpr_LogicalAnd, parts))
	require.True(t, balanced.IsTemplate)
	require.Equal(t, parts, exprutil.FlattenLogicalExpr(balanced.GetBinaryExpr()))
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
				body := exprutil.BuildBalancedBinary(op, []*planpb.Expr{
					newUnaryRangeExpr(column, left, &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: 1}}),
					newUnaryRangeExpr(column, right, &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: 4}}),
				})
				source := &planpb.Expr{Expr: &planpb.Expr_MatchExpr{MatchExpr: &planpb.MatchExpr{Predicate: body}}}
				if scope == "element_filter" {
					source = &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{ElementExpr: body}}}
				}
				for _, enabled := range []bool{false, true} {
					result := RewriteExprWithConfig(proto.CloneOf(source), enabled)
					require.True(t, proto.Equal(source, result))
				}
			})
		}
	}
}
