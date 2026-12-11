package rewriter_test

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	parser "github.com/milvus-io/milvus/internal/parser/planparserv2"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/rewriter"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func tailConstant(value bool) *planpb.Expr {
	e := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	if !value {
		return &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: e}}}
	}
	return e
}

func tailLogical(op planpb.BinaryExpr_BinaryOp, left, right *planpb.Expr) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: op, Left: left, Right: right}}}
}

// Synthetic bound trees isolate tail cleanup from parser constant folding.
// This tests three-valued results, not merely which rows pass the filter.
func TestLegacyOmissionTailNullableCleanup(t *testing.T) {
	for _, op := range []planpb.BinaryExpr_BinaryOp{planpb.BinaryExpr_LogicalAnd, planpb.BinaryExpr_LogicalOr} {
		for _, value := range []bool{false, true} {
			for _, constantFirst := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%t/first=%t", op, value, constantFirst), func(t *testing.T) {
					omissionConfig(t)(true, false)
					schema := omissionSchema(t)
					atom, err := parser.ParseExpr(schema, "n > 5", nil)
					require.NoError(t, err)
					left, right := atom, tailConstant(value)
					if constantFirst {
						left, right = right, left
					}
					source := tailLogical(op, left, right)
					baseline := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
					calls := rewriter.OmitLegacyRulesForTest(t, "C16", "C17")
					omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
					require.Positive(t, calls["C16"])
					require.Positive(t, calls["C17"])
					observation := observeOmissionAttempt(t)
					served := builtin.Apply(omitted, schema, func(*planpb.Expr) error { return nil })
					require.NoError(t, observation.err)
					require.Equal(t, 1, observation.validations)
					require.Same(t, observation.candidate, served)
					require.True(t, proto.Equal(observation.snapshot, omitted))
					require.False(t, proto.Equal(omitted, served))
					for _, state := range []int{-1, 0, 1} { // UNKNOWN, FALSE, TRUE for n > 5
						want := state
						if op == planpb.BinaryExpr_LogicalAnd && !value {
							want = 0
						}
						if op == planpb.BinaryExpr_LogicalOr && value {
							want = 1
						}
						for _, candidate := range []*planpb.Expr{source, baseline, omitted, served} {
							require.Equal(t, want, tailTruth(t, candidate, state))
						}
					}
				})
			}
		}
	}
}

func tailTruth(t *testing.T, e *planpb.Expr, atom int) int {
	t.Helper()
	if e.GetAlwaysTrueExpr() != nil {
		return 1
	}
	if u := e.GetUnaryExpr(); u != nil {
		v := tailTruth(t, u.Child, atom)
		if v < 0 {
			return v
		}
		return 1 - v
	}
	if u := e.GetUnaryRangeExpr(); u != nil {
		require.Equal(t, int64(102), u.ColumnInfo.FieldId)
		require.Equal(t, planpb.OpType_GreaterThan, u.Op)
		require.Equal(t, int64(5), u.Value.GetInt64Val())
		return atom
	}
	if b := e.GetBinaryExpr(); b != nil {
		l, r := tailTruth(t, b.Left, atom), tailTruth(t, b.Right, atom)
		if b.Op == planpb.BinaryExpr_LogicalAnd {
			if l == 0 || r == 0 {
				return 0
			}
			if l < 0 || r < 0 {
				return -1
			}
			return 1
		}
		require.Equal(t, planpb.BinaryExpr_LogicalOr, b.Op)
		if l == 1 || r == 1 {
			return 1
		}
		if l < 0 || r < 0 {
			return -1
		}
		return 0
	}
	t.Fatalf("unsupported tail oracle node %T", e.Expr)
	return 0
}

func TestLegacyOmissionTailOpaqueRetention(t *testing.T) {
	for _, op := range []planpb.BinaryExpr_BinaryOp{planpb.BinaryExpr_LogicalAnd, planpb.BinaryExpr_LogicalOr} {
		for _, decisive := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/decisive=%t", op, decisive), func(t *testing.T) {
				omissionConfig(t)(true, false)
				schema := omissionSchema(t)
				opaque, err := parser.ParseExpr(schema, `exists j["k"]`, nil)
				require.NoError(t, err)
				value := op == planpb.BinaryExpr_LogicalAnd
				if decisive {
					value = !value
				}
				source := tailLogical(op, tailConstant(value), opaque)
				baseline := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
				rewriter.OmitLegacyRulesForTest(t, "C16", "C17")
				omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
				observation := observeOmissionAttempt(t)
				served := builtin.Apply(omitted, schema, func(*planpb.Expr) error { return nil })
				require.NoError(t, observation.err)
				require.Equal(t, 1, observation.validations)
				require.Same(t, observation.candidate, served)
				require.True(t, proto.Equal(observation.snapshot, omitted))
				if decisive {
					require.NotNil(t, served.GetBinaryExpr(), "opaque computation cannot be omitted")
					require.False(t, proto.Equal(baseline, served), "legacy absorption is deliberately not reproduced")
					b := served.GetBinaryExpr()
					require.True(t, proto.Equal(opaque, b.Left) || proto.Equal(opaque, b.Right))
				} else {
					require.True(t, proto.Equal(opaque, served))
				}
			})
		}
	}
}

// C16 is a factoring prerequisite, not just duplicated final cleanup: a neutral
// constant can hide the common factor until after the factoring opportunity.
func TestLegacyOmissionTailFactoringDependency(t *testing.T) {
	omissionConfig(t)(true, false)
	schema := omissionSchema(t)
	parse := func(query string) *planpb.Expr {
		e, err := parser.ParseExpr(schema, query, nil)
		require.NoError(t, err)
		return e
	}
	factor := parse("x > 5")
	a, b := parse(`exists j["a"]`), parse(`exists j["b"]`)
	source := tailLogical(planpb.BinaryExpr_LogicalOr, tailConstant(false), tailLogical(planpb.BinaryExpr_LogicalOr,
		tailLogical(planpb.BinaryExpr_LogicalAnd, proto.Clone(factor).(*planpb.Expr), a),
		tailLogical(planpb.BinaryExpr_LogicalAnd, proto.Clone(factor).(*planpb.Expr), b)))
	baseline := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
	calls := rewriter.OmitLegacyRulesForTest(t, "C16")
	omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
	require.Positive(t, calls["C16"])
	observation := observeOmissionAttempt(t)
	served := builtin.Apply(omitted, schema, func(*planpb.Expr) error { return nil })
	require.NoError(t, observation.err)
	require.Equal(t, 1, observation.validations)
	require.Same(t, observation.candidate, served)
	require.True(t, proto.Equal(observation.snapshot, omitted))
	var count func(*planpb.Expr) int
	count = func(e *planpb.Expr) int {
		if proto.Equal(e, factor) {
			return 1
		}
		if b := e.GetBinaryExpr(); b != nil {
			return count(b.Left) + count(b.Right)
		}
		return 0
	}
	require.Equal(t, 1, count(baseline))
	require.Equal(t, 2, count(omitted))
	require.Equal(t, 2, count(served), "accepted built-in cleanup does not restore general factoring")
}
