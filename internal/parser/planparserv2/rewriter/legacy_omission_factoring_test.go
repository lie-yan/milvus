package rewriter_test

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	parser "github.com/milvus-io/milvus/internal/parser/planparserv2"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/rewriter"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Keeps the opaque C16 witness intact while verifying restoration for admitted scalar residuals.
func TestLegacyOmissionTailScalarFactoringDependency(t *testing.T) {
	omissionConfig(t)(true, false)
	schema, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 101, Name: "x", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: 102, Name: "n", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: 103, Name: "m", DataType: schemapb.DataType_Int64, Nullable: true},
	}})
	require.NoError(t, err)
	parse := func(query string) *planpb.Expr {
		e, err := parser.ParseExpr(schema, query, nil)
		require.NoError(t, err)
		return e
	}
	factor, a, b := parse("x > 5"), parse("n > 7"), parse("m > 9")
	source := tailLogical(planpb.BinaryExpr_LogicalOr, tailConstant(false), tailLogical(planpb.BinaryExpr_LogicalOr,
		tailLogical(planpb.BinaryExpr_LogicalAnd, factor, a),
		tailLogical(planpb.BinaryExpr_LogicalAnd, proto.Clone(factor).(*planpb.Expr), b)))
	baseline := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
	calls := rewriter.OmitLegacyRulesForTest(t, "C16")
	omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
	require.Positive(t, calls["C16"])
	observation := observeOmissionAttempt(t)
	served := builtin.Apply(omitted, schema, func(*planpb.Expr) error { return nil })
	require.NoError(t, observation.err)
	require.Equal(t, 1, observation.attempts)
	require.Equal(t, 1, observation.validations)
	require.Same(t, observation.candidate, served)
	require.True(t, proto.Equal(observation.snapshot, omitted))
	var count func(*planpb.Expr) int
	count = func(e *planpb.Expr) int {
		if u := e.GetUnaryRangeExpr(); u != nil && u.ColumnInfo.FieldId == 101 {
			return 1
		}
		if b := e.GetBinaryExpr(); b != nil {
			return count(b.Left) + count(b.Right)
		}
		return 0
	}
	require.Equal(t, 1, count(baseline))
	require.Equal(t, 2, count(omitted))
	require.Equal(t, 1, count(served))
	// FALSE=0, UNKNOWN=1, TRUE=2, independently interpreted with Kleene min/max.
	var truth func(*planpb.Expr, map[int64]int) int
	truth = func(e *planpb.Expr, values map[int64]int) int {
		if e.GetAlwaysTrueExpr() != nil {
			return 2
		}
		if u := e.GetUnaryExpr(); u != nil {
			require.Equal(t, planpb.UnaryExpr_Not, u.Op)
			return 2 - truth(u.Child, values)
		}
		if u := e.GetUnaryRangeExpr(); u != nil {
			require.Equal(t, planpb.OpType_GreaterThan, u.Op)
			require.Equal(t, map[int64]int64{101: 5, 102: 7, 103: 9}[u.ColumnInfo.FieldId], u.Value.GetInt64Val())
			return values[u.ColumnInfo.FieldId]
		}
		b := e.GetBinaryExpr()
		require.NotNil(t, b)
		left, right := truth(b.Left, values), truth(b.Right, values)
		if b.Op == planpb.BinaryExpr_LogicalAnd {
			return min(left, right)
		}
		require.Equal(t, planpb.BinaryExpr_LogicalOr, b.Op)
		return max(left, right)
	}
	for x := 0; x < 3; x++ {
		for n := 0; n < 3; n++ {
			for m := 0; m < 3; m++ {
				values := map[int64]int{101: x, 102: n, 103: m}
				want := min(x, max(n, m))
				for _, e := range []*planpb.Expr{source, baseline, omitted, served} {
					require.Equal(t, want, truth(e, values))
				}
			}
		}
	}
}
