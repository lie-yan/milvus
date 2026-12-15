package rewriter_test

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	parser "github.com/milvus-io/milvus/internal/parser/planparserv2"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/rewriter"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestLegacyOmissionScalarBoundary(t *testing.T) {
	// Each oracle is independent of both rewrite implementations. This corpus
	// establishes harness sensitivity, not exhaustive domain/native parity.
	cases := scalarOmissionCases()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			configure := omissionConfig(t)
			helper := omissionSchema(t)
			configure(true, false)
			baseline, err := parser.ParseExpr(helper, tc.query, nil)
			require.NoError(t, err)
			counts := rewriter.OmitLegacyRulesForTest(t, tc.ids...)
			omitted, err := parser.ParseExpr(helper, tc.query, nil)
			require.NoError(t, err)
			for _, id := range tc.ids {
				require.Positive(t, counts[id], "omitted rule must be reached: %s", id)
			}
			require.Equal(t, tc.shadowed, proto.Equal(baseline, omitted), "omission sensitivity")
			observation := observeOmissionAttempt(t)
			configure(true, true)
			served, err := parser.ParseExpr(helper, tc.query, nil)
			require.NoError(t, err)
			require.Equal(t, 1, observation.attempts)
			require.NoError(t, observation.err)
			require.Equal(t, 1, observation.validations)
			require.Same(t, observation.candidate, served)
			require.True(t, proto.Equal(omitted, observation.snapshot))
			require.True(t, proto.Equal(observation.snapshot, observation.source), "built-in must not mutate its source")
			if !tc.shadowed {
				require.False(t, proto.Equal(omitted, served), "acceptance alone is not rewrite evidence")
				require.Less(t, omissionAtomCount(served), omissionAtomCount(omitted), "export shape changes alone are not simplification evidence")
			}
			for x := int64(-2); x <= 52; x++ {
				for _, expr := range []*planpb.Expr{baseline, omitted, served} {
					require.Equal(t, boolTri(tc.want(x)), evalOracle(t, expr, oracleRow{101: x}, nil), "x=%d", x)
				}
			}
			t.Logf("omitted=%v calls=%v shadowed=%t accepted=true changed=%t", tc.ids, counts, tc.shadowed, !proto.Equal(omitted, served))
		})
	}
}

func TestLegacyOmissionRefusalAndNormalization(t *testing.T) {
	configure := omissionConfig(t)
	helper := omissionSchema(t)
	configure(true, false)
	counts := rewriter.OmitLegacyRulesForTest(t, "C01")
	// Mixed JSON membership and empty ARRAY equality must still be lowered by
	// earlier legacy stages even when the built-in attempt refuses a JSON path.
	query := `(x == 1 or x == 3) and j["k"] in [1, "v"] and a == []`
	omitted, err := parser.ParseExpr(helper, query, nil)
	require.NoError(t, err)
	require.Positive(t, counts["C01"])
	observation := observeOmissionAttempt(t)
	configure(true, true)
	served, err := parser.ParseExpr(helper, query, nil)
	require.NoError(t, err)
	require.Equal(t, 1, observation.attempts)
	require.ErrorIs(t, observation.err, merr.ErrServiceUnimplemented)
	require.Nil(t, observation.candidate)
	require.Zero(t, observation.validations)
	require.Same(t, observation.source, served)
	require.True(t, proto.Equal(observation.snapshot, served))
	// Legacy groups use map iteration, so compare normalization properties rather
	// than relying on order between independently parsed multi-column expressions.
	for _, source := range []*planpb.Expr{omitted, served} {
		jsonLeaves, lengths := 0, 0
		var walk func(*planpb.Expr)
		walk = func(e *planpb.Expr) {
			if b := e.GetBinaryExpr(); b != nil {
				walk(b.Left)
				walk(b.Right)
			}
			if u := e.GetUnaryExpr(); u != nil {
				walk(u.Child)
			}
			if u := e.GetUnaryRangeExpr(); u != nil && u.ColumnInfo.GetDataType() == schemapb.DataType_JSON {
				jsonLeaves++
			}
			if a := e.GetBinaryArithOpEvalRangeExpr(); a != nil && a.ArithOp == planpb.ArithOpType_ArrayLength {
				lengths++
				require.Equal(t, int64(0), a.Value.GetInt64Val())
			}
		}
		walk(source)
		require.Equal(t, 2, jsonLeaves)
		require.Equal(t, 1, lengths)
	}
}

func TestLegacyOmissionSyntheticCleanupBoundary(t *testing.T) {
	// The parser folds these literal combinations before the legacy visitor.
	// Use explicitly synthetic bound trees to isolate the cleanup responsibilities;
	// this does not establish parser reachability or native execution coverage.
	for _, tc := range []struct {
		name     string
		ids      []string
		value    bool
		literal  bool
		shadowed bool
	}{
		{"C14", []string{"C14"}, true, true, false},
		{"C16_shadowed_by_C17", []string{"C16"}, false, false, true},
		{"C16_C17_dependency_group", []string{"C16", "C17"}, false, false, false},
		{"C17", []string{"C17"}, true, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			configure := omissionConfig(t)
			configure(true, false)
			helper := omissionSchema(t)
			comparison, err := parser.ParseExpr(helper, "x > 5", nil)
			require.NoError(t, err)
			constant := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
			if tc.literal {
				constant = &planpb.Expr{Expr: &planpb.Expr_ValueExpr{ValueExpr: &planpb.ValueExpr{Value: &planpb.GenericValue{Val: &planpb.GenericValue_BoolVal{BoolVal: tc.value}}}}}
			} else if !tc.value {
				constant = &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: constant}}}
			}
			source := &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: planpb.BinaryExpr_LogicalAnd, Left: constant, Right: comparison}}}
			baseline := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
			counts := rewriter.OmitLegacyRulesForTest(t, tc.ids...)
			omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
			for _, id := range tc.ids {
				require.Positive(t, counts[id])
			}
			require.Equal(t, tc.shadowed, proto.Equal(baseline, omitted))
			observation := observeOmissionAttempt(t)
			served := builtin.Apply(omitted, helper, func(*planpb.Expr) error { return nil })
			require.NoError(t, observation.err)
			require.Equal(t, 1, observation.attempts)
			require.Equal(t, 1, observation.validations)
			require.Same(t, observation.candidate, served)
			require.True(t, proto.Equal(observation.snapshot, omitted))
			if !tc.shadowed {
				require.False(t, proto.Equal(omitted, served))
			}
			for x := int64(4); x <= 6; x++ {
				for _, expr := range []*planpb.Expr{baseline, omitted, served} {
					require.Equal(t, boolTri(tc.value && x > 5), evalOracle(t, expr, oracleRow{101: x}, nil))
				}
			}
			t.Logf("synthetic omitted=%v shadowed=%t accepted=true", tc.ids, tc.shadowed)
		})
	}
}

func TestLegacyOmissionDisabledSwitches(t *testing.T) {
	configure := omissionConfig(t)
	helper := omissionSchema(t)
	counts := rewriter.OmitLegacyRulesForTest(t, "C01")
	observation := observeOmissionAttempt(t)
	configure(false, false)
	source, err := parser.ParseExpr(helper, "x in [3,1,3]", nil)
	require.NoError(t, err)
	require.Zero(t, observation.attempts)
	require.Zero(t, counts["C01"])
	term := source.GetTermExpr()
	require.NotNil(t, term)
	require.Len(t, term.Values, 2)
	require.Equal(t, int64(1), term.Values[0].GetInt64Val())
	require.Equal(t, int64(3), term.Values[1].GetInt64Val())
	configure(false, true)
	served, err := parser.ParseExpr(helper, "x == 1 or x == 3", nil)
	require.NoError(t, err)
	require.Zero(t, counts["C01"], "disabled visitor must not invoke the selected rule")
	require.Equal(t, 1, observation.attempts)
	require.NoError(t, observation.err)
	require.Same(t, observation.candidate, served)
	require.False(t, proto.Equal(observation.snapshot, served))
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

func TestLegacyOmissionTailExistsCleanup(t *testing.T) {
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
					require.Nil(t, served.GetBinaryExpr(), "EXISTS may be omitted")
					require.Equal(t, tailTruth(t, baseline, 0), tailTruth(t, served, 0))
				} else {
					require.True(t, proto.Equal(opaque, served))
				}
			})
		}
	}
}

// Built-in cleanup exposes the factor hidden by a neutral constant when C16 is omitted.
func TestLegacyOmissionTailFactoringCutover(t *testing.T) {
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
	require.Equal(t, 2, count(baseline))
	require.Equal(t, 2, count(omitted))
	require.Equal(t, 1, count(served), "built-in cleanup and factoring restore the EXISTS witness")
}

// Cleanup must expose shared scalar factors while preserving nullable truth values.
func TestLegacyOmissionTailScalarFactoringCutover(t *testing.T) {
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
	require.Equal(t, 2, count(baseline))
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

func scalarOmissionCases() []struct {
	name, query string
	ids         []string
	shadowed    bool
	want        func(int64) bool
} {
	return []struct {
		name, query string
		ids         []string
		shadowed    bool
		want        func(int64) bool
	}{
		{"C01", "x == 1 or x == 3", []string{"C01"}, false, func(x int64) bool { return x == 1 || x == 3 }},
		{"C02", "x != 1 and x != 3", []string{"C02"}, false, func(x int64) bool { return x != 1 && x != 3 }},
		{"C03", "x in [1,3] or x in [3,5]", []string{"C03"}, false, func(x int64) bool { return x == 1 || x == 3 || x == 5 }},
		{"C04", "x in [1,3,5] and x in [3,5,7]", []string{"C04"}, false, func(x int64) bool { return x == 3 || x == 5 }},
		{"C05", "x in [1,3] and x == 3", []string{"C05"}, false, func(x int64) bool { return x == 3 }},
		{"C06", "x in [1,3] or x == 5", []string{"C06"}, false, func(x int64) bool { return x == 1 || x == 3 || x == 5 }},
		{"C07", "x in [1,3,5] and x != 3", []string{"C07"}, false, func(x int64) bool { return x == 1 || x == 5 }},
		{"C08", "x in [1,3] or x != 3", []string{"C08"}, false, func(int64) bool { return true }},
		{"C09", "x in [1,3,5] and x > 3", []string{"C09"}, false, func(x int64) bool { return x == 5 }},
		{"C10_shadowed_by_C12", "x > 10 and x > 20", []string{"C10"}, true, func(x int64) bool { return x > 20 }},
		{"C10_C12_dependency_group", "x > 10 and x > 20", []string{"C10", "C12"}, false, func(x int64) bool { return x > 20 }},
		{"C11", "x > 10 or x > 20", []string{"C11"}, false, func(x int64) bool { return x > 10 }},
		{"C12", "10 < x < 50 and 20 < x < 40", []string{"C12"}, false, func(x int64) bool { return x > 20 && x < 40 }},
		{"C13", "10 < x < 25 or 20 < x < 40", []string{"C13"}, false, func(x int64) bool { return x > 10 && x < 40 }},
	}
}

// Reuse legacy witnesses under family-wide omission, and separately start from
// the legacy-disabled source so surviving legacy families cannot get credit.
func TestLegacyOmissionDomainMergeJoint(t *testing.T) {
	type fixture struct {
		name, query, family string
		want                func(int64) bool
	}
	var cases []fixture
	for _, tc := range scalarOmissionCases() {
		if tc.shadowed {
			continue
		}
		family := "discrete"
		if tc.ids[0] >= "C09" {
			family = "range"
		}
		cases = append(cases, fixture{tc.name, tc.query, family, tc.want})
	}
	for _, tc := range inNotEqualSemanticCases() {
		cases = append(cases, fixture{tc.name, strings.ReplaceAll(tc.filter, "%s", "x"), "discrete", tc.matches})
	}
	// Range boundary and no-reduction controls supplement the legacy witnesses.
	cases = append(cases,
		fixture{"adjacent", "x <= 10 or x >= 11", "range", func(int64) bool { return true }},
		fixture{"open_gap", "x < 10 or x > 10", "range", func(x int64) bool { return x != 10 }},
		fixture{"inclusive_point", "x >= 10 and x <= 10", "range", func(x int64) bool { return x == 10 }},
		fixture{"empty", "x > 10 and x < 11", "range", func(int64) bool { return false }},
		fixture{"disjoint", "x < 10 or x > 20", "range", func(x int64) bool { return x < 10 || x > 20 }},
		fixture{"int8_limits", "x >= -128 and x <= 127", "range", func(x int64) bool { return x >= -128 && x <= 127 }},
	)
	for group, ids := range scalarOmissionGroups() {
		for _, kind := range []schemapb.DataType{schemapb.DataType_Int8, schemapb.DataType_Int64} {
			for _, nullable := range []bool{false, true} {
				for _, tc := range cases {
					if group != "all" && group != tc.family {
						continue
					}
					t.Run(fmt.Sprintf("%s/%s/nullable=%t/%s", group, kind, nullable, tc.name), func(t *testing.T) {
						configure := omissionConfig(t)
						helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
							{FieldID: 101, Name: "x", DataType: kind, Nullable: nullable},
						}})
						require.NoError(t, err)
						configure(false, false)
						raw, err := parser.ParseExpr(helper, tc.query, nil)
						require.NoError(t, err)
						standalone, reduced := omissionDomainMerge(t, raw, helper)
						// Required positive witnesses. Nullable universal/empty domains and
						// equally-sized interval reconstructions may intentionally stay intact.
						if !nullable && tc.name != "disjoint" && tc.name != "int8_limits" {
							require.True(t, reduced, "standalone replacement must do real work")
						}
						configure(true, false)
						baseline, err := parser.ParseExpr(helper, tc.query, nil)
						require.NoError(t, err)
						counts := rewriter.OmitLegacyRulesForTest(t, ids...)
						omitted, err := parser.ParseExpr(helper, tc.query, nil)
						require.NoError(t, err)
						reached := 0
						for _, count := range counts {
							reached += count
						}
						require.Positive(t, reached)
						omittedMerge, omittedReduced := omissionDomainMerge(t, omitted, helper)
						observation := observeOmissionAttempt(t)
						configure(true, true)
						served, err := parser.ParseExpr(helper, tc.query, nil)
						require.NoError(t, err)
						require.Equal(t, 1, observation.attempts)
						require.NoError(t, observation.err)
						require.Equal(t, 1, observation.validations)
						require.Same(t, observation.candidate, served)
						require.True(t, proto.Equal(omitted, observation.snapshot))
						require.True(t, proto.Equal(observation.snapshot, observation.source))
						// Also send NOT through the real schedule; wrapping only the
						// exported result would miss optimizer-specific NOT handling.
						servedNot, err := parser.ParseExpr(helper, "not ("+tc.query+")", nil)
						require.NoError(t, err)
						require.NoError(t, observation.err)
						require.Equal(t, 2, observation.validations)
						require.Same(t, observation.candidate, servedNot)
						for x := int64(-128); x <= 127; x++ {
							require.Equal(t, triNot(boolTri(tc.want(x))), evalOracle(t, servedNot, oracleRow{101: x}, nil), "optimized NOT, x=%d", x)
							for _, expr := range []*planpb.Expr{raw, baseline, standalone, omitted, omittedMerge, served} {
								want := boolTri(tc.want(x))
								require.Equal(t, want, evalOracle(t, expr, oracleRow{101: x}, nil), "x=%d", x)
								require.Equal(t, triNot(want), evalOracle(t, notExpr(expr), oracleRow{101: x}, nil), "NOT, x=%d", x)
								if nullable {
									require.Equal(t, triUnknown, evalOracle(t, expr, oracleRow{}, nil))
									require.Equal(t, triUnknown, evalOracle(t, notExpr(expr), oracleRow{}, nil))
								}
							}
						}
						if nullable {
							require.Equal(t, triUnknown, evalOracle(t, servedNot, oracleRow{}, nil))
						}
						t.Logf("standalone_reduced=%t omitted_reduced=%t legacy_changed=%t calls=%v", reduced, omittedReduced, !proto.Equal(raw, baseline), counts)
					})
				}
			}
		}
	}
}

func TestLegacyOmissionDomainMergeDomains(t *testing.T) {
	for group, ids := range scalarOmissionGroups() {
		t.Run(group, func(t *testing.T) {
			configure := omissionConfig(t)
			helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
				{FieldID: 101, Name: "s", DataType: schemapb.DataType_String, Nullable: true},
				{FieldID: 102, Name: "v", DataType: schemapb.DataType_VarChar, Nullable: true, TypeParams: []*commonpb.KeyValuePair{{Key: "max_length", Value: "2"}}},
				{FieldID: 103, Name: "b", DataType: schemapb.DataType_Bool, Nullable: true},
				{FieldID: 104, Name: "f", DataType: schemapb.DataType_Float, Nullable: true},
				{FieldID: 105, Name: "tiny", DataType: schemapb.DataType_Int8, Nullable: true},
				{FieldID: 106, Name: "j", DataType: schemapb.DataType_JSON},
				{FieldID: 107, Name: "a", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Float},
				{FieldID: 108, Name: "wide", DataType: schemapb.DataType_Int64, Nullable: true},
			}})
			require.NoError(t, err)
			for _, tc := range []struct {
				name, query string
				refused     bool
				id          int64
				rows        []any
			}{
				// Protect integer lookup precision above 2^53, as in the legacy
				// scalar-key tests, and exercise inclusive int64 domain endpoints.
				{"wide_integer", "wide in [9007199254740992,9007199254740993] and wide != 9007199254740992", false, 108, []any{nil, int64(1 << 53), int64(1<<53 + 1), int64(1<<53 + 2)}},
				{"int64_endpoints", "wide >= -9223372036854775808 and wide <= 9223372036854775807", false, 108, []any{nil, int64(math.MinInt64), int64(math.MaxInt64), int64(0)}},
				{"string_union", `s == "a" or s == "b"`, false, 101, []any{nil, "", "a", "b", "c"}},
				{"varchar_exclusion", `v in ["a","b"] and v != "b"`, false, 102, []any{nil, "", "a", "b", "c"}},
				{"bool_intersection", "b == true and b != false", false, 103, []any{nil, false, true}},
				// Exact finite rows only. This does NOT certify native IN on NaN rows.
				{"float32_exact", "f in [1.5,2.5] and f != 2.5", false, 104, []any{nil, float64(0), float64(1.5), float64(2.5)}},
				{"float32_narrowing", "f == 0.1 or f == 0.2", true, 0, nil},
				{"integer_width", "tiny == 200 or tiny == 201", true, 0, nil},
				{"varchar_bound", `v == "long" or v == "longer"`, true, 0, nil},
				{"json_path", `j["k"] == 1 or j["k"] == 3`, true, 0, nil},
				// Same indexed Float32 queries as term_in_array_float_test.go.
				{"array_index", "a[0] == 1.5 or a[0] == 2.5", true, 0, nil},
			} {
				t.Run(tc.name, func(t *testing.T) {
					configure(false, false)
					raw, err := parser.ParseExpr(helper, tc.query, nil)
					require.NoError(t, err)
					snapshot := proto.Clone(raw)
					if tc.refused {
						validations := 0
						candidate, err := builtin.Optimize(raw, helper, func(*planpb.Expr) error { validations++; return nil })
						require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
						require.Nil(t, candidate)
						require.Zero(t, validations)
						require.Same(t, raw, builtin.Apply(raw, helper, func(*planpb.Expr) error { t.Fatal("refusal reached validation"); return nil }))
					} else {
						merged, changed := omissionDomainMerge(t, raw, helper)
						require.Equal(t, tc.name != "int64_endpoints", changed, "nullable universal range must stay intact")
						rows := make([]oracleRow, 0, len(tc.rows))
						for _, value := range tc.rows {
							rows = append(rows, oracleRow{tc.id: value})
						}
						requireSameThreeValued(t, raw, merged, rows, "standalone")
						requireSameThreeValued(t, notExpr(raw), notExpr(merged), rows, "standalone NOT")
					}
					configure(true, false)
					rewriter.OmitLegacyRulesForTest(t, ids...)
					omitted, err := parser.ParseExpr(helper, tc.query, nil)
					require.NoError(t, err)
					observation := observeOmissionAttempt(t)
					configure(true, true)
					served, err := parser.ParseExpr(helper, tc.query, nil)
					require.NoError(t, err)
					require.Equal(t, 1, observation.attempts)
					require.True(t, proto.Equal(observation.snapshot, observation.source))
					if tc.refused && tc.name != "integer_width" {
						require.ErrorIs(t, observation.err, merr.ErrServiceUnimplemented)
					}
					if observation.err != nil {
						require.ErrorIs(t, observation.err, merr.ErrServiceUnimplemented)
						require.Zero(t, observation.validations)
						require.Same(t, observation.source, served)
					} else {
						require.Equal(t, 1, observation.validations)
						require.Same(t, observation.candidate, served)
					}
					// Refusal at the raw boundary can disappear after a retained legacy
					// simplification. Record that distinction instead of claiming coverage.
					if !tc.refused {
						rows := make([]oracleRow, 0, len(tc.rows))
						for _, value := range tc.rows {
							rows = append(rows, oracleRow{tc.id: value})
						}
						requireSameThreeValued(t, raw, omitted, rows, "omitted")
						requireSameThreeValued(t, raw, served, rows, "served")
						requireSameThreeValued(t, notExpr(raw), notExpr(served), rows, "served NOT")
					}
					require.True(t, proto.Equal(snapshot, raw))
					t.Logf("raw_refused=%t omitted_refused=%t", tc.refused, observation.err != nil)
				})
			}
		})
	}
}

func TestLegacyOmissionDomainMergeOpaqueAndTemplates(t *testing.T) {
	configure := omissionConfig(t)
	configure(false, false)
	helper := omissionSchema(t)
	body, err := parser.ParseExpr(helper, "x == 1 or x == 3", nil)
	require.NoError(t, err)
	_, changed := omissionDomainMerge(t, body, helper)
	require.True(t, changed, "unwrapped positive control")
	for _, source := range []*planpb.Expr{
		{Expr: &planpb.Expr_RandomSampleExpr{RandomSampleExpr: &planpb.RandomSampleExpr{SampleFactor: 0.5, Predicate: body}}},
		{Expr: &planpb.Expr_MatchExpr{MatchExpr: &planpb.MatchExpr{Predicate: body}}},
	} {
		t.Run(fmt.Sprintf("%T", source.Expr), func(t *testing.T) {
			// Synthetic wrapper boundary: preservation is asserted, not random-draw
			// equivalence or native MATCH validity.
			snapshot := proto.Clone(source)
			merged, changed := omissionDomainMerge(t, source, helper)
			require.False(t, changed)
			require.True(t, proto.Equal(source, merged))
			validations := 0
			candidate, err := builtin.Optimize(source, helper, func(*planpb.Expr) error { validations++; return nil })
			require.NoError(t, err)
			require.Equal(t, 1, validations)
			require.True(t, proto.Equal(source, candidate))
			require.True(t, proto.Equal(snapshot, source))
		})
	}
	t.Run("templates", func(t *testing.T) {
		rewriter.OmitLegacyRulesForTest(t, scalarOmissionGroups()["all"]...)
		values := map[string]*schemapb.TemplateValue{
			"a": {Val: &schemapb.TemplateValue_Int64Val{Int64Val: 1}},
			"b": {Val: &schemapb.TemplateValue_Int64Val{Int64Val: 3}},
		}
		configure(true, false)
		source, err := parser.ParseExpr(helper, "x == {a} or x == {b}", values)
		require.NoError(t, err)
		merged, changed := omissionDomainMerge(t, source, helper)
		require.False(t, changed)
		// IsTemplate is a binding-time flag, intentionally cleared on export.
		// Literal template names and values must still survive.
		expected := proto.Clone(source).(*planpb.Expr)
		expected.IsTemplate = false
		expected.GetBinaryExpr().Left.IsTemplate = false
		expected.GetBinaryExpr().Right.IsTemplate = false
		require.True(t, proto.Equal(expected, merged), "template names must survive standalone export")
		configure(true, true)
		served, err := parser.ParseExpr(helper, "x == {a} or x == {b}", values)
		require.NoError(t, err)
		require.True(t, proto.Equal(expected, served), "template names must survive production schedule")
	})
	t.Run("native_range", func(t *testing.T) {
		schema, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{{FieldID: 101, Name: "tiny", DataType: schemapb.DataType_Int8}}})
		require.NoError(t, err)
		source, err := parser.ParseExpr(schema, "-200 <= tiny <= 100", nil)
		require.NoError(t, err)
		merged, changed := omissionDomainMerge(t, source, schema)
		require.False(t, changed)
		require.True(t, proto.Equal(source, merged))
		candidate, err := builtin.Optimize(source, schema, func(*planpb.Expr) error { return nil })
		require.NoError(t, err)
		require.True(t, proto.Equal(source, candidate))
	})
}
