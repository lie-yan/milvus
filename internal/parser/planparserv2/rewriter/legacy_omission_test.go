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
			require.True(t, proto.Equal(parseRaw(t, helper, tc.query), baseline), "normalization must not merge scalar predicates")
			observation := observeOmissionAttempt(t)
			configure(true, true)
			served, err := parser.ParseExpr(helper, tc.query, nil)
			require.NoError(t, err)
			require.Equal(t, 1, observation.attempts)
			require.NoError(t, observation.err)
			require.Equal(t, 1, observation.validations)
			require.Same(t, observation.candidate, served)
			require.True(t, proto.Equal(baseline, observation.snapshot))
			require.True(t, proto.Equal(observation.snapshot, observation.source), "built-in must not mutate its source")
			if tc.name == "C02" {
				require.True(t, proto.Equal(baseline, served), "two sparse inequalities already cost fewer operations")
			} else {
				require.False(t, proto.Equal(baseline, served), "acceptance alone is not rewrite evidence")
				require.Less(t, omissionAtomCount(served), omissionAtomCount(baseline), "export shape changes alone are not simplification evidence")
			}
			for x := int64(-2); x <= 52; x++ {
				for _, expr := range []*planpb.Expr{baseline, served} {
					require.Equal(t, boolTri(tc.want(x)), evalOracle(t, expr, oracleRow{101: x}, nil), "x=%d", x)
				}
			}
		})
	}
}

func TestLegacyOmissionJSONNormalization(t *testing.T) {
	configure := omissionConfig(t)
	helper := omissionSchema(t)
	configure(true, false)
	// Mixed JSON membership and empty ARRAY equality must still be lowered by
	// normalization before the built-in attempt admits JSON comparisons.
	query := `(x == 1 or x == 3) and j["k"] in [1, "v"] and a == []`
	normalized, err := parser.ParseExpr(helper, query, nil)
	require.NoError(t, err)
	observation := observeOmissionAttempt(t)
	configure(true, true)
	served, err := parser.ParseExpr(helper, query, nil)
	require.NoError(t, err)
	require.Equal(t, 1, observation.attempts)
	require.NoError(t, observation.err)
	require.NotNil(t, observation.candidate)
	require.Equal(t, 1, observation.validations)
	require.Same(t, observation.candidate, served)
	require.True(t, proto.Equal(observation.snapshot, observation.source))
	// Inspect the actual input as well as the disabled parse, independent of JSON leaf order.
	scalar := parseRaw(t, helper, "x == 1 or x == 3")
	require.Equal(t, 1, countEqual(normalized, scalar))
	require.Equal(t, 1, countEqual(observation.snapshot, scalar))
	require.Equal(t, 1, countEqual(served, parseRaw(t, helper, "x in [1,3]")))
	for _, source := range []*planpb.Expr{normalized, observation.snapshot, served} {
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

func TestLegacyOmissionTailConstantChildCutover(t *testing.T) {
	// The parser folds literal combinations before the legacy visitor. Use
	// synthetic bound trees to isolate the built-in constant cleanup for every
	// constant shape the parser can emit; this does not establish parser
	// reachability or native execution coverage.
	for _, tc := range []struct {
		name    string
		value   bool
		literal bool
	}{
		{"value_expr_true", true, true},
		{"value_expr_false", false, true},
		{"always_true", true, false},
		{"always_false", false, false},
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
			omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
			// Only literal constants change representation. The AND and its metadata must survive.
			want := andExpr(tailConstant(tc.value), comparison)
			require.True(t, proto.Equal(want, omitted), "want normalized tree %v, got %v", want, omitted)
			observation := observeOmissionAttempt(t)
			served := builtin.Apply(omitted, helper, func(*planpb.Expr) error { return nil })
			require.NoError(t, observation.err)
			require.Equal(t, 1, observation.attempts)
			require.Equal(t, 1, observation.validations)
			require.Same(t, observation.candidate, served)
			require.True(t, proto.Equal(observation.snapshot, omitted))
			wantServed := comparison
			if !tc.value {
				wantServed = tailConstant(false)
			}
			require.True(t, proto.Equal(wantServed, served), "want folded tree %v, got %v", wantServed, served)
			for x := int64(4); x <= 6; x++ {
				for _, expr := range []*planpb.Expr{omitted, served} {
					require.Equal(t, boolTri(tc.value && x > 5), evalOracle(t, expr, oracleRow{101: x}, nil))
				}
			}
		})
	}
}

func TestLegacyOmissionDisabledSwitches(t *testing.T) {
	configure := omissionConfig(t)
	helper := omissionSchema(t)
	observation := observeOmissionAttempt(t)
	configure(false, false)
	source, err := parser.ParseExpr(helper, "x in [3,1,3]", nil)
	require.NoError(t, err)
	require.Zero(t, observation.attempts)
	term := source.GetTermExpr()
	require.NotNil(t, term)
	require.Len(t, term.Values, 2)
	require.Equal(t, int64(1), term.Values[0].GetInt64Val())
	require.Equal(t, int64(3), term.Values[1].GetInt64Val())
	configure(false, true)
	served, err := parser.ParseExpr(helper, "x == 1 or x == 3", nil)
	require.NoError(t, err)
	require.Equal(t, 1, observation.attempts)
	require.NoError(t, observation.err)
	require.Same(t, observation.candidate, served)
	require.Equal(t, 1, observation.validations)
	require.True(t, proto.Equal(parseRaw(t, helper, "x == 1 or x == 3"), observation.snapshot))
	require.True(t, proto.Equal(observation.snapshot, observation.source))
	require.True(t, proto.Equal(parseRaw(t, helper, "x in [1,3]"), served))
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

					normalized := rewriter.RewriteExpr(proto.CloneOf(source))
					require.True(t, proto.Equal(source, normalized), "normalization must retain the nullable expression and constant")
					observation := observeOmissionAttempt(t)
					served := builtin.Apply(normalized, schema, func(*planpb.Expr) error { return nil })
					require.NoError(t, observation.err)
					require.Equal(t, 1, observation.attempts)
					require.Equal(t, 1, observation.validations)
					require.Same(t, observation.candidate, served)
					require.True(t, proto.Equal(observation.snapshot, normalized))
					require.False(t, proto.Equal(normalized, served))
					for _, state := range []int{-1, 0, 1} { // UNKNOWN, FALSE, TRUE for n > 5
						want := state
						if op == planpb.BinaryExpr_LogicalAnd && !value {
							want = 0
						}
						if op == planpb.BinaryExpr_LogicalOr && value {
							want = 1
						}
						for _, candidate := range []*planpb.Expr{source, normalized, served} {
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
				omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
				observation := observeOmissionAttempt(t)
				served := builtin.Apply(omitted, schema, func(*planpb.Expr) error { return nil })
				require.NoError(t, observation.err)
				require.Equal(t, 1, observation.validations)
				require.Same(t, observation.candidate, served)
				require.True(t, proto.Equal(observation.snapshot, omitted))
				if decisive {
					require.Nil(t, served.GetBinaryExpr(), "EXISTS may be omitted")
					expected := 0
					if op == planpb.BinaryExpr_LogicalOr {
						expected = 1
					}
					require.Equal(t, expected, tailTruth(t, served, 0))
				} else {
					require.True(t, proto.Equal(opaque, served))
				}
			})
		}
	}
}

// Built-in cleanup exposes the factor hidden by a neutral constant that the
// legacy visitor no longer removes.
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

	normalized := rewriter.RewriteExpr(proto.CloneOf(source))
	observation := observeOmissionAttempt(t)
	served := builtin.Apply(normalized, schema, func(*planpb.Expr) error { return nil })
	require.NoError(t, observation.err)
	require.Equal(t, 1, observation.attempts)
	require.Equal(t, 1, observation.validations)
	require.Same(t, observation.candidate, served)
	require.True(t, proto.Equal(observation.snapshot, normalized))
	require.Equal(t, 2, countEqual(normalized, factor))
	require.Equal(t, 1, countEqual(served, factor))
	require.Equal(t, 1, countEqual(served, a))
	require.Equal(t, 1, countEqual(served, b))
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

	normalized := rewriter.RewriteExpr(proto.CloneOf(source))
	observation := observeOmissionAttempt(t)
	served := builtin.Apply(normalized, schema, func(*planpb.Expr) error { return nil })
	require.NoError(t, observation.err)
	require.Equal(t, 1, observation.attempts)
	require.Equal(t, 1, observation.validations)
	require.Same(t, observation.candidate, served)
	require.True(t, proto.Equal(observation.snapshot, normalized))
	require.Equal(t, 2, countEqual(normalized, factor))
	require.Equal(t, 1, countEqual(served, factor))
	require.Equal(t, 1, countEqual(served, a))
	require.Equal(t, 1, countEqual(served, b))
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
				for _, e := range []*planpb.Expr{source, normalized, served} {
					require.Equal(t, want, truth(e, values))
				}
			}
		}
	}
}

type scalarOmissionCase struct {
	name, query string
	want        func(int64) bool
}

func scalarOmissionCases() []scalarOmissionCase {
	return []scalarOmissionCase{
		{"C01", "x == 1 or x == 3", func(x int64) bool { return x == 1 || x == 3 }},
		{"C02", "x != 1 and x != 3", func(x int64) bool { return x != 1 && x != 3 }},
		{"C03", "x in [1,3] or x in [3,5]", func(x int64) bool { return x == 1 || x == 3 || x == 5 }},
		{"C04", "x in [1,3,5] and x in [3,5,7]", func(x int64) bool { return x == 3 || x == 5 }},
		{"C05", "x in [1,3] and x == 3", func(x int64) bool { return x == 3 }},
		{"C06", "x in [1,3] or x == 5", func(x int64) bool { return x == 1 || x == 3 || x == 5 }},
		{"C07", "x in [1,3,5] and x != 3", func(x int64) bool { return x == 1 || x == 5 }},
		{"C08", "x in [1,3] or x != 3", func(int64) bool { return true }},
		{"C09", "x in [1,3,5] and x > 3", func(x int64) bool { return x == 5 }},
		{"C10_C12_dependency_group", "x > 10 and x > 20", func(x int64) bool { return x > 20 }},
		{"C11", "x > 10 or x > 20", func(x int64) bool { return x > 10 }},
		{"C12", "10 < x < 50 and 20 < x < 40", func(x int64) bool { return x > 20 && x < 40 }},
		{"C13", "10 < x < 25 or 20 < x < 40", func(x int64) bool { return x > 10 && x < 40 }},
	}
}

// Compare standalone domain merging before and after normalization with the production pipeline.
func TestLegacyOmissionDomainMergeJoint(t *testing.T) {
	cases := scalarOmissionCases()
	for _, tc := range inNotEqualSemanticCases() {
		cases = append(cases, scalarOmissionCase{tc.name, strings.ReplaceAll(tc.filter, "%s", "x"), tc.matches})
	}
	// Range boundary and no-reduction controls supplement the legacy witnesses.
	cases = append(cases,
		scalarOmissionCase{"consecutive_exclusions", "x != 1 and x != 2 and x != 3", func(x int64) bool { return x < 1 || x > 3 }},
		scalarOmissionCase{"adjacent", "x <= 10 or x >= 11", func(int64) bool { return true }},
		scalarOmissionCase{"open_gap", "x < 10 or x > 10", func(x int64) bool { return x != 10 }},
		scalarOmissionCase{"inclusive_point", "x >= 10 and x <= 10", func(x int64) bool { return x == 10 }},
		scalarOmissionCase{"empty", "x > 10 and x < 11", func(int64) bool { return false }},
		scalarOmissionCase{"disjoint", "x < 10 or x > 20", func(x int64) bool { return x < 10 || x > 20 }},
		scalarOmissionCase{"int8_limits", "x >= -128 and x <= 127", func(x int64) bool { return x >= -128 && x <= 127 }},
	)
	for _, kind := range []schemapb.DataType{schemapb.DataType_Int8, schemapb.DataType_Int64} {
		for _, nullable := range []bool{false, true} {
			for _, tc := range cases {
				t.Run(fmt.Sprintf("%s/nullable=%t/%s", kind, nullable, tc.name), func(t *testing.T) {
					configure := omissionConfig(t)
					helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
						{FieldID: 101, Name: "x", DataType: kind, Nullable: nullable},
					}})
					require.NoError(t, err)
					configure(false, false)
					raw := parseRaw(t, helper, tc.query)
					disabled, err := parser.ParseExpr(helper, tc.query, nil)
					require.NoError(t, err)
					standalone, reduced := omissionDomainMerge(t, raw, helper)
					// Required positive witnesses. Nullable universal/empty domains and
					// equally-sized interval reconstructions may intentionally stay intact.
					if tc.name == "C02" {
						// Two sparse inequalities cost less than NOT IN under the operation estimate.
						require.False(t, reduced)
						require.True(t, proto.Equal(raw, standalone))
					} else if !nullable && tc.name != "disjoint" && tc.name != "int8_limits" {
						require.True(t, reduced, "standalone replacement must do real work")
					}
					configure(true, false)
					normalized, err := parser.ParseExpr(helper, tc.query, nil)
					require.NoError(t, err)
					require.True(t, proto.Equal(disabled, normalized), "legacy switch must not change the optimizer input")
					normalizedMerge, normalizedReduced := omissionDomainMerge(t, normalized, helper)
					observation := observeOmissionAttempt(t)
					configure(true, true)
					served, err := parser.ParseExpr(helper, tc.query, nil)
					require.NoError(t, err)
					require.Equal(t, 1, observation.attempts)
					require.NoError(t, observation.err)
					require.Equal(t, 1, observation.validations)
					require.Same(t, observation.candidate, served)
					require.True(t, proto.Equal(normalized, observation.snapshot))
					require.True(t, proto.Equal(observation.snapshot, observation.source))
					// Also send NOT through the real schedule; wrapping only the
					// exported result would miss optimizer-specific NOT handling.
					servedNot, err := parser.ParseExpr(helper, "not ("+tc.query+")", nil)
					require.NoError(t, err)
					require.NoError(t, observation.err)
					require.Equal(t, 2, observation.attempts)
					require.Equal(t, 2, observation.validations)
					require.True(t, proto.Equal(observation.snapshot, observation.source))
					require.Same(t, observation.candidate, servedNot)
					for x := int64(-128); x <= 127; x++ {
						require.Equal(t, triNot(boolTri(tc.want(x))), evalOracle(t, servedNot, oracleRow{101: x}, nil), "optimized NOT, x=%d", x)
						for _, expr := range []*planpb.Expr{raw, disabled, standalone, normalized, normalizedMerge, served} {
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
					t.Logf("raw_reduced=%t normalized_reduced=%t", reduced, normalizedReduced)
				})
			}
		}
	}
}

func TestLegacyOmissionDomainMergeDomains(t *testing.T) {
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
		{FieldID: 109, Name: "d", DataType: schemapb.DataType_Double, Nullable: true},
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
		{"float64_exact", "d in [1.5,2.5] and d != 2.5", false, 109, []any{nil, float64(0), float64(1.5), float64(2.5), math.NaN()}},
		{"float32_narrowing", "f == 0.1 or f == 0.2", false, 104, []any{nil, float32(0), float32(0.1), float32(0.2), math.Nextafter32(0.1, 1)}},
		{"integer_width", "tiny == 200 or tiny == 201", true, 0, nil},
		{"varchar_bound", `v == "long" or v == "longer"`, true, 0, nil},
		{"json_path", `j["k"] == 1 or j["k"] == 3`, false, 0, nil},
		// Same indexed Float32 queries as term_in_array_float_test.go.
		{"array_index", "a[0] == 1.5 or a[0] == 2.5", false, 0, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			configure(false, false)
			raw := parseRaw(t, helper, tc.query)
			disabled, err := parser.ParseExpr(helper, tc.query, nil)
			require.NoError(t, err)
			require.True(t, proto.Equal(raw, disabled), "these fixtures must reach optimization unmerged")
			snapshot := proto.Clone(raw)
			var merged *planpb.Expr
			if tc.refused {
				validations := 0
				candidate, err := builtin.Optimize(raw, helper, func(*planpb.Expr) error { validations++; return nil })
				require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
				require.Nil(t, candidate)
				require.Zero(t, validations)
				require.Same(t, raw, builtin.Apply(raw, helper, func(*planpb.Expr) error { t.Fatal("refusal reached validation"); return nil }))
			} else {
				var changed bool
				merged, changed = omissionDomainMerge(t, raw, helper)
				require.Equal(t, tc.name != "int64_endpoints", changed, "nullable universal range must stay intact")
				switch tc.name {
				case "json_path":
					require.True(t, proto.Equal(parseRaw(t, helper, `j["k"] in [1,3]`), merged))
				case "array_index":
					require.True(t, proto.Equal(parseRaw(t, helper, `a[0] in [1.5,2.5]`), merged))
				}
				rows := make([]oracleRow, 0, len(tc.rows))
				for _, value := range tc.rows {
					rows = append(rows, oracleRow{tc.id: value})
				}
				requireSameThreeValued(t, raw, merged, rows, "standalone")
				requireSameThreeValued(t, notExpr(raw), notExpr(merged), rows, "standalone NOT")
			}
			configure(true, false)
			normalized, err := parser.ParseExpr(helper, tc.query, nil)
			require.NoError(t, err)
			observation := observeOmissionAttempt(t)
			configure(true, true)
			served, err := parser.ParseExpr(helper, tc.query, nil)
			require.NoError(t, err)
			require.Equal(t, 1, observation.attempts)
			require.True(t, proto.Equal(disabled, normalized))
			require.True(t, proto.Equal(normalized, observation.snapshot))
			require.True(t, proto.Equal(observation.snapshot, observation.source))
			if tc.refused {
				require.ErrorIs(t, observation.err, merr.ErrServiceUnimplemented)
				require.Nil(t, observation.candidate)
				require.Zero(t, observation.validations)
				require.Same(t, observation.source, served)
			} else {
				require.NoError(t, observation.err)
				require.Equal(t, 1, observation.validations)
				require.Same(t, observation.candidate, served)
				if tc.name == "int64_endpoints" {
					// Either inclusive endpoint covers all Int64 values but still yields UNKNOWN on NULL.
					bounds := raw.GetBinaryExpr()
					require.True(t, proto.Equal(served, bounds.GetLeft()) || proto.Equal(served, bounds.GetRight()), "expected one inclusive bound, got %v", served)
				} else {
					require.True(t, proto.Equal(merged, served), "standalone %v, served %v", merged, served)
				}
				rows := make([]oracleRow, 0, len(tc.rows))
				for _, value := range tc.rows {
					rows = append(rows, oracleRow{tc.id: value})
				}
				requireSameThreeValued(t, raw, normalized, rows, "normalized")
				requireSameThreeValued(t, raw, served, rows, "served")
				requireSameThreeValued(t, notExpr(raw), notExpr(served), rows, "served NOT")
			}
			require.True(t, proto.Equal(snapshot, raw))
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
	} {
		t.Run(fmt.Sprintf("%T", source.Expr), func(t *testing.T) {
			// Preservation does not establish native random-draw equivalence.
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
		values := map[string]*schemapb.TemplateValue{
			"a": {Val: &schemapb.TemplateValue_Int64Val{Int64Val: 1}},
			"b": {Val: &schemapb.TemplateValue_Int64Val{Int64Val: 3}},
		}
		configure(true, false)
		source, err := parser.ParseExpr(helper, "x == {a} or x == {b}", values)
		require.NoError(t, err)
		or := source.GetBinaryExpr()
		require.Equal(t, planpb.BinaryExpr_LogicalOr, or.GetOp())
		for i, child := range []*planpb.Expr{or.GetLeft(), or.GetRight()} {
			eq := child.GetUnaryRangeExpr()
			require.Equal(t, planpb.OpType_Equal, eq.GetOp())
			require.Equal(t, []int64{1, 3}[i], eq.GetValue().GetInt64Val())
		}
		merged, changed := omissionDomainMerge(t, source, helper)
		require.True(t, changed)
		expected, err := parser.ParseExpr(helper, "x in [1,3]", nil)
		require.NoError(t, err)
		require.True(t, proto.Equal(expected, merged), "bound values must merge")
		observation := observeOmissionAttempt(t)
		configure(true, true)
		served, err := parser.ParseExpr(helper, "x == {a} or x == {b}", values)
		require.NoError(t, err)
		require.Equal(t, 1, observation.attempts)
		require.NoError(t, observation.err)
		require.Equal(t, 1, observation.validations)
		require.Same(t, observation.candidate, served)
		require.True(t, proto.Equal(source, observation.snapshot))
		require.True(t, proto.Equal(observation.snapshot, observation.source))
		require.True(t, proto.Equal(expected, served), "bound values must merge in the production schedule")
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

// Floating IN means disjunction of IEEE equalities. This corpus deliberately
// does not reproduce the downstream binary-search bug that can match NaN rows.
func TestLegacyOmissionFloatingLogicalSemantics(t *testing.T) {
	for _, kind := range []schemapb.DataType{schemapb.DataType_Float, schemapb.DataType_Double} {
		for _, nullable := range []bool{false, true} {
			helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
				{FieldID: 101, Name: "f", DataType: kind, Nullable: nullable},
				{FieldID: 102, Name: "x", DataType: schemapb.DataType_Int64},
			}})
			require.NoError(t, err)
			col := &planpb.ColumnInfo{FieldId: 101, DataType: kind, Nullable: nullable}
			cmp := func(op planpb.OpType, v float64) *planpb.Expr { return unaryRange(col, op, f64Val(v)) }
			eq := func(v float64) *planpb.Expr { return cmp(planpb.OpType_Equal, v) }
			ne := func(v float64) *planpb.Expr { return cmp(planpb.OpType_NotEqual, v) }
			in := func(vs ...float64) *planpb.Expr {
				values := make([]*planpb.GenericValue, 0, len(vs))
				for _, v := range vs {
					values = append(values, f64Val(v))
				}
				return &planpb.Expr{Expr: &planpb.Expr_TermExpr{TermExpr: &planpb.TermExpr{ColumnInfo: col, Values: values}}}
			}
			// Synthetic plans bypass parser rejection. IEEE equality never matches
			// NaN, so the typed result needs no separate NaN comparison.
			nan := math.Float64frombits(0x7ff8000000000042)
			wantFinite := map[string]*planpb.Expr{
				"nan_eq_union":        eq(1),
				"nan_mixed_union":     in(1, 2),
				"nan_ne_intersection": ne(1),
			}
			for _, tc := range []struct {
				name   string
				source *planpb.Expr
				want   func(float64) bool
			}{
				{"in_and_ne", andExpr(in(1, 2), ne(2)), func(f float64) bool { return f == 1 }},
				{"in_or_ne", orExpr(in(1, 2), ne(1)), func(float64) bool { return true }},
				{"generated_in", orExpr(eq(1), eq(2)), func(f float64) bool { return f == 1 || f == 2 }},
				{"generated_not_in", andExpr(ne(1), ne(2)), func(f float64) bool { return f != 1 && f != 2 }},
				{"in_intersection", andExpr(in(1, 2), in(2, 3)), func(f float64) bool { return f == 2 }},
				{"in_union", orExpr(in(1, 2), in(2, 3)), func(f float64) bool { return f == 1 || f == 2 || f == 3 }},
				{"in_and_not_in", andExpr(in(1, 2, 3), notExpr(in(2, 4))), func(f float64) bool { return f == 1 || f == 3 }},
				{"in_or_not_in", orExpr(in(1, 2), notExpr(in(2, 3))), func(f float64) bool { return f != 3 }},
				{"not_in_and_not_in", andExpr(notExpr(in(1, 2)), notExpr(in(2, 3))), func(f float64) bool { return f != 1 && f != 2 && f != 3 }},
				{"not_in_or_not_in", orExpr(notExpr(in(1, 2)), notExpr(in(2, 3))), func(f float64) bool { return f != 2 }},
				{"range_guard", andExpr(cmp(planpb.OpType_GreaterThan, 1), in(1, 2)), func(f float64) bool { return f == 2 }},
				{"range_points", orExpr(andExpr(cmp(planpb.OpType_GreaterEqual, 1), cmp(planpb.OpType_LessEqual, 1)), andExpr(cmp(planpb.OpType_GreaterEqual, 2), cmp(planpb.OpType_LessEqual, 2))), func(f float64) bool { return f == 1 || f == 2 }},
				{"ordered_universe_excludes_nan", orExpr(cmp(planpb.OpType_LessThan, 0), cmp(planpb.OpType_GreaterEqual, 0)), func(f float64) bool { return !math.IsNaN(f) }},
				{"nan_member", in(1, nan), func(f float64) bool { return f == 1 }},
				{"only_nan_member", in(nan), func(float64) bool { return false }},
				{"only_nan_exclusion", notExpr(in(nan)), func(float64) bool { return true }},
				{"nan_in_merge", andExpr(in(1, 2, nan), ne(2)), func(f float64) bool { return f == 1 }},
				{"nan_eq", eq(nan), func(float64) bool { return false }},
				{"nan_ne", ne(nan), func(float64) bool { return true }},
				{"nan_eq_union", orExpr(eq(nan), eq(1)), func(f float64) bool { return f == 1 }},
				{"nan_mixed_union", orExpr(eq(1), eq(2), eq(nan)), func(f float64) bool { return f == 1 || f == 2 }},
				{"nan_ne_intersection", andExpr(ne(nan), ne(1)), func(f float64) bool { return f != 1 }},
				{"nan_ordered", cmp(planpb.OpType_GreaterEqual, nan), func(float64) bool { return false }},
				{"zero_duplicates", andExpr(in(math.Copysign(0, -1), 0, 1), ne(1)), func(f float64) bool { return f == 0 }},
				{"infinities", orExpr(eq(math.Inf(-1)), eq(math.Inf(1))), func(f float64) bool { return math.IsInf(f, 0) }},
			} {
				for _, variant := range []string{"plain", "reversed", "not", "mixed"} {
					if variant == "reversed" && tc.source.GetBinaryExpr() == nil {
						continue
					}
					t.Run(fmt.Sprintf("%s/nullable=%t/%s/%s", kind, nullable, tc.name, variant), func(t *testing.T) {
						source := proto.Clone(tc.source).(*planpb.Expr)
						switch variant {
						case "reversed":
							b := source.GetBinaryExpr()
							b.Left, b.Right = b.Right, b.Left
						case "not":
							source = notExpr(source)
						case "mixed":
							source = andExpr(source, eqI64(&planpb.ColumnInfo{FieldId: 102, DataType: schemapb.DataType_Int64}, 7))
						}
						samples := []any{math.Inf(-1), float64(-1), math.Copysign(0, -1), float64(0), float64(1), float64(1.5), float64(2), float64(3), float64(4), math.Inf(1), nan}
						if kind == schemapb.DataType_Float {
							samples = append(samples, float64(math.SmallestNonzeroFloat32), float64(math.MaxFloat32), float64(math.Nextafter32(1, 2)))
						} else {
							samples = append(samples, math.SmallestNonzeroFloat64, math.MaxFloat64, math.Nextafter(1, 2))
						}
						if nullable {
							samples = append(samples, nil)
						}
						xValues := []int64{7}
						if variant == "mixed" {
							xValues = []int64{6, 7}
						}
						var rows []oracleRow
						var wants []tri
						for _, value := range samples {
							for _, x := range xValues {
								want := triUnknown
								if value != nil {
									want = boolTri(tc.want(value.(float64)))
								}
								if variant == "not" {
									want = triNot(want)
								}
								if variant == "mixed" {
									want = triAnd(want, boolTri(x == 7))
								}
								rows = append(rows, oracleRow{101: value, 102: x})
								wants = append(wants, want)
							}
						}
						outputs := checkFloatingLogicalStages(t, source, helper, rows, wants, variant != "mixed")

						if expected := wantFinite[tc.name]; expected != nil {
							switch variant {
							case "not":
								expected = notExpr(expected)
							case "mixed":
								expected = andExpr(expected, eqI64(&planpb.ColumnInfo{FieldId: 102, DataType: schemapb.DataType_Int64}, 7))
							}
							require.True(t, proto.Equal(expected, outputs["pipeline"]), "want %v, got %v", expected, outputs["pipeline"])
						}

						if variant == "plain" && (tc.name == "generated_in" || tc.name == "generated_not_in") {
							for _, stage := range []string{"reconstruction", "domain_merge", "pipeline"} {
								result := outputs[stage]
								if tc.name == "generated_not_in" && stage != "reconstruction" {
									// Direct reconstruction admits NOT IN, but rewrite acceptance keeps
									// the original two inequalities because they cost fewer operations.
									require.True(t, proto.Equal(source, result), stage)
									continue
								}
								require.NotNil(t, result, "%s must generate membership", stage)
								if tc.name == "generated_not_in" {
									result = result.GetUnaryExpr().GetChild()
								}
								require.Len(t, result.GetTermExpr().GetValues(), 2, stage)
							}
						}
					})
				}
			}
		}
	}
}

// Exercise timestamp set and range algebra independently of the legacy schedule.
func TestLegacyOmissionTimestampDomains(t *testing.T) {
	for _, nullable := range []bool{false, true} {
		t.Run(fmt.Sprintf("nullable_%t", nullable), func(t *testing.T) {
			helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
				{FieldID: 101, Name: "ts", DataType: schemapb.DataType_Timestamptz, Nullable: nullable},
			}})
			require.NoError(t, err)
			col := &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Timestamptz, Nullable: nullable}
			cmp := func(op planpb.OpType, n int64) *planpb.Expr {
				return unaryRange(col, op, &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: n}})
			}
			t.Run("bound_template", func(t *testing.T) {
				source := cmp(planpb.OpType_GreaterThan, -1)
				source.GetUnaryRangeExpr().TemplateVariableName = "since"
				snapshot := proto.Clone(source)
				served, err := builtin.Optimize(source, helper, func(*planpb.Expr) error { return nil })
				require.NoError(t, err)
				require.True(t, proto.Equal(snapshot, served))
				require.True(t, proto.Equal(snapshot, source))
			})
			rows := []oracleRow{}
			for _, n := range []int64{math.MinInt64, math.MinInt64 + 1, -1, 0, 1, 2, 3, 4, 9007199254740992, 9007199254740993, math.MaxInt64 - 1, math.MaxInt64} {
				rows = append(rows, oracleRow{101: n})
			}
			if nullable {
				rows = append(rows, oracleRow{101: nil})
			}
			for _, tc := range []struct {
				name   string
				source *planpb.Expr
				want   func(int64) bool
			}{
				{"union", orExpr(eqI64(col, 1), eqI64(col, 3)), func(n int64) bool { return n == 1 || n == 3 }},
				{"exclusion", andExpr(cmp(planpb.OpType_NotEqual, 1), cmp(planpb.OpType_NotEqual, 3)), func(n int64) bool { return n != 1 && n != 3 }},
				{"set_intersection", andExpr(termI64(col, 0, 1, 3), termI64(col, 1, 3, 4)), func(n int64) bool { return n == 1 || n == 3 }},
				{"range_filter", andExpr(termI64(col, -1, 1, 3), cmp(planpb.OpType_GreaterThan, 0)), func(n int64) bool { return n == 1 || n == 3 }},
				{"binary_range", andExpr(&planpb.Expr{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: &planpb.BinaryRangeExpr{
					ColumnInfo: col, LowerValue: eqI64(col, 0).GetUnaryRangeExpr().GetValue(), UpperValue: eqI64(col, 4).GetUnaryRangeExpr().GetValue(), LowerInclusive: true, UpperInclusive: true,
				}}}, cmp(planpb.OpType_GreaterThan, 1)), func(n int64) bool { return n > 1 && n <= 4 }},
				{"precision", andExpr(termI64(col, 9007199254740992, 9007199254740993), cmp(planpb.OpType_NotEqual, 9007199254740992)), func(n int64) bool { return n == 9007199254740993 }},
				{"open_min", andExpr(cmp(planpb.OpType_GreaterThan, math.MinInt64), cmp(planpb.OpType_LessEqual, math.MinInt64+1)), func(n int64) bool { return n == math.MinInt64+1 }},
				{"open_max", andExpr(cmp(planpb.OpType_GreaterEqual, math.MaxInt64-1), cmp(planpb.OpType_LessThan, math.MaxInt64)), func(n int64) bool { return n == math.MaxInt64-1 }},
			} {
				t.Run(tc.name, func(t *testing.T) {
					merged, changed := omissionDomainMerge(t, tc.source, helper)
					if tc.name == "exclusion" {
						require.False(t, changed)
						require.True(t, proto.Equal(tc.source, merged))
					} else {
						require.True(t, changed)
					}
					validations := 0
					served, err := builtin.Optimize(tc.source, helper, func(*planpb.Expr) error { validations++; return nil })
					require.NoError(t, err)
					require.Equal(t, 1, validations)
					if tc.name == "exclusion" {
						require.True(t, proto.Equal(tc.source, served))
					}
					for _, candidate := range []*planpb.Expr{merged, served} {
						walkExpr(candidate, func(e *planpb.Expr) {
							var c *planpb.ColumnInfo
							if u := e.GetUnaryRangeExpr(); u != nil {
								c = u.GetColumnInfo()
							}
							if term := e.GetTermExpr(); term != nil {
								c = term.GetColumnInfo()
							}
							if c != nil {
								require.Equal(t, schemapb.DataType_Timestamptz, c.GetDataType())
								require.Equal(t, nullable, c.GetNullable())
							}
						})
						for _, row := range rows {
							want := triUnknown
							if n, ok := row[101].(int64); ok {
								want = boolTri(tc.want(n))
							}
							require.Equal(t, want, evalOracle(t, candidate, row, nil))
							require.Equal(t, triNot(want), evalOracle(t, notExpr(candidate), row, nil))
						}
					}
				})
			}
		})
	}
}
