package rewriter_test

import (
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	parser "github.com/milvus-io/milvus/internal/parser/planparserv2"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/rewriter"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

type omissionObservation struct {
	source, snapshot, candidate *planpb.Expr
	err                         error
	attempts, validations       int
}

// Observe the real Optimize call and real parser validator, without substituting
// a candidate. Apply remains the serving boundary, so fallback is observable too.
func observeOmissionAttempt(t *testing.T) *omissionObservation {
	t.Helper()
	observation := &omissionObservation{}
	var original func(*planpb.Expr, *typeutil.SchemaHelper, func(*planpb.Expr) error) (*planpb.Expr, error)
	patch := mockey.Mock(builtin.Optimize).Origin(&original).To(func(source *planpb.Expr, schema *typeutil.SchemaHelper, validate func(*planpb.Expr) error) (*planpb.Expr, error) {
		observation.attempts++
		observation.source = source
		observation.snapshot = proto.Clone(source).(*planpb.Expr)
		observation.candidate, observation.err = original(source, schema, func(candidate *planpb.Expr) error {
			observation.validations++
			return validate(candidate)
		})
		return observation.candidate, observation.err
	}).Build()
	t.Cleanup(func() { patch.UnPatch() })
	return observation
}

func omissionConfig(t *testing.T) func(bool, bool) {
	t.Helper()
	params := paramtable.Get()
	legacy, builtIn := &params.CommonCfg.EnabledOptimizeExpr, &params.ProxyCfg.EnablePredicateOptimization
	oldLegacy, oldBuiltIn := legacy.GetValue(), builtIn.GetValue()
	t.Cleanup(func() {
		require.NoError(t, params.Save(legacy.Key, oldLegacy))
		require.NoError(t, params.Save(builtIn.Key, oldBuiltIn))
	})
	return func(legacyEnabled, builtInEnabled bool) {
		value := func(enabled bool) string {
			if enabled {
				return "true"
			}
			return "false"
		}
		require.NoError(t, params.Save(legacy.Key, value(legacyEnabled)))
		require.NoError(t, params.Save(builtIn.Key, value(builtInEnabled)))
	}
}

func omissionSchema(t *testing.T) *typeutil.SchemaHelper {
	t.Helper()
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 101, Name: "x", DataType: schemapb.DataType_Int64},
		{FieldID: 102, Name: "n", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: 103, Name: "j", DataType: schemapb.DataType_JSON},
		{FieldID: 104, Name: "a", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64},
	}})
	require.NoError(t, err)
	return helper
}

func TestLegacyOmissionScalarBoundary(t *testing.T) {
	// Each oracle is independent of both rewrite implementations. This corpus
	// establishes harness sensitivity, not exhaustive domain/native parity.
	cases := []struct {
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
					require.Equal(t, tc.want(x), evalOmissionInt(t, expr, x), "x=%d", x)
				}
			}
			t.Logf("omitted=%v calls=%v shadowed=%t accepted=true changed=%t", tc.ids, counts, tc.shadowed, !proto.Equal(omitted, served))
		})
	}
}

// Counts scalar tests, treating a two-sided range as two comparisons. This is a
// fixture assertion about simplification, not a runtime cost model.
func omissionAtomCount(e *planpb.Expr) int {
	if b := e.GetBinaryExpr(); b != nil {
		return omissionAtomCount(b.Left) + omissionAtomCount(b.Right)
	}
	if u := e.GetUnaryExpr(); u != nil {
		return omissionAtomCount(u.Child)
	}
	if e.GetAlwaysTrueExpr() != nil || e.GetValueExpr() != nil {
		return 0
	}
	if e.GetBinaryRangeExpr() != nil {
		return 2
	}
	return 1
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
					require.Equal(t, tc.value && x > 5, evalOmissionInt(t, expr, x))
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

// A deliberately small independent evaluator for this Int64 harness corpus.
// Unsupported nodes fail the test rather than silently counting as false.
func evalOmissionInt(t *testing.T, e *planpb.Expr, x int64) bool {
	t.Helper()
	compare := func(op planpb.OpType, value int64) bool {
		switch op {
		case planpb.OpType_Equal:
			return x == value
		case planpb.OpType_NotEqual:
			return x != value
		case planpb.OpType_GreaterThan:
			return x > value
		case planpb.OpType_GreaterEqual:
			return x >= value
		case planpb.OpType_LessThan:
			return x < value
		case planpb.OpType_LessEqual:
			return x <= value
		default:
			t.Fatalf("unsupported comparison %s", op)
			return false
		}
	}
	switch node := e.Expr.(type) {
	case *planpb.Expr_AlwaysTrueExpr:
		return true
	case *planpb.Expr_ValueExpr:
		_, ok := node.ValueExpr.Value.Val.(*planpb.GenericValue_BoolVal)
		require.True(t, ok)
		return node.ValueExpr.Value.GetBoolVal()
	case *planpb.Expr_UnaryExpr:
		require.Equal(t, planpb.UnaryExpr_Not, node.UnaryExpr.Op)
		return !evalOmissionInt(t, node.UnaryExpr.Child, x)
	case *planpb.Expr_BinaryExpr:
		b := node.BinaryExpr
		left, right := evalOmissionInt(t, b.Left, x), evalOmissionInt(t, b.Right, x)
		if b.Op == planpb.BinaryExpr_LogicalAnd {
			return left && right
		}
		require.Equal(t, planpb.BinaryExpr_LogicalOr, b.Op)
		return left || right
	case *planpb.Expr_TermExpr:
		require.Equal(t, int64(101), node.TermExpr.ColumnInfo.FieldId)
		for _, value := range node.TermExpr.Values {
			if x == value.GetInt64Val() {
				return true
			}
		}
		return false
	case *planpb.Expr_UnaryRangeExpr:
		require.Equal(t, int64(101), node.UnaryRangeExpr.ColumnInfo.FieldId)
		return compare(node.UnaryRangeExpr.Op, node.UnaryRangeExpr.Value.GetInt64Val())
	case *planpb.Expr_BinaryRangeExpr:
		b := node.BinaryRangeExpr
		require.Equal(t, int64(101), b.ColumnInfo.FieldId)
		lower, upper := b.LowerValue.GetInt64Val(), b.UpperValue.GetInt64Val()
		return (x > lower || (b.LowerInclusive && x == lower)) && (x < upper || (b.UpperInclusive && x == upper))
	default:
		t.Fatalf("unsupported expression %T", e.Expr)
		return false
	}
}
