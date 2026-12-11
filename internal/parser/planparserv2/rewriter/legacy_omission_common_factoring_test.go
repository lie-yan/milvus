package rewriter_test

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	parser "github.com/milvus-io/milvus/internal/parser/planparserv2"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/rewriter"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Compare the unchanged prefix, legacy result and accepted replacement independently.
func TestLegacyOmissionCommonFactoring(t *testing.T) {
	cases := []struct {
		name, query               string
		baseline, omitted, served int
	}{
		{"or", `(tenant == 7 and price > 100) or (tenant == 7 and rating > 4)`, 1, 2, 1},
		{"and", `(tenant == 7 or price > 100) and (tenant == 7 or rating > 4)`, 1, 2, 1},
		{"absorption", `tenant == 7 or (tenant == 7 and price > 100)`, 1, 2, 1},
		{"partial_and", `(tenant == 7 or price > 100) and (tenant == 7 or rating > 4) and flag == true`, 1, 2, 1},
		{"partial_or_miss", `(tenant == 7 and price > 100) or (tenant == 7 and rating > 4) or flag == true`, 2, 2, 2},
		{"disjoint", `(tenant == 7 or price > 100) and (tenant == 7 or rating > 4) and (name == "a" or flag == true) and (name == "a" or plain == 1)`, 1, 2, 1},
		{"no_shared", `(tenant == 7 and price > 100) or (rating > 4 and flag == true)`, 1, 1, 1},
		{"repeated", `(tenant == 7 and tenant == 7 and price > 100) or (tenant == 7 and rating > 4)`, 1, 2, 1},
		{"residual_merge", `(tenant == 7 and rating == 3) or (tenant == 7 and rating == 5)`, 1, 2, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			omissionConfig(t)(true, false)
			schema := buildSchemaHelperForCommonFactor(t)
			source := parseRaw(t, schema, tc.query)
			factor := parseRaw(t, schema, `tenant == 7`)
			baseline := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
			calls := rewriter.OmitLegacyRulesForTest(t, "factor_or", "factor_and")
			omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
			require.Positive(t, calls["factor_or"]+calls["factor_and"])
			observation := observeOmissionAttempt(t)
			served := builtin.Apply(omitted, schema, func(*planpb.Expr) error { return nil })
			require.NoError(t, observation.err)
			require.Equal(t, 1, observation.validations)
			require.Same(t, observation.candidate, served)
			require.True(t, proto.Equal(observation.snapshot, omitted))
			if tc.name == "disjoint" {
				second := parseRaw(t, schema, `name == "a"`)
				require.Equal(t, 1, countEqual(baseline, second))
				require.Equal(t, 2, countEqual(served, second))
			}
			if tc.name == "residual_merge" {
				residual := parseRaw(t, schema, `rating in [3, 5]`)
				require.Equal(t, 1, countEqual(baseline, residual))
				require.Zero(t, countEqual(served, residual))
			}
			for i, result := range []*planpb.Expr{baseline, omitted, served} {
				require.Equal(t, []int{tc.baseline, tc.omitted, tc.served}[i], countEqualIgnoringTemplates(result, factor))
				requireSameThreeValued(t, source, result, commonFactorRows(), tc.name)
				requireSameThreeValued(t, notExpr(source), notExpr(result), commonFactorRows(), tc.name+" under NOT")
			}
		})
	}
}

func TestLegacyOmissionCommonFactoringTemplates(t *testing.T) {
	configure := omissionConfig(t)
	configure(true, false)
	schema := buildSchemaHelperForCommonFactor(t)
	calls := rewriter.OmitLegacyRulesForTest(t, "factor_or", "factor_and")
	for _, value := range []int64{7, 8} {
		t.Run(fmt.Sprint(value), func(t *testing.T) {
			values := map[string]*schemapb.TemplateValue{}
			for key, v := range map[string]int64{"a": 7, "b": value} {
				values[key] = &schemapb.TemplateValue{Val: &schemapb.TemplateValue_Int64Val{Int64Val: v}}
			}
			query := `(tenant == {a} and price > 100) or (tenant == {b} and rating > 4)`
			configure(true, false)
			omitted, err := parser.ParseExpr(schema, query, values)
			require.NoError(t, err)
			observation := observeOmissionAttempt(t)
			configure(true, true)
			served, err := parser.ParseExpr(schema, query, values)
			require.NoError(t, err)
			require.NoError(t, observation.err)
			require.Equal(t, 1, observation.validations)
			require.Same(t, observation.candidate, served)
			requireSameThreeValued(t, omitted, served, commonFactorRows(), query)
			factor := parseRaw(t, schema, `tenant == 7`)
			wantFactors := 1
			if value == 7 {
				// Equal values from distinct templates retain distinct provenance,
				// so the built-in matcher must not factor them together.
				wantFactors = 2
			}
			require.Equal(t, wantFactors, countEqualIgnoringTemplates(served, factor))
			require.Equal(t, wantFactors, countEqualIgnoringTemplates(omitted, factor))
		})
	}
	require.Positive(t, calls["factor_or"])
}

func TestLegacyOmissionCommonFactoringBranchBoundary(t *testing.T) {
	for _, n := range []int{64, 65} {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			omissionConfig(t)(true, false)
			schema := buildSchemaHelperForCommonFactor(t)
			factor := parseRaw(t, schema, `tenant == 7`)
			branches := make([]*planpb.Expr, n)
			for i := range branches {
				branches[i] = andExpr(factor, eqI64(nullableInt64Col(cfRating), int64(i)))
			}
			source := orExpr(branches...)
			baseline := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
			calls := rewriter.OmitLegacyRulesForTest(t, "factor_or", "factor_and")
			omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
			candidate, err := builtin.Optimize(omitted, schema, func(*planpb.Expr) error { return nil })
			require.NoError(t, err)
			require.Positive(t, calls["factor_or"])
			require.Equal(t, n, countEqual(omitted, factor))
			require.Equal(t, 1, countEqual(candidate, factor))
			if n == 64 {
				require.Equal(t, 1, countEqual(baseline, factor))
			} else {
				require.Equal(t, n, countEqual(baseline, factor))
			}
			for _, result := range []*planpb.Expr{baseline, omitted, candidate} {
				requireSameThreeValued(t, source, result, commonFactorRows(), fmt.Sprint(n))
			}
		})
	}
}

func TestLegacyOmissionCommonFactoringOpaqueResidual(t *testing.T) {
	omissionConfig(t)(true, false)
	schema := buildSchemaHelperForCommonFactor(t)
	source := parseRaw(t, schema, `(tenant == 7 and exists JSONField["a"]) or (tenant == 7 and exists JSONField["b"])`)
	factor := parseRaw(t, schema, `tenant == 7`)
	baseline := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
	rewriter.OmitLegacyRulesForTest(t, "factor_or", "factor_and")
	omitted := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
	observation := observeOmissionAttempt(t)
	served := builtin.Apply(omitted, schema, func(*planpb.Expr) error { return nil })
	require.NoError(t, observation.err)
	require.Equal(t, 1, observation.validations)
	require.Same(t, observation.candidate, served)
	require.Equal(t, 1, countEqual(baseline, factor))
	require.Equal(t, 2, countEqual(omitted, factor))
	require.Equal(t, 2, countEqual(served, factor))
	require.True(t, proto.Equal(observation.snapshot, omitted))
}

func BenchmarkLegacyOmissionCommonFactoring(b *testing.B) {
	schema := buildSchemaHelperForCommonFactor(b)
	source := parseRaw(b, schema, `(tenant == 7 and price > 100) or (tenant == 7 and rating > 4)`)
	b.Run("legacy", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
		}
	})
	b.Run("omitted_prefix_plus_builtin", func(b *testing.B) {
		rewriter.OmitLegacyRulesForTest(b, "factor_or", "factor_and")
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			prefix := rewriter.RewriteExpr(proto.Clone(source).(*planpb.Expr))
			_, err := builtin.Optimize(prefix, schema, func(*planpb.Expr) error { return nil })
			if err != nil {
				b.Fatal(err)
			}
		}
	})
}

func TestLegacyOmissionCommonFactoringFallback(t *testing.T) {
	configure := omissionConfig(t)
	configure(true, false)
	schema := buildSchemaHelperForCommonFactor(t)
	calls := rewriter.OmitLegacyRulesForTest(t, "factor_or", "factor_and")
	source, err := parser.ParseExpr(schema, `(tenant == 7 and price > 100) or (tenant == 7 and rating > 4)`, nil)
	require.NoError(t, err)
	require.Positive(t, calls["factor_or"])
	factor := parseRaw(t, schema, `tenant == 7`)
	require.Equal(t, 2, countEqual(source, factor)) // Disabled built-in preserves the omitted prefix.
	snapshot := proto.Clone(source)
	validated := false
	served := builtin.Apply(source, schema, func(candidate *planpb.Expr) error {
		validated = true
		require.Equal(t, 1, countEqual(candidate, factor))
		return merr.WrapErrServiceInternalMsg("injected validator rejection")
	})
	require.True(t, validated)
	require.Same(t, source, served)
	require.True(t, proto.Equal(snapshot, served))
	// A refusal returns the omitted prefix, not the legacy-factored baseline.
	refused, err := parser.ParseExpr(schema, `(tenant == 7 and JSONField["a"] > 1) or (tenant == 7 and JSONField["b"] > 2)`, nil)
	require.NoError(t, err)
	observation := observeOmissionAttempt(t)
	served = builtin.Apply(refused, schema, func(*planpb.Expr) error { t.Fatal("refused input reached validation"); return nil })
	require.Error(t, observation.err)
	require.Same(t, refused, served)
	require.Equal(t, 2, countEqual(served, factor))
}
