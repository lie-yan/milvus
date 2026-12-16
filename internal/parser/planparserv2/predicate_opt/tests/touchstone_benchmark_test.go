package tests

import (
	"testing"

	cr "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter"
	factoring "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/common_factoring_rewriter"
	merge "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/domain_merge_rewriter"
	scoped "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/scoped_contextual_rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
)

var touchstoneBenchmarkResult expressions.Expression

// Measures the original input through the scheduled passes with fresh rewriters, excluding fixture construction and verification.
func BenchmarkTouchstoneOptimization(b *testing.B) {
	f := newTouchstoneFixture(b, false)
	passes := benchmarkPasses(f.context)
	snapshot := expressions.PrettyPrint(f.input)
	stages := []expressions.Expression{f.input}
	for _, pass := range passes {
		result, err := rewriter.NewExpressionTreeRewriter[struct{}](pass.newRule()).Rewrite(stages[len(stages)-1], struct{}{})
		if err != nil {
			b.Fatal(err)
		}
		stages = append(stages, result)
	}
	if !stages[len(stages)-1].Equal(f.expected) {
		b.Fatal("schedule did not produce the expected touchstone")
	}
	check := func(b *testing.B, want expressions.Expression) {
		b.Helper()
		if !touchstoneBenchmarkResult.Equal(want) || !touchstoneBenchmarkResult.Type().Equal(f.input.Type()) {
			b.Fatal("unexpected rewrite result")
		}
		if f.evaluations != 0 {
			b.Fatal("rewriting evaluated a function")
		}
		if snapshot != expressions.PrettyPrint(f.input) {
			b.Fatal("rewriting mutated the input")
		}
	}
	b.Run("FullSchedule", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			result := f.input
			for _, pass := range passes {
				var err error
				result, err = rewriter.NewExpressionTreeRewriter[struct{}](pass.newRule()).Rewrite(result, struct{}{})
				if err != nil {
					b.Fatal(err)
				}
			}
			touchstoneBenchmarkResult = result
		}
		b.StopTimer()
		check(b, f.expected)
	})
	// Each isolated pass receives its actual intermediate input; the full-sequence timing is measured directly.
	for index, pass := range passes {
		b.Run("Pass/"+pass.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				result, err := rewriter.NewExpressionTreeRewriter[struct{}](pass.newRule()).Rewrite(stages[index], struct{}{})
				if err != nil {
					b.Fatal(err)
				}
				touchstoneBenchmarkResult = result
			}
			b.StopTimer()
			check(b, stages[index+1])
		})
	}
}

// Mirrors the serving schedule; the parse benchmark checks its output against Optimize.
func benchmarkPasses(context *fc.FunctionContext) []struct {
	name    string
	newRule func() rewriter.ExpressionRewriter[struct{}]
} {
	return []struct {
		name    string
		newRule func() rewriter.ExpressionRewriter[struct{}]
	}{
		{"Flattening", func() rewriter.ExpressionRewriter[struct{}] { return cr.NewLogicalFlatteningRewriter() }},
		{"Contextual", func() rewriter.ExpressionRewriter[struct{}] { return scoped.NewScopedContextualRewriter(context) }},
		{"Cleanup", func() rewriter.ExpressionRewriter[struct{}] { return cr.NewBooleanCleanupRewriter(context) }},
		{"CommonFactoring", func() rewriter.ExpressionRewriter[struct{}] { return factoring.NewCommonFactoringRewriter(context) }},
		{"ResidualDomainMerge", func() rewriter.ExpressionRewriter[struct{}] { return merge.NewDomainMergeRewriter(context) }},
		{"ResidualCleanup", func() rewriter.ExpressionRewriter[struct{}] { return cr.NewBooleanCleanupRewriter(context) }},
		{"Normalization", func() rewriter.ExpressionRewriter[struct{}] { return cr.NewArrayContainsNormalizationRewriter() }},
		{"Grouping", func() rewriter.ExpressionRewriter[struct{}] { return cr.NewArrayContainmentGroupingRewriter() }},
	}
}
