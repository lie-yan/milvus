package tests

import (
	"testing"

	cr "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter"
	scoped "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/scoped_contextual_rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
)

var touchstoneBenchmarkResult expressions.Expression

// Measures the original input through five reusable passes, excluding fixture construction and verification.
func BenchmarkTouchstoneOptimization(b *testing.B) {
	f := newTouchstoneFixture(b, false)
	passes := []struct {
		name string
		tree *rewriter.ExpressionTreeRewriter[struct{}]
	}{
		{"Contextual", rewriter.NewExpressionTreeRewriter[struct{}](scoped.NewScopedContextualRewriter(f.context))},
		{"Cleanup", rewriter.NewExpressionTreeRewriter[struct{}](cr.NewBooleanCleanupRewriter(f.context))},
		{"Flattening", rewriter.NewExpressionTreeRewriter[struct{}](cr.NewLogicalFlatteningRewriter())},
		{"Normalization", rewriter.NewExpressionTreeRewriter[struct{}](cr.NewArrayMembershipNormalizationRewriter())},
		{"Grouping", rewriter.NewExpressionTreeRewriter[struct{}](cr.NewArrayExclusionGroupingRewriter())},
	}
	snapshot := expressions.PrettyPrint(f.input)
	stages := []expressions.Expression{f.input}
	for _, pass := range passes {
		result, err := pass.tree.Rewrite(stages[len(stages)-1], struct{}{})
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
	b.Run("FivePasses", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			result := f.input
			for _, pass := range passes {
				var err error
				result, err = pass.tree.Rewrite(result, struct{}{})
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
				result, err := pass.tree.Rewrite(stages[index], struct{}{})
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
