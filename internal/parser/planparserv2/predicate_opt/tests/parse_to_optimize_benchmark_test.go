package tests

import (
	"os"
	"strconv"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/parser/planparserv2"
	cr "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter"
	merge "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/domain_merge_rewriter"
	scoped "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/scoped_contextual_rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/tests/touchstone"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/translation"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

var (
	parseToOptimizeResult   *planpb.Expr
	parseToOptimizeTreeRoot expressions.Expression
)

// Measures the served parse-to-optimized-result path end to end, then breaks the
// optimizer phase into translation, the seven rewrite passes and validated export.
func BenchmarkPredicateParseToOptimize(b *testing.B) {
	paramtable.Init()
	params := paramtable.Get()
	serving := &params.ProxyCfg.EnablePredicateOptimization
	native := &params.CommonCfg.EnabledOptimizeExpr
	cache := &params.ProxyCfg.ExprParseCacheEnabled
	for _, item := range []*paramtable.ParamItem{serving, native, cache} {
		key, previous := item.Key, item.GetValue()
		b.Cleanup(func() { require.NoError(b, params.Save(key, previous)) })
	}
	require.NoError(b, params.Save(serving.Key, "false"))
	require.NoError(b, params.Save(native.Key, "true"))
	// Parse-cache toggle: with it enabled the AST is warm and the ANTLR lex+parse
	// cost is excluded from the Parse stage; set MILVUS_PRED_OPT_CACHE=0 for the
	// cold-parse measurement. Each run must be its own process (config is
	// captured on the first parse).
	cacheEnabled := os.Getenv("MILVUS_PRED_OPT_CACHE") != "0"
	require.NoError(b, params.Save(cache.Key, strconv.FormatBool(cacheEnabled)))

	helper, err := typeutil.CreateSchemaHelper(touchstone.Schema("benchmark", false))
	require.NoError(b, err)
	validate := func(*planpb.Expr) error { return nil }

	for _, workload := range touchstone.PerformanceWorkloads() {
		b.Run(workload.Name, func(b *testing.B) {
			require.NoError(b, params.Save(serving.Key, "false"))
			source, err := planparserv2.ParseExpr(helper, workload.Query, nil)
			require.NoError(b, err)
			require.NotNil(b, source)

			context := runtime.SharedFunctionContext()
			passes := []struct {
				name string
				tree *rewriter.ExpressionTreeRewriter[struct{}]
			}{
				{"Contextual", rewriter.NewExpressionTreeRewriter[struct{}](scoped.NewScopedContextualRewriter(context))},
				{"Cleanup", rewriter.NewExpressionTreeRewriter[struct{}](cr.NewBooleanCleanupRewriter(context))},
				{"Flattening", rewriter.NewExpressionTreeRewriter[struct{}](cr.NewLogicalFlatteningRewriter())},
				{"DomainMerge", rewriter.NewExpressionTreeRewriter[struct{}](merge.NewDomainMergeRewriter(context))},
				{"Cleanup2", rewriter.NewExpressionTreeRewriter[struct{}](cr.NewBooleanCleanupRewriter(context))},
				{"Normalization", rewriter.NewExpressionTreeRewriter[struct{}](cr.NewArrayMembershipNormalizationRewriter())},
				{"Grouping", rewriter.NewExpressionTreeRewriter[struct{}](cr.NewArrayExclusionGroupingRewriter())},
			}

			root, err := translation.NewTranslator(helper, context).FromExpr(source, semantics.BoolType)
			require.NoError(b, err)
			stages := []expressions.Expression{root}
			for _, pass := range passes {
				next, err := pass.tree.Rewrite(stages[len(stages)-1], struct{}{})
				require.NoError(b, err)
				stages = append(stages, next)
			}
			final, err := stages[len(stages)-1].ToExpr()
			require.NoError(b, err)
			// The break-up schedule must reproduce the real Optimize path.
			reference, err := orchestration.Optimize(source, helper, validate)
			require.NoError(b, err)
			require.True(b, proto.Equal(reference, final))

			require.NoError(b, params.Save(serving.Key, "true"))
			b.Run("Total", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					result, err := planparserv2.ParseExpr(helper, workload.Query, nil)
					if err != nil {
						b.Fatal(err)
					}
					parseToOptimizeResult = result
				}
				b.StopTimer()
				b.ReportMetric(float64(proto.Size(source)), "input-B")
			})

			require.NoError(b, params.Save(serving.Key, "false"))
			b.Run("Breakup/Parse", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					result, err := planparserv2.ParseExpr(helper, workload.Query, nil)
					if err != nil {
						b.Fatal(err)
					}
					parseToOptimizeResult = result
				}
				b.StopTimer()
			})
			b.Run("Breakup/Translate", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					next, err := translation.NewTranslator(helper, context).FromExpr(source, semantics.BoolType)
					if err != nil {
						b.Fatal(err)
					}
					parseToOptimizeTreeRoot = next
				}
				b.StopTimer()
			})
			for index, pass := range passes {
				b.Run("Breakup/Pass/"+pass.name, func(b *testing.B) {
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						next, err := pass.tree.Rewrite(stages[index], struct{}{})
						if err != nil {
							b.Fatal(err)
						}
						parseToOptimizeTreeRoot = next
					}
					b.StopTimer()
				})
			}
			b.Run("Breakup/ExportValidate", func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					candidate, err := stages[len(stages)-1].ToExpr()
					if err != nil {
						b.Fatal(err)
					}
					if err := validate(candidate); err != nil {
						b.Fatal(err)
					}
					parseToOptimizeResult = candidate
				}
				b.StopTimer()
			})
		})
	}
}
