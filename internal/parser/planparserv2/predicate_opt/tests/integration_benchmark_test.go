package tests

import (
	"fmt"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/parser/planparserv2"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/tests/touchstone"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

var (
	integrationBenchmarkExpr *planpb.Expr
	integrationBenchmarkPlan *planpb.PlanNode
)

func countBenchmarkContainsAll(expr *planpb.Expr) int {
	if expr == nil {
		return 0
	}
	if contains := expr.GetJsonContainsExpr(); contains != nil && contains.GetOp() == planpb.JSONContainsExpr_ContainsAll {
		return 1
	}
	if binary := expr.GetBinaryExpr(); binary != nil {
		return countBenchmarkContainsAll(binary.GetLeft()) + countBenchmarkContainsAll(binary.GetRight())
	}
	if unary := expr.GetUnaryExpr(); unary != nil {
		return countBenchmarkContainsAll(unary.GetChild())
	}
	return 0
}

// Measures warmed optimizer attempts and parser plans; standalone attempts exclude placement validation.
func BenchmarkPredicateIntegration(b *testing.B) {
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
	require.NoError(b, params.Save(cache.Key, "true"))

	helper, err := typeutil.CreateSchemaHelper(touchstone.Schema("benchmark", false))
	require.NoError(b, err)
	workloads := touchstone.PerformanceWorkloads()
	opaque := make([]string, 32)
	for i := range opaque {
		opaque[i] = fmt.Sprintf("array_contains_all(tag_ids, [%d, %d])", i, i+1)
	}
	workloads = append(workloads, touchstone.Workload{
		Name: "opaque_32", Query: "pk > 7 and (" + strings.Join(opaque, " or ") + ")",
	})
	validate := func(*planpb.Expr) error { return nil }

	for _, workload := range workloads {
		b.Run(workload.Name, func(b *testing.B) {
			require.NoError(b, params.Save(serving.Key, "false"))
			source, err := planparserv2.ParseExpr(helper, workload.Query, nil)
			require.NoError(b, err)
			if workload.Name == "opaque_32" {
				require.Equal(b, 32, countBenchmarkContainsAll(source))
			}
			for _, mode := range []struct {
				name string
				run  func(*planpb.Expr, *typeutil.SchemaHelper, func(*planpb.Expr) error) (*planpb.Expr, error)
			}{{"builtin_roundtrip", builtin.RoundTrip}, {"builtin_optimize", builtin.Optimize}} {
				b.Run(mode.name, func(b *testing.B) {
					candidate, err := mode.run(source, helper, validate)
					require.NoError(b, err)
					require.NotNil(b, candidate)
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						candidate, err = mode.run(source, helper, validate)
						if err != nil || candidate == nil {
							b.Fatalf("built-in attempt: %v", err)
						}
					}

					integrationBenchmarkExpr = candidate
					b.StopTimer()
					b.ReportMetric(float64(proto.Size(source)), "input-B")
				})
			}
			for _, servingEnabled := range []bool{false, true} {
				b.Run(fmt.Sprintf("parser_serving=%t", servingEnabled), func(b *testing.B) {
					require.NoError(b, params.Save(serving.Key, strconv.FormatBool(servingEnabled)))
					plan, err := planparserv2.CreateRetrievePlan(helper, workload.Query, nil)
					require.NoError(b, err)
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						plan, err = planparserv2.CreateRetrievePlan(helper, workload.Query, nil)
						if err != nil {
							b.Fatal(err)
						}
					}
					integrationBenchmarkPlan = plan
					b.StopTimer()
					b.ReportMetric(float64(proto.Size(source)), "input-B")
					b.ReportMetric(float64(proto.Size(plan)), "plan-B")
				})
			}
		})
	}
}
