package tests

import (
	"fmt"
	"math/rand"
	"testing"
	"time"

	pt "github.com/milvus-io/milvus/internal/parser/planparserv2/internal/predicatetest"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Time cloning, mandatory normalization and typed optimization with a prepared schema.
// Unlike the retired benchmark, this excludes visitor traversal and test assertions.
func BenchmarkFactoringCases(b *testing.B) {
	rows := commonFactorBenchRows(1024)
	for _, kind := range []string{"common", "nocommon", "selective", "large"} {
		sizes := []int{2, 4, 8}
		if kind == "large" {
			sizes = []int{16, 64}
		}
		for _, n := range sizes {
			b.Run(fmt.Sprintf("%s/branches=%d", kind, n), func(b *testing.B) {
				input := commonFactorBenchExpr(kind, n)
				out := optimizeFactoring(b, input, false)
				schema := factoringFixtureSchema(b, input)
				validate := func(*planpb.Expr) error { return nil }
				evals := 0
				for _, row := range rows {
					pt.EvalCounting(b, out, row, &evals)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := builtin.Optimize(prepareFactoring(input), schema, validate); err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
				const filterPasses = 20
				start := time.Now()
				for pass := 0; pass < filterPasses; pass++ {
					for _, row := range rows {
						pt.EvalCounting(b, out, row, nil)
					}
				}
				b.ReportMetric(float64(countNodes(out)), "nodes")
				b.ReportMetric(float64(evals)/float64(len(rows)), "leaf-evals/row")
				b.ReportMetric(float64(time.Since(start))/float64(filterPasses*len(rows)), "filter-ns/row")
			})
		}
	}
}

// commonFactorBenchExpr builds an OR of n branches. Field 1 is the tenant,
// fields 10.. are per-branch residual columns.
//   - common:    (tenant == 7 AND r_i > i) OR ...
//   - nocommon:  (tenant == i AND r_i > i) OR ...
//   - selective: (tenant IN [0..9] AND status == 1 AND r_i == i) OR ...
//   - large:     n branches of 8 conjuncts, 3 of them shared
func commonFactorBenchExpr(kind string, n int) *planpb.Expr {
	tenant := nullableInt64Col(1)
	status := nullableInt64Col(2)
	branches := make([]*planpb.Expr, n)
	for i := 0; i < n; i++ {
		residual := nullableInt64Col(int64(10 + i))
		switch kind {
		case "common":
			branches[i] = andExpr(eqI64(tenant, 7), gtI64(residual, int64(i)))
		case "nocommon":
			branches[i] = andExpr(eqI64(tenant, int64(i)), gtI64(residual, int64(i)))
		case "selective":
			branches[i] = andExpr(termI64(tenant, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9), eqI64(status, 1), eqI64(residual, int64(i)))
		case "large":
			conj := []*planpb.Expr{eqI64(tenant, 7), eqI64(status, 1), gtI64(nullableInt64Col(3), 0)}
			for j := 0; j < 5; j++ {
				conj = append(conj, gtI64(nullableInt64Col(int64(100+i*5+j)), int64(j)))
			}
			branches[i] = andExpr(conj...)
		}
	}
	return orExpr(branches...)
}

func commonFactorBenchRows(n int) []pt.Row {
	r := rand.New(rand.NewSource(1))
	rows := make([]pt.Row, n)
	for i := range rows {
		row := pt.Row{}
		for _, f := range []int64{1, 2, 3} {
			if r.Intn(10) != 0 {
				row[f] = int64(r.Intn(10))
			}
		}
		for f := int64(10); f < 500; f++ {
			if r.Intn(10) != 0 {
				row[f] = int64(r.Intn(64))
			}
		}
		rows[i] = row
	}
	return rows
}
