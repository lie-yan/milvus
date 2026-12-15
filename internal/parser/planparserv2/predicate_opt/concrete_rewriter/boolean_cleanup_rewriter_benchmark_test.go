package concrete_rewriter_test

import (
	"fmt"
	"testing"

	cr "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Measures decisive cleanup with shared or distinct IN occurrences, including cache population.
func BenchmarkBooleanCleanupOmission(b *testing.B) {
	ctx := runtime.SharedFunctionContext()
	no := expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, false))
	for _, size := range []int{1, 1024} {
		arguments := make([]expressions.Expression, size+1)
		for i := range arguments {
			arguments[i] = expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, int64(i)))
		}
		for _, shared := range []bool{false, true} {
			in := expressions.NewSpecialFormExpression(expressions.In, arguments)
			branches := make([]expressions.Expression, 32)
			for i := range branches {
				if !shared {
					in = expressions.NewSpecialFormExpression(expressions.In, arguments)
				}
				branches[i] = expressions.NewLogicalExpression(expressions.And, []expressions.Expression{in, no})
			}
			root := expressions.NewLogicalExpression(expressions.Or, branches)
			b.Run(fmt.Sprintf("n=%d/shared=%t", size, shared), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					result, err := rewriter.NewExpressionTreeRewriter[struct{}](cr.NewBooleanCleanupRewriter(ctx)).Rewrite(root, struct{}{})
					if err != nil || result == nil {
						b.Fatal("cleanup failed", err)
					}
				}
			})
		}
	}
}
