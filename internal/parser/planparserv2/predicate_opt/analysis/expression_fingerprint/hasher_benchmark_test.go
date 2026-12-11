package expression_fingerprint

import (
	"fmt"
	"strings"
	"testing"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Excludes expression construction and separates first traversal from memo hits.
func BenchmarkExpressionHasher(b *testing.B) {
	cases := map[string]expressions.Expression{}
	for _, size := range []int{128, 1024} {
		children := make([]expressions.Expression, size+1)
		for i := range children {
			children[i] = integer(int64(i))
		}
		cases[fmt.Sprintf("IN/%d", size)] = expressions.NewSpecialFormExpression(expressions.In, children)
		logical := make([]expressions.Expression, size)
		for i := range logical {
			logical[i] = expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, i%2 == 0))
		}
		cases[fmt.Sprintf("logical/%d", size)] = expressions.NewLogicalExpression(expressions.And, logical)
	}
	for _, size := range []int{1024, 65536} {
		cases[fmt.Sprintf("string/%d", size)] = expressions.NewLiteralExpression(semantics.NewVarChar(semantics.NewVarCharType(nil, false), strings.Repeat("x", size)))
	}
	for _, depth := range []int{8, 16} {
		var node expressions.Expression = expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, true))
		for i := 0; i < depth; i++ {
			node = expressions.NewLogicalExpression(expressions.And, []expressions.Expression{node, node})
		}
		cases[fmt.Sprintf("shared_DAG/%d", depth)] = node
	}
	for name, node := range cases {
		b.Run(name, func(b *testing.B) {
			b.Run("cold", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					var h ExpressionHasher
					h.Hash(node)
				}
			})
			b.Run("memo_hit", func(b *testing.B) {
				var h ExpressionHasher
				h.Hash(node)
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					h.Hash(node)
				}
			})
		})
	}
}
