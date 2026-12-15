package common_factoring_rewriter

import (
	"fmt"
	"testing"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/expression_fingerprint"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
)

// Includes fresh fingerprint memoization and collision-bucket confirmation.
func BenchmarkFactorDeduplication(b *testing.B) {
	for _, size := range []int{128, 1024} {
		for _, distinct := range []bool{false, true} {
			input := make([]expressions.Expression, size)
			for i := range input {
				id := i % 8
				if distinct {
					id = i
				}
				input[i] = boolRef(int64(id))
			}
			for _, collision := range []bool{false, true} {
				b.Run(fmt.Sprintf("n=%d/distinct=%t/collision=%t", size, distinct, collision), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						m := newFactorMatcher()
						if collision {
							m.hash = func(expressions.Expression) expression_fingerprint.Fingerprint {
								return expression_fingerprint.Fingerprint{}
							}
						}
						m.deduplicateFactors(input)
					}
				})
			}
		}
	}
}

// Equal fingerprints still require recursive, unordered-set comparison.
func BenchmarkLogicalFactorMatching(b *testing.B) {
	for _, size := range []int{128, 1024} {
		left, right := make([]expressions.Expression, size), make([]expressions.Expression, size)
		for i := range left {
			left[i], right[size-i-1] = boolRef(int64(i)), boolRef(int64(i))
		}
		input := []expressions.Expression{logical(expressions.And, left...), logical(expressions.And, right...)}
		b.Run(fmt.Sprintf("reversed/%d", size), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				newFactorMatcher().deduplicateFactors(input)
			}
		})
	}
	for _, depth := range []int{4, 8} {
		var left, right expressions.Expression = boolRef(1), boolRef(1)
		for i := 0; i < depth; i++ {
			left, right = logical(expressions.And, left, left), logical(expressions.And, right, right)
		}
		input := []expressions.Expression{left, right}
		b.Run(fmt.Sprintf("separate_shared_DAGs/%d", depth), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				newFactorMatcher().deduplicateFactors(input)
			}
		})
	}
}
