package common_factoring_rewriter

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/expression_fingerprint"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
)

func TestCommonFactorExtraction(t *testing.T) {
	a, b, c := absorptionPredicate(t, 1, false), absorptionPredicate(t, 2, false), absorptionPredicate(t, 3, false)
	d, e := absorptionPredicate(t, 4, false), absorptionPredicate(t, 5, false)
	and := func(xs ...expressions.Expression) expressions.Expression { return logical(expressions.And, xs...) }
	or := func(xs ...expressions.Expression) expressions.Expression { return logical(expressions.Or, xs...) }
	opaque := admissionOpaque()
	cases := []struct {
		name         string
		source, want expressions.Expression
	}{
		{"OR", or(and(a, b), and(a, c)), and(a, or(b, c))},
		{"AND", and(or(a, b), or(a, c)), or(a, and(b, c))},
		{"three branches", or(and(a, b), and(a, c), and(a, d)), and(a, or(b, c, d))},
		{"multiple factors in first branch order", or(and(b, a, c), and(a, b, d)), and(b, a, or(c, d))},
		{"residual order", or(and(b, a, c), and(d, a, e)), and(a, or(and(b, c), and(d, e)))},
		{"partial AND with opaque sibling", and(opaque, or(a, b), c, or(a, d)), and(opaque, or(a, and(b, d)), c)},
		{"largest group", and(or(a, b), or(a, c), or(b, d), or(b, e)), and(or(b, and(a, d, e)), or(a, c))},
		{"disjoint groups leave later opportunity", and(or(a, b), or(a, c), or(d, e), or(d, b)), and(or(a, and(b, c)), or(d, e), or(d, b))},
		{"first seen tie", and(or(a, b), or(a, c), or(b, d)), and(or(a, and(b, c)), or(b, d))},
		{"duplicates count once", and(or(a, a, b), or(a, c), or(b, d), or(b, e)), and(or(b, and(a, d, e)), or(a, c))},
		{"absorption before extraction", or(and(a, b), and(a, b, c), and(a, d)), and(a, or(b, d))},
		{"flatten before selection", and(or(a, b), and(or(a, c), or(a, d))), or(a, and(b, c, d))},
		{"flatten inner groups", or(and(a, and(b, c)), and(a, d)), and(a, or(and(b, c), d))},
		{"splice chain exposed by child absorption", or(and(or(a, b), or(a, b, c)), d), or(a, b, d)},
		{"splice exposed chain", or(and(a, or(a, c)), and(a, b)), a},
		{"safe NOT residual", or(and(a, logical(expressions.Not, b)), and(a, c)), and(a, or(logical(expressions.Not, b), c))},
		{"outer NOT", logical(expressions.Not, or(and(a, b), and(a, c))), logical(expressions.Not, and(a, or(b, c)))},
	}
	for _, source := range []expressions.Expression{
		or(and(a, b), and(a, c), d), // OR does not select a partial group.
		or(and(a, b), and(c, d)),
		or(and(a, opaque), and(a, b)),
		and(or(a, opaque), or(a, b)),
		or(a, and(a, absorptionPredicate(t, 2, true))), // Empty residual must not narrow type.
	} {
		cases = append(cases, struct {
			name         string
			source, want expressions.Expression
		}{"miss", source, source})
	}
	for _, collision := range []bool{false, true} {
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/collision=%t", tc.name, collision), func(t *testing.T) {
				rule := NewCommonFactoringRewriter(runtime.SharedFunctionContext())
				if collision {
					rule.admission.matcher.hash = func(expressions.Expression) expression_fingerprint.Fingerprint {
						return expression_fingerprint.Fingerprint{}
					}
				}
				before := tc.source.String()
				result, err := rewriter.NewExpressionTreeRewriter[struct{}](rule).Rewrite(tc.source, struct{}{})
				require.NoError(t, err)
				require.True(t, result.Equal(tc.want), "got %s; want %s", result, tc.want)
				require.True(t, result.Type().Equal(tc.source.Type()))
				require.Equal(t, before, tc.source.String())
				if tc.source == tc.want {
					require.Same(t, tc.source, result)
				} else {
					require.Less(t, predicateOccurrences(result), predicateOccurrences(tc.source))
				}
			})
		}
	}
}

func TestFactoringThreeValuedSemantics(t *testing.T) {
	a, b, c, d := absorptionPredicate(t, 1, true), absorptionPredicate(t, 2, true), absorptionPredicate(t, 3, true), absorptionPredicate(t, 4, true)
	for _, outer := range []expressions.LogicalOperator{expressions.And, expressions.Or} {
		inner := expressions.And
		if outer == expressions.And {
			inner = expressions.Or
		}
		sources := []expressions.Expression{
			logical(outer, logical(inner, a, b), logical(inner, a, c)),
			logical(outer, logical(inner, b, a, c), logical(inner, a, b, d)),
			logical(outer, logical(inner, a, b), logical(inner, a, c), logical(inner, a, d)),
			logical(outer, logical(inner, a, logical(expressions.Not, b)), logical(inner, a, c)),
		}
		if outer == expressions.And {
			sources = append(sources,
				logical(outer, logical(inner, a, b), c, logical(inner, a, d)),
				logical(outer, logical(inner, a, b), logical(inner, a, c), logical(inner, b, d)))
		}
		for _, source := range sources {
			for _, negate := range []bool{false, true} {
				input := source
				if negate {
					input = logical(expressions.Not, input)
				}
				result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewCommonFactoringRewriter(runtime.SharedFunctionContext())).Rewrite(input, struct{}{})
				require.NoError(t, err)
				require.Less(t, predicateOccurrences(result), predicateOccurrences(input))
				require.True(t, input.Type().Equal(result.Type()))
				for x := 0; x < 3; x++ {
					for y := 0; y < 3; y++ {
						for z := 0; z < 3; z++ {
							for w := 0; w < 3; w++ {
								values := map[int64]int{1: x, 2: y, 3: z, 4: w}
								require.Equal(t, absorptionTruth(input, values), absorptionTruth(result, values), "%s: %v", input, values)
							}
						}
					}
				}
			}
		}
	}
}

func TestFactoringResidualFailure(t *testing.T) {
	a, b := absorptionPredicate(t, 1, false), absorptionPredicate(t, 2, false)
	in := admissionIN(admissionRef(semantics.Int64Type), expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1)))
	source := logical(expressions.Or, logical(expressions.And, a, logical(expressions.Not, in)), logical(expressions.And, a, b))
	before := source.String()
	ctx := fc.NewFunctionContext(fc.NewFunctionCatalog(nil), nil)
	result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewCommonFactoringRewriter(ctx)).Rewrite(source, struct{}{})
	require.Nil(t, result)
	var failure *fc.CatalogError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, fc.UnsupportedLookup, failure.Category())
	require.Equal(t, before, source.String())
}

func TestFactoringEmptyResidual(t *testing.T) {
	a, b := absorptionPredicate(t, 1, false), absorptionPredicate(t, 2, false)
	for _, outer := range []expressions.LogicalOperator{expressions.And, expressions.Or} {
		inner := expressions.And
		if outer == expressions.And {
			inner = expressions.Or
		}
		for _, residual := range []expressions.Expression{b, admissionOpaque(), absorptionPredicate(t, 2, true)} {
			source := logical(outer, a, logical(inner, a, residual))
			// Exercise extraction's fallback directly; ordinary traversal absorbs first.
			result, err := NewCommonFactoringRewriter(runtime.SharedFunctionContext()).extract(source)
			require.NoError(t, err)
			if residual == b {
				require.Same(t, a, result)
			} else {
				require.Same(t, source, result)
			}
		}
	}
}

func TestFactoringINAndBoundaries(t *testing.T) {
	ref := admissionRef(semantics.Int64Type)
	one := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1))
	two := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 2))
	in := admissionIN(ref, one, two)
	b, c := absorptionPredicate(t, 2, false), absorptionPredicate(t, 3, false)
	makeSource := func(other expressions.Expression) *expressions.LogicalExpression {
		return logical(expressions.Or, logical(expressions.And, in, b), logical(expressions.And, other, c))
	}
	tree := rewriter.NewExpressionTreeRewriter[struct{}](NewCommonFactoringRewriter(runtime.SharedFunctionContext()))
	source := makeSource(admissionIN(ref, one, two))
	result, err := tree.Rewrite(source, struct{}{})
	require.NoError(t, err)
	require.True(t, result.Equal(logical(expressions.And, in, logical(expressions.Or, b, c))))
	for _, other := range []expressions.Expression{admissionIN(ref, two, one), admissionIN(ref, one, two, two)} {
		miss := makeSource(other)
		result, err = tree.Rewrite(miss, struct{}{})
		require.NoError(t, err)
		require.Same(t, miss, result)
	}
	element := admissionOpaque()
	wrapper := expressions.NewElementFilterExpression(element, source, "items")
	result, err = tree.Rewrite(wrapper, struct{}{})
	require.NoError(t, err)
	filter := result.(*expressions.ElementFilterExpression)
	require.Same(t, element, filter.ElementExpr())
	require.True(t, filter.Predicate().Equal(logical(expressions.And, in, logical(expressions.Or, b, c))))
	require.Same(t, source, wrapper.Predicate())
}
