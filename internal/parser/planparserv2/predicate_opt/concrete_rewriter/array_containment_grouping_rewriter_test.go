package concrete_rewriter

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func groupingContext(element *semantics.Type, targets int, evaluations *int) *fc.FunctionContext {
	array := semantics.NewArrayType(element, false)
	var entries []declarations.FunctionDeclaration
	var registrations []fc.ImplementationRegistration
	for i := 0; i <= targets; i++ {
		name, builtin, second := "contains", fu.BuiltInArrayContains, element
		if i > 0 {
			name, builtin, second = "any", fu.BuiltInArrayContainsAny, array
		}
		if i == 2 {
			name = "another_any"
		}
		metadata := functions.NewFunctionMetadata(functions.NewFunctionSignature([]*semantics.Type{array, second}, semantics.BoolType), name, utils.Some(builtin), utils.Optional[fu.OperatorType]{}, []fu.NullPolicy{fu.PropagateNull, fu.NullPolicyUnspecified})
		declaration := functions.DeclarationFromMetadata(fu.NewFunctionName("grouping", name), metadata)
		entries = append(entries, declaration)
		registrations = append(registrations, fc.ImplementationRegistration{Name: declaration.Name, Signature: declaration.Signature, Implementation: func([]*semantics.Value) (*semantics.Value, error) {
			*evaluations++
			return semantics.NewBool(semantics.BoolType, true), nil
		}})
	}
	return fc.NewFunctionContext(fc.NewFunctionCatalog(entries), registrations)
}

func exclusion(t *testing.T, ctx *fc.FunctionContext, input expressions.Expression, candidate *semantics.Value, any bool) *expressions.LogicalExpression {
	t.Helper()
	name := fu.BuiltInArrayContains
	if any {
		name = fu.BuiltInArrayContainsAny
	}
	literal := cleanupLiteral(t, candidate)
	handle, err := ctx.LookupBuiltInFunction(name, []*semantics.Type{input.Type(), literal.Type()})
	require.NoError(t, err)
	call, err := expressions.NewCallExpression(ctx, handle, []expressions.Expression{input, literal})
	require.NoError(t, err)
	return flattenLogical(t, expressions.Not, call)
}

// Group flattened conjunctions, preserving interleaved operands, candidate duplicates and nullable Types.
func TestArrayExclusionGrouping(t *testing.T) {
	for _, nullable := range []bool{false, true} {
		evaluations := 0
		ctx := groupingContext(semantics.Int64Type, 1, &evaluations)
		one, two := semantics.NewInteger(semantics.Int64Type, 1), semantics.NewInteger(semantics.Int64Type, 2)
		array := semantics.NewArrayType(one.Type(), false)
		input := cleanupLiteral(t, semantics.NewArray(array.WithNullability(nullable), []*semantics.Value{one}))
		first := exclusion(t, ctx, input, two, false)
		second := exclusion(t, ctx, input, semantics.NewArray(array, []*semantics.Value{one, two}), true)
		otherInput := cleanupLiteral(t, input.Value())
		otherFirst := exclusion(t, ctx, otherInput, one, false)
		otherSecond := exclusion(t, ctx, otherInput, two, false)
		flag := expressions.NewOpaqueExpression(&planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}, semantics.BoolType, "flag")
		root := flattenLogical(t, expressions.And,
			flattenLogical(t, expressions.And, first, otherFirst),
			flattenLogical(t, expressions.And, flag, second, otherSecond))
		before := root.String()
		tree := rewriter.NewExpressionTreeRewriter[struct{}](NewArrayContainmentGroupingRewriter())
		flat, err := rewriter.NewExpressionTreeRewriter[struct{}](NewLogicalFlatteningRewriter()).Rewrite(root, struct{}{})
		require.NoError(t, err)
		result, err := tree.Rewrite(flat, struct{}{})
		require.NoError(t, err)
		wantFirst := exclusion(t, ctx, input, semantics.NewArray(array, []*semantics.Value{two, one, two}), true)
		wantOther := exclusion(t, ctx, otherInput, semantics.NewArray(array, []*semantics.Value{one, two}), true)
		require.True(t, result.Equal(flattenLogical(t, expressions.And, wantFirst, wantOther, flag)))
		require.True(t, result.Type().Equal(root.Type()))
		require.Equal(t, before, root.String())
		again, err := tree.Rewrite(result, struct{}{})
		require.NoError(t, err)
		require.Same(t, result, again)
		require.Zero(t, evaluations)
	}
}

// Identity and shape boundaries prohibit grouping even when array payloads or catalog meanings look equal.
func TestArrayExclusionGroupingIdentity(t *testing.T) {
	evaluations := 0
	ctx := groupingContext(semantics.Int64Type, 1, &evaluations)
	value := semantics.NewInteger(semantics.Int64Type, 1)
	array := semantics.NewArrayType(value.Type(), false)
	input := cleanupLiteral(t, semantics.NewArray(array, []*semantics.Value{value}))
	other := cleanupLiteral(t, input.Value())
	foreign := groupingContext(value.Type(), 1, &evaluations)
	opaque := expressions.NewOpaqueExpression(&planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}, array, "array")
	first := exclusion(t, ctx, input, value, false)
	for _, root := range []*expressions.LogicalExpression{
		flattenLogical(t, expressions.And, first, exclusion(t, ctx, other, value, false)),
		flattenLogical(t, expressions.And, first, exclusion(t, foreign, input, value, false)),
		flattenLogical(t, expressions.And, exclusion(t, ctx, opaque, value, false), exclusion(t, ctx, opaque, value, false)),
		flattenLogical(t, expressions.Or, first, first),
	} {
		result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewArrayContainmentGroupingRewriter()).Rewrite(root, struct{}{})
		require.NoError(t, err)
		require.Same(t, root, result)
	}
	// An empty nested array is one contains candidate, not an empty contains-any list.
	nested := semantics.NewArray(array, nil)
	nestedContext := groupingContext(array, 1, &evaluations)
	nestedInput := cleanupLiteral(t, semantics.NewArray(semantics.NewArrayType(array, false), []*semantics.Value{nested}))
	not := exclusion(t, nestedContext, nestedInput, nested, false)
	result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewArrayContainmentGroupingRewriter()).Rewrite(flattenLogical(t, expressions.And, not, not), struct{}{})
	require.NoError(t, err)
	payload := result.ChildAt(0).ChildAt(1).(*expressions.LiteralExpression).Value()
	require.Equal(t, 2, payload.ElementCount())
	require.True(t, payload.ElementAt(0).Equal(nested))
	require.Zero(t, evaluations)
}

// A later missing target retains its group, whereas ambiguity aborts all tentative local replacements.
func TestArrayExclusionGroupingPublication(t *testing.T) {
	value := semantics.NewInteger(semantics.Int64Type, 1)
	array := semantics.NewArrayType(value.Type(), false)
	input := cleanupLiteral(t, semantics.NewArray(array, []*semantics.Value{value}))
	for _, targets := range []int{0, 2} {
		evaluations := 0
		good := groupingContext(value.Type(), 1, &evaluations)
		other := groupingContext(value.Type(), targets, &evaluations)
		a, b := exclusion(t, good, input, value, false), exclusion(t, other, input, value, false)
		root := flattenLogical(t, expressions.And, a, b, a, b)
		before := root.String()
		result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewArrayContainmentGroupingRewriter()).Rewrite(root, struct{}{})
		if targets == 2 {
			require.Nil(t, result)
			var failure *fc.CatalogError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, fc.AmbiguousLookup, failure.Category())
		} else {
			require.NoError(t, err)
			require.Same(t, b, result.ChildAt(1))
			require.Same(t, b, result.ChildAt(2))
		}
		require.Equal(t, before, root.String())
		require.Zero(t, evaluations)
	}
}

// Equivalent references group by semantic identity; a different field remains separate.
func TestArrayExclusionReferenceIdentity(t *testing.T) {
	evaluations := 0
	ctx := groupingContext(semantics.Int64Type, 1, &evaluations)
	value := semantics.NewInteger(semantics.Int64Type, 1)
	array := semantics.NewArrayType(value.Type(), false)
	reference := func(id int64) *expressions.ReferenceExpression {
		return expressions.NewReferenceExpression(&planpb.ColumnInfo{FieldId: id, DataType: array.Kind(), ElementType: value.Type().Kind()}, array, "array")
	}
	first := exclusion(t, ctx, reference(1), value, false)
	for _, id := range []int64{1, 2} {
		root := flattenLogical(t, expressions.And, first, exclusion(t, ctx, reference(id), value, false))
		result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewArrayContainmentGroupingRewriter()).Rewrite(root, struct{}{})
		require.NoError(t, err)
		if id == 1 {
			require.Equal(t, expressions.Not, result.(*expressions.LogicalExpression).Operator())
			require.Same(t, first.ChildAt(0).ChildAt(0), result.ChildAt(0).ChildAt(0))
		} else {
			require.Same(t, root, result)
		}
	}
}

type groupingObserver struct {
	*ArrayContainmentGroupingRewriter
	visits             int
	input, replacement expressions.Expression
}

func (r *groupingObserver) RewriteLiteral(node *expressions.LiteralExpression, _ struct{}, _ *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	r.visits++
	if node == r.input {
		return utils.Some(r.replacement), nil
	}
	return utils.Optional[expressions.Expression]{}, nil
}

// A grouping miss preserves association and accepted boundary rewrites, visiting shared occurrences once.
func TestArrayExclusionGroupingTraversal(t *testing.T) {
	evaluations := 0
	ctx := groupingContext(semantics.Int64Type, 0, &evaluations)
	value := semantics.NewInteger(semantics.Int64Type, 1)
	array := semantics.NewArrayType(value.Type(), false)
	input := cleanupLiteral(t, semantics.NewArray(array, []*semantics.Value{value}))
	replacement := cleanupLiteral(t, input.Value())
	not := exclusion(t, ctx, input, value, false)
	root := flattenLogical(t, expressions.And, flattenLogical(t, expressions.And, not, not), not)
	rule := &groupingObserver{ArrayContainmentGroupingRewriter: NewArrayContainmentGroupingRewriter(), input: input, replacement: replacement}
	result, err := rewriter.NewExpressionTreeRewriter[struct{}](rule).Rewrite(root, struct{}{})
	require.NoError(t, err)
	require.Equal(t, 6, rule.visits)
	require.Equal(t, expressions.And, result.ChildAt(0).(*expressions.LogicalExpression).Operator())
	require.Equal(t, expressions.Not, result.ChildAt(1).(*expressions.LogicalExpression).Operator())
	require.Same(t, replacement, result.ChildAt(1).ChildAt(0).ChildAt(0))
	require.Same(t, input, not.ChildAt(0).ChildAt(0))
	require.Zero(t, evaluations)
}
