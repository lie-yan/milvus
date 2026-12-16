package orchestration

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	extraction "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/fact_extraction"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/reconstruction"
	factoring "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/common_factoring_rewriter"
	scoped "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/scoped_contextual_rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func matchReference(scope *expressions.FieldScopeId) *expressions.ReferenceExpression {
	return expressions.NewScopedReferenceExpression(&planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Int64, ElementType: schemapb.DataType_Int64, IsElementLevel: true}, semantics.Int64Type, "items[price]", scope)
}

func matchComparison(t *testing.T, ref *expressions.ReferenceExpression, op fu.OperatorType, value int64) expressions.Expression {
	t.Helper()
	ctx := runtime.SharedFunctionContext()
	literal := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, value))
	handle, err := ctx.ComparisonFunction(op, ref.Type(), literal.Type())
	require.NoError(t, err)
	call, err := expressions.NewCallExpression(ctx, handle, []expressions.Expression{ref, literal})
	require.NoError(t, err)
	return call
}

func matchWrapper(body expressions.Expression, scope *expressions.FieldScopeId) *expressions.MatchExpression {
	source := &planpb.Expr{Expr: &planpb.Expr_MatchExpr{MatchExpr: &planpb.MatchExpr{StructName: "items", MatchType: planpb.MatchType_MatchAny}}}
	source.GetMatchExpr().ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
	return expressions.NewMatchExpression(source, body, scope)
}

func TestMatchBodyRewriteSchedule(t *testing.T) {
	scope := new(expressions.FieldScopeId)
	ref := matchReference(scope)
	atom := func(op fu.OperatorType, value int64) expressions.Expression {
		return matchComparison(t, ref, op, value)
	}
	interval := func(lo, hi int64) expressions.Expression {
		return expressions.NewLogicalExpression(expressions.And, []expressions.Expression{atom(fu.GreaterThanOrEqual, lo), atom(fu.LessThanOrEqual, hi)})
	}
	for _, test := range []struct {
		name     string
		body     expressions.Expression
		expected expressions.Expression
	}{
		{"tight bounds", expressions.NewLogicalExpression(expressions.And, []expressions.Expression{atom(fu.GreaterThan, 10), atom(fu.GreaterThan, 20)}), atom(fu.GreaterThan, 20)},
		{"compact union", expressions.NewLogicalExpression(expressions.Or, []expressions.Expression{interval(4, 6), interval(0, 3), interval(8, 9)}), expressions.NewLogicalExpression(expressions.Or, []expressions.Expression{interval(0, 6), interval(8, 9)})},
		{"membership", expressions.NewLogicalExpression(expressions.Or, []expressions.Expression{atom(fu.Equal, 1), atom(fu.Equal, 3)}), expressions.NewSpecialFormExpression(expressions.In, []expressions.Expression{ref, expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1)), expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 3))})},
		{"constant body", expressions.NewLogicalExpression(expressions.And, []expressions.Expression{atom(fu.GreaterThan, 10), atom(fu.LessThan, 5)}), expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, false))},
	} {
		t.Run(test.name, func(t *testing.T) {
			root := matchWrapper(test.body, scope)
			before, err := root.ToExpr()
			require.NoError(t, err)
			snapshot := proto.Clone(before)
			result, err := rewrite(root, runtime.SharedFunctionContext())
			require.NoError(t, err)
			require.NoError(t, expressions.CheckSanity(result))
			got := result.(*expressions.MatchExpression)
			require.Same(t, scope, got.FieldScopeId())
			require.True(t, test.expected.EquivalentConservatively(got.Predicate()), "got %s", got.Predicate())
			exported, err := got.ToExpr()
			require.NoError(t, err)
			require.Equal(t, before.GetMatchExpr().ProtoReflect().GetUnknown(), exported.GetMatchExpr().ProtoReflect().GetUnknown())
			again, err := root.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(snapshot, again))
			facts := extraction.NewScalarExtractor(runtime.SharedFunctionContext())
			_, exact := facts.Extract(root).Summary().Get()
			require.False(t, exact)
			bodySize := reconstruction.MeasureExpression(test.body)
			size := reconstruction.MeasureExpression(root)
			require.Equal(t, bodySize.NodeCount+1, size.NodeCount)
			require.Equal(t, bodySize.EstimatedOperations+1, size.EstimatedOperations)
		})
	}
}

func TestMatchSiblingScopeIsolation(t *testing.T) {
	leftScope, rightScope := new(expressions.FieldScopeId), new(expressions.FieldScopeId)
	left := matchWrapper(matchComparison(t, matchReference(leftScope), fu.GreaterThan, 10), leftScope)
	right := matchWrapper(matchComparison(t, matchReference(rightScope), fu.LessThan, 5), rightScope)
	root := expressions.NewLogicalExpression(expressions.And, []expressions.Expression{left, right})
	result, err := rewrite(root, runtime.SharedFunctionContext())
	require.NoError(t, err)
	require.True(t, root.Equal(result))
	for _, candidate := range []expressions.Expression{root, result} {
		for _, child := range candidate.Children() {
			match := child.(*expressions.MatchExpression)
			hit := false
			for _, value := range []int64{3, 20} {
				call := match.Predicate().(*expressions.CallExpression)
				require.Same(t, match.FieldScopeId(), call.ChildAt(0).(*expressions.ReferenceExpression).FieldScopeId())
				bound := call.ChildAt(1).(*expressions.LiteralExpression).Value().Integer()
				op, present := call.Operator()
				require.True(t, present)
				switch op {
				case fu.GreaterThan:
					hit = hit || value > bound
				case fu.LessThan:
					hit = hit || value < bound
				default:
					t.Fatalf("unexpected comparison %v", op)
				}
			}
			require.True(t, hit, "each ANY must independently match [3,20]")
		}
	}
	// Contextual substitution reaches repeated references within one body.
	ref := matchReference(leftScope)
	weak := matchComparison(t, ref, fu.GreaterThan, 10)
	body := expressions.NewLogicalExpression(expressions.And, []expressions.Expression{matchComparison(t, ref, fu.GreaterThan, 20), weak})
	typed := matchWrapper(body, leftScope)
	rewritten, err := rewriter.NewExpressionTreeRewriter[struct{}](scoped.NewScopedContextualRewriter(runtime.SharedFunctionContext())).Rewrite(typed, struct{}{})
	require.NoError(t, err)
	require.True(t, rewritten.(*expressions.MatchExpression).Predicate().ChildAt(1).(*expressions.LiteralExpression).Value().Bool())
	// Imported element-filter bodies remain opaque until step 4b.
	nativeBody, err := right.Predicate().ToExpr()
	require.NoError(t, err)
	opaque := expressions.NewOpaqueExpression(nativeBody, semantics.BoolType, "element body")
	filter := expressions.NewElementFilterExpression(opaque, typed, "items", new(expressions.FieldScopeId))
	updated, err := rewrite(filter, runtime.SharedFunctionContext())
	require.NoError(t, err)
	got := updated.(*expressions.ElementFilterExpression)
	require.Same(t, opaque, got.ElementExpr())
	require.Same(t, leftScope, got.Predicate().(*expressions.MatchExpression).FieldScopeId())
	require.True(t, body.ChildAt(0).Equal(got.Predicate().(*expressions.MatchExpression).Predicate()))
}

func TestMatchBodyFactoring(t *testing.T) {
	scope := new(expressions.FieldScopeId)
	ref := matchReference(scope)
	column := ref.ColumnInfo()
	column.FieldId = 102
	second := expressions.NewScopedReferenceExpression(column, ref.Type(), "items[quantity]", scope)
	column.FieldId = 103
	third := expressions.NewScopedReferenceExpression(column, ref.Type(), "items[rating]", scope)
	a := matchComparison(t, ref, fu.GreaterThan, 10)
	b := matchComparison(t, second, fu.Equal, 2)
	c := matchComparison(t, third, fu.Equal, 3)
	body := expressions.NewLogicalExpression(expressions.Or, []expressions.Expression{
		expressions.NewLogicalExpression(expressions.And, []expressions.Expression{a, b}),
		expressions.NewLogicalExpression(expressions.And, []expressions.Expression{a, c}),
	})
	root := matchWrapper(body, scope)
	result, err := rewriter.NewExpressionTreeRewriter[struct{}](factoring.NewCommonFactoringRewriter(runtime.SharedFunctionContext())).Rewrite(root, struct{}{})
	require.NoError(t, err)
	expected := expressions.NewLogicalExpression(expressions.And, []expressions.Expression{a, expressions.NewLogicalExpression(expressions.Or, []expressions.Expression{b, c})})
	require.True(t, expected.EquivalentConservatively(result.(*expressions.MatchExpression).Predicate()))
	require.Same(t, scope, result.(*expressions.MatchExpression).FieldScopeId())
}
