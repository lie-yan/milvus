package orchestration

import (
	"fmt"
	"testing"

	"github.com/cockroachdb/errors"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	cr "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter"
	factoring "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/common_factoring_rewriter"
	merge "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/domain_merge_rewriter"
	scoped "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/scoped_contextual_rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/translation"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// trackingRule records pass visits and can replace a literal or inject a failure.
type trackingRule struct {
	rewriter.BaseExpressionRewriter[struct{}]
	id      int
	order   *[]int
	err     error
	replace bool
}

func (r trackingRule) RewriteLiteral(node *expressions.LiteralExpression, _ struct{}, _ *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	*r.order = append(*r.order, r.id)
	if r.replace {
		return utils.Some[expressions.Expression](expressions.NewLiteralExpression(semantics.NewBool(node.Type(), !node.Value().Bool()))), r.err
	}
	return utils.Optional[expressions.Expression]{}, r.err
}

func TestRewriteSchedule(t *testing.T) {
	rules := rewriteRules(runtime.SharedFunctionContext())
	require.Len(t, rules, 8)
	require.IsType(t, &scoped.ScopedContextualRewriter{}, rules[0])
	require.IsType(t, &cr.BooleanCleanupRewriter{}, rules[1])
	require.IsType(t, &cr.LogicalFlatteningRewriter{}, rules[2])
	require.IsType(t, &merge.DomainMergeRewriter{}, rules[3])
	require.IsType(t, &cr.BooleanCleanupRewriter{}, rules[4])
	require.IsType(t, &factoring.CommonFactoringRewriter{}, rules[5])
	require.IsType(t, &cr.ArrayMembershipNormalizationRewriter{}, rules[6])
	require.IsType(t, &cr.ArrayExclusionGroupingRewriter{}, rules[7])

	var order []int
	tracked := make([]rewriter.ExpressionRewriter[struct{}], 0, 8)
	for i := 1; i <= 8; i++ {
		tracked = append(tracked, trackingRule{id: i, order: &order, replace: i == 1})
	}
	root := expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, true))
	result, err := applyRewriters(root, tracked)
	require.NoError(t, err)
	require.NotSame(t, root, result)
	require.False(t, result.(*expressions.LiteralExpression).Value().Bool())
	require.Equal(t, []int{1, 2, 3, 4, 5, 6, 7, 8}, order)
}

func TestOptimizeRewriteFailures(t *testing.T) {
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{})
	require.NoError(t, err)
	source := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	before := proto.Clone(source)
	for fail := 1; fail <= 8; fail++ {
		t.Run(fmt.Sprint(fail), func(t *testing.T) {
			injected := errors.New("rewrite failure")
			var order []int
			rules := make([]rewriter.ExpressionRewriter[struct{}], 0, 8)
			for i := 1; i <= 8; i++ {
				rule := trackingRule{id: i, order: &order}
				if i == fail {
					rule.err = injected
				}
				rules = append(rules, rule)
			}
			validated := false
			candidate, err := attempt(source, helper, func(*planpb.Expr) error {
				validated = true
				return nil
			}, func(root expressions.Expression, _ *fc.FunctionContext) (expressions.Expression, error) {
				return applyRewriters(root, rules)
			})
			require.Nil(t, candidate)
			require.ErrorIs(t, err, injected)
			require.ErrorContains(t, err, fmt.Sprintf("pass %d", fail))
			require.False(t, validated)
			want := []int{1, 2, 3, 4, 5, 6, 7, 8}
			require.Equal(t, want[:fail], order)
			require.True(t, proto.Equal(before, source))
		})
	}
}

func TestOptimizeCandidate(t *testing.T) {
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64},
	}}
	helper, err := typeutil.CreateSchemaHelper(schema)
	require.NoError(t, err)
	comparison := &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{
		ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64},
		Op:         planpb.OpType_GreaterThan, Value: &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: 3}},
	}}}
	source := &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{
		Op:    planpb.BinaryExpr_LogicalAnd,
		Left:  &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}},
		Right: comparison,
	}}}
	before, schemaBefore := proto.Clone(source), proto.Clone(schema)
	rejection := errors.New("validation failed")
	candidate, err := Optimize(source, helper, func(*planpb.Expr) error { return rejection })
	require.Nil(t, candidate)
	require.ErrorIs(t, err, rejection)
	require.True(t, proto.Equal(before, source))
	require.True(t, proto.Equal(schemaBefore, schema))
	var validated *planpb.Expr
	result, err := Optimize(source, helper, func(expr *planpb.Expr) error {
		validated = expr
		return nil
	})
	require.NoError(t, err)
	require.True(t, proto.Equal(comparison, result))
	require.Same(t, validated, result)
	require.True(t, proto.Equal(before, source))
	require.True(t, proto.Equal(schemaBefore, schema))
	comparison.GetUnaryRangeExpr().Value.GetVal().(*planpb.GenericValue_Int64Val).Int64Val = 9
	require.Equal(t, int64(3), result.GetUnaryRangeExpr().Value.GetInt64Val())
}

// Arithmetic comparisons resolve the promoted overloads and export a fresh carrier rather than staying opaque.
func TestOptimizeArithmeticComparison(t *testing.T) {
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
	}}
	helper, err := typeutil.CreateSchemaHelper(schema)
	require.NoError(t, err)
	source := &planpb.Expr{Expr: &planpb.Expr_BinaryArithOpEvalRangeExpr{BinaryArithOpEvalRangeExpr: &planpb.BinaryArithOpEvalRangeExpr{
		ColumnInfo:   &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64},
		ArithOp:      planpb.ArithOpType_Add,
		RightOperand: &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: 1}},
		Op:           planpb.OpType_GreaterThan,
		Value:        &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: 7}},
	}}}
	before := proto.Clone(source)
	candidate, err := Optimize(source, helper, func(*planpb.Expr) error { return nil })
	require.NoError(t, err)
	require.NotSame(t, source, candidate)
	require.True(t, proto.Equal(before, source))
	carrier := candidate.GetBinaryArithOpEvalRangeExpr()
	require.NotNil(t, carrier)
	require.Equal(t, planpb.ArithOpType_Add, carrier.ArithOp)
	require.Equal(t, planpb.OpType_GreaterThan, carrier.Op)
	require.Equal(t, int64(1), carrier.RightOperand.GetInt64Val())
	require.Equal(t, int64(7), carrier.Value.GetInt64Val())
}

func TestRewriteDoesNotEvaluate(t *testing.T) {
	definitions := runtime.ScalarComparisonDeclarations()
	calls := 0
	registrations := make([]fc.ImplementationRegistration, 0, len(definitions))
	for _, definition := range definitions {
		registrations = append(registrations, fc.ImplementationRegistration{
			Name: definition.Name, Signature: definition.Signature,
			Implementation: func([]*semantics.Value) (*semantics.Value, error) {
				calls++
				t.Fatal("rewrite invoked an evaluator")
				return nil, nil
			},
		})
	}
	ctx := fc.NewFunctionContext(fc.NewFunctionCatalog(definitions), registrations)
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64, Nullable: true},
	}})
	require.NoError(t, err)
	comparison := func(value int64) *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{
			ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64, Nullable: true},
			Op:         planpb.OpType_GreaterThan, Value: &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: value}},
		}}}
	}
	source := &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{
		Op: planpb.BinaryExpr_LogicalAnd, Left: comparison(3), Right: comparison(2),
	}}}
	root, err := translation.NewTranslator(helper, ctx).FromExpr(source, semantics.BoolType)
	require.NoError(t, err)
	rewritten, err := rewrite(root, ctx)
	require.NoError(t, err)
	require.True(t, root.Type().Equal(rewritten.Type()))
	require.Zero(t, calls)
}
