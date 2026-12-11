package orchestration

import (
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	factoring "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/common_factoring_rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/translation"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func factoringSchema(t *testing.T) *typeutil.SchemaHelper {
	t.Helper()
	var fields []*schemapb.FieldSchema
	for i, name := range []string{"f", "a", "b", "g", "c", "d"} {
		fields = append(fields, &schemapb.FieldSchema{FieldID: int64(100 + i), Name: name, DataType: schemapb.DataType_Int64, Nullable: true})
	}
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: fields})
	require.NoError(t, err)
	return helper
}

func factoringComparison(id, value int64) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{
		ColumnInfo: &planpb.ColumnInfo{FieldId: id, DataType: schemapb.DataType_Int64, Nullable: true}, Op: planpb.OpType_Equal, Value: payloadInteger(value),
	}}}
}

func factoringLogical(op planpb.BinaryExpr_BinaryOp, left, right *planpb.Expr) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: op, Left: left, Right: right}}}
}

func factoringSource() *planpb.Expr {
	f, a, b := factoringComparison(100, 1), factoringComparison(101, 1), factoringComparison(102, 1)
	return factoringLogical(planpb.BinaryExpr_LogicalOr, factoringLogical(planpb.BinaryExpr_LogicalAnd, f, a), factoringLogical(planpb.BinaryExpr_LogicalAnd, f, b))
}

func factoringImport(t *testing.T, source *planpb.Expr) expressions.Expression {
	t.Helper()
	root, err := translation.NewTranslator(factoringSchema(t), runtime.SharedFunctionContext()).FromExpr(source, semantics.BoolType)
	require.NoError(t, err)
	return root
}

func TestOptimizeScheduledFactoring(t *testing.T) {
	helper := factoringSchema(t)
	source := factoringSource()
	before := proto.Clone(source)
	root := factoringImport(t, source)
	prefix, err := applyRewriters(root, rewriteRules(runtime.SharedFunctionContext())[:5])
	require.NoError(t, err)
	require.Equal(t, 3, logicalBranchCount(prefix)) // Four predicates remain before the new phase.
	validations := 0
	result, err := Optimize(source, helper, func(*planpb.Expr) error { validations++; return nil })
	require.NoError(t, err)
	require.Equal(t, 1, validations)
	require.Equal(t, 2, logicalBranchCount(factoringImport(t, result)))
	want := factoringLogical(planpb.BinaryExpr_LogicalAnd, factoringComparison(100, 1), factoringLogical(planpb.BinaryExpr_LogicalOr, factoringComparison(101, 1), factoringComparison(102, 1)))
	require.True(t, proto.Equal(want, result), "got %s", result)
	require.True(t, proto.Equal(before, source))
	again, err := Optimize(result, helper, func(*planpb.Expr) error { return nil })
	require.NoError(t, err)
	require.True(t, proto.Equal(result, again))
}

func TestFactoredValidationFailureFallback(t *testing.T) {
	source := factoringSource()
	injected := merr.WrapErrServiceInternalMsg("injected validation failure")
	validate := func(candidate *planpb.Expr) error {
		require.Equal(t, 2, logicalBranchCount(factoringImport(t, candidate)))
		return injected
	}
	candidate, err := Optimize(source, factoringSchema(t), validate)
	require.Nil(t, candidate)
	require.ErrorIs(t, err, injected)
	require.Same(t, source, Apply(source, factoringSchema(t), validate))
}

func TestFactoringLookupFailureFallback(t *testing.T) {
	f, b := factoringComparison(100, 1), factoringComparison(102, 1)
	in := &planpb.Expr{Expr: &planpb.Expr_TermExpr{TermExpr: &planpb.TermExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Int64, Nullable: true}, Values: []*planpb.GenericValue{payloadInteger(1)}}}}
	not := &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: in}}}
	source := factoringLogical(planpb.BinaryExpr_LogicalOr, factoringLogical(planpb.BinaryExpr_LogicalAnd, f, not), factoringLogical(planpb.BinaryExpr_LogicalAnd, f, b))
	// Import retains the real call context; IN safety must use the phase's missing catalog.
	phase := factoring.NewCommonFactoringRewriter(fc.NewFunctionContext(fc.NewFunctionCatalog(nil), nil))
	patch := mockey.Mock(rewriteRules).Return([]rewriter.ExpressionRewriter[struct{}]{phase}).Build()
	defer patch.UnPatch()
	before := proto.Clone(source)
	validate := func(*planpb.Expr) error { t.Fatal("lookup failure reached validation"); return nil }
	candidate, err := Optimize(source, factoringSchema(t), validate)
	require.Nil(t, candidate)
	var failure *fc.CatalogError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, fc.UnsupportedLookup, failure.Category())
	require.ErrorContains(t, err, "predicate rewrite pass 1")
	require.Same(t, source, Apply(source, factoringSchema(t), validate))
	require.True(t, proto.Equal(before, source))
}

func TestFactoringDoesNotEvaluate(t *testing.T) {
	definitions := runtime.ScalarComparisonDeclarations()
	var registrations []fc.ImplementationRegistration
	for _, definition := range definitions {
		registrations = append(registrations, fc.ImplementationRegistration{
			Name: definition.Name, Signature: definition.Signature,
			Implementation: func([]*semantics.Value) (*semantics.Value, error) {
				t.Fatal("factoring phase invoked an evaluator")
				return nil, nil
			},
		})
	}
	context := fc.NewFunctionContext(fc.NewFunctionCatalog(definitions), registrations)
	root, err := translation.NewTranslator(factoringSchema(t), context).FromExpr(factoringSource(), semantics.BoolType)
	require.NoError(t, err)
	result, err := rewrite(root, context)
	require.NoError(t, err)
	require.Equal(t, 2, logicalBranchCount(result))
}

// Counts branching only to assert concrete reductions in scheduled-output tests.
func logicalBranchCount(node expressions.Expression) int {
	count := 0
	if logical, ok := node.(*expressions.LogicalExpression); ok {
		count = logical.ChildCount() - 1
	}
	for i := 0; i < node.ChildCount(); i++ {
		count += logicalBranchCount(node.ChildAt(i))
	}
	return count
}

func TestScheduledFactoringRunsOnce(t *testing.T) {
	f, a, b, g, c, d := factoringComparison(100, 1), factoringComparison(101, 1), factoringComparison(102, 1), factoringComparison(103, 1), factoringComparison(104, 1), factoringComparison(105, 1)
	or := func(a, b *planpb.Expr) *planpb.Expr { return factoringLogical(planpb.BinaryExpr_LogicalOr, a, b) }
	and := func(a, b *planpb.Expr) *planpb.Expr { return factoringLogical(planpb.BinaryExpr_LogicalAnd, a, b) }
	source := and(and(or(f, a), or(f, b)), and(or(g, c), or(g, d)))
	candidate, err := Optimize(source, factoringSchema(t), func(*planpb.Expr) error { return nil })
	require.NoError(t, err)
	require.Equal(t, 6, logicalBranchCount(factoringImport(t, candidate))) // Seven predicates; the disjoint second opportunity remains.

	source = or(and(f, factoringComparison(101, 1)), and(f, factoringComparison(101, 2)))
	candidate, err = Optimize(source, factoringSchema(t), func(*planpb.Expr) error { return nil })
	require.NoError(t, err)
	require.Equal(t, 2, logicalBranchCount(factoringImport(t, candidate))) // Residual OR is not normalized into IN afterward.
	require.NotNil(t, candidate.GetBinaryExpr().Right.GetBinaryExpr())
}
