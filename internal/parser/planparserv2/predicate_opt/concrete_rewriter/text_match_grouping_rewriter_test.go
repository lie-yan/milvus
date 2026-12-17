package concrete_rewriter

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func textMatchReference(t *testing.T, fieldID int64, nullable bool) *expressions.ReferenceExpression {
	t.Helper()
	column := &planpb.ColumnInfo{FieldId: fieldID, DataType: schemapb.DataType_VarChar, Nullable: nullable}
	return expressions.NewReferenceExpression(column, semantics.NewVarCharType(nil, nullable), "doc")
}

func textMatchLeaf(t *testing.T, reference *expressions.ReferenceExpression, op planpb.OpType, literal string, options ...*planpb.GenericValue) *expressions.TextMatchExpression {
	t.Helper()
	return expressions.NewTextMatchExpression(op, reference, literal, options)
}

func option(value int64) *planpb.GenericValue {
	return &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: value}}
}

// Same-column TextMatch occurrences space-join in source order.
func TestTextMatchGroupingMerge(t *testing.T) {
	for _, nullable := range []bool{false, true} {
		reference := textMatchReference(t, 100, nullable)
		root := flattenLogical(t, expressions.Or,
			textMatchLeaf(t, reference, planpb.OpType_TextMatch, "A C"),
			textMatchLeaf(t, reference, planpb.OpType_TextMatch, "B D"),
		)
		before := root.String()
		result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewTextMatchGroupingRewriter()).Rewrite(root, struct{}{})
		require.NoError(t, err)
		merged := result.(*expressions.TextMatchExpression)
		require.Equal(t, planpb.OpType_TextMatch, merged.Op())
		require.Equal(t, "A C B D", merged.Literal())
		require.True(t, merged.Reference().Equal(reference))
		require.Empty(t, merged.ExtraValues())
		require.True(t, result.Type().Equal(root.Type()))
		require.Equal(t, before, root.String())
		again, err := rewriter.NewExpressionTreeRewriter[struct{}](NewTextMatchGroupingRewriter()).Rewrite(result, struct{}{})
		require.NoError(t, err)
		require.Same(t, result, again)
	}
}

// Different columns stay separate; same-column occurrences among mixed columns still merge.
func TestTextMatchGroupingColumns(t *testing.T) {
	a := textMatchReference(t, 100, false)
	b := textMatchReference(t, 101, false)
	root := flattenLogical(t, expressions.Or,
		textMatchLeaf(t, a, planpb.OpType_TextMatch, "A"),
		textMatchLeaf(t, b, planpb.OpType_TextMatch, "B"),
		textMatchLeaf(t, a, planpb.OpType_TextMatch, "C"),
	)
	result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewTextMatchGroupingRewriter()).Rewrite(root, struct{}{})
	require.NoError(t, err)
	require.Equal(t, 2, result.ChildCount())
	mergedA := result.ChildAt(0).(*expressions.TextMatchExpression)
	require.Equal(t, "A C", mergedA.Literal())
	require.True(t, mergedA.Reference().Equal(a))
	other := result.ChildAt(1).(*expressions.TextMatchExpression)
	require.Equal(t, "B", other.Literal())
	require.True(t, other.Reference().Equal(b))
}

// Option-bearing, Phrase and Fuzzy occurrences are not merge candidates.
func TestTextMatchGroupingBoundaries(t *testing.T) {
	reference := textMatchReference(t, 100, false)
	cases := map[string][]expressions.Expression{
		"option-bearing": {
			textMatchLeaf(t, reference, planpb.OpType_TextMatch, "A"),
			textMatchLeaf(t, reference, planpb.OpType_TextMatch, "B", option(1)),
		},
		"phrase": {
			textMatchLeaf(t, reference, planpb.OpType_PhraseMatch, "A"),
			textMatchLeaf(t, reference, planpb.OpType_PhraseMatch, "B"),
		},
		"fuzzy": {
			textMatchLeaf(t, reference, planpb.OpType_TextMatchFuzzy, "A"),
			textMatchLeaf(t, reference, planpb.OpType_TextMatchFuzzy, "B"),
		},
	}
	for name, operands := range cases {
		t.Run(name, func(t *testing.T) {
			root := flattenLogical(t, expressions.Or, operands...)
			result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewTextMatchGroupingRewriter()).Rewrite(root, struct{}{})
			require.NoError(t, err)
			require.Same(t, root, result)
		})
	}
}

// Literals preserve order, interior spaces and duplicates without tokenization.
func TestTextMatchGroupingOrder(t *testing.T) {
	reference := textMatchReference(t, 100, false)
	root := flattenLogical(t, expressions.Or,
		textMatchLeaf(t, reference, planpb.OpType_TextMatch, "A"),
		textMatchLeaf(t, reference, planpb.OpType_TextMatch, "A"),
		textMatchLeaf(t, reference, planpb.OpType_TextMatch, "B C"),
	)
	result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewTextMatchGroupingRewriter()).Rewrite(root, struct{}{})
	require.NoError(t, err)
	merged := result.(*expressions.TextMatchExpression)
	require.Equal(t, "A A B C", merged.Literal())
}

// A single occurrence does not form a group.
func TestTextMatchGroupingSingleSource(t *testing.T) {
	reference := textMatchReference(t, 100, false)
	flag := expressions.NewOpaqueExpression(&planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}, semantics.BoolType, "flag")
	root := flattenLogical(t, expressions.Or, textMatchLeaf(t, reference, planpb.OpType_TextMatch, "A"), flag)
	result, err := rewriter.NewExpressionTreeRewriter[struct{}](NewTextMatchGroupingRewriter()).Rewrite(root, struct{}{})
	require.NoError(t, err)
	require.Same(t, root, result)
}
