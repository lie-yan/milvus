package concrete_rewriter

import (
	"strings"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Combines compatible option-less text_match occurrences across an OR region without evaluating them.
// Literals join with a space in source order; grouping requires stable reference bindings.
type TextMatchGroupingRewriter struct {
	rewriter.BaseExpressionRewriter[struct{}]
}

var _ rewriter.ExpressionRewriter[struct{}] = (*TextMatchGroupingRewriter)(nil)

// Creates a stateless rule; each call supplies its own reference identity.
func NewTextMatchGroupingRewriter() *TextMatchGroupingRewriter {
	return &TextMatchGroupingRewriter{}
}

// Rewrites children once and publishes only a fully constructed grouping result.
func (r *TextMatchGroupingRewriter) RewriteLogical(node *expressions.LogicalExpression, context struct{}, tree *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	absent := utils.Optional[expressions.Expression]{}
	if node.Operator() != expressions.Or {
		return absent, nil
	}
	rebuilt, err := tree.DefaultRewrite(node, context)
	if err != nil {
		return absent, err
	}
	result, err := groupTextMatches(rebuilt, rebuilt.Children())
	if err != nil {
		return absent, err
	}
	return utils.Some(result), nil
}

// Records a source position and its admitted text_match occurrence.
type textMatchGroup struct {
	index int
	node  *expressions.TextMatchExpression
}

// Recognizes option-less TextMatch leaves; Phrase, Fuzzy and option-bearing occurrences stay untouched.
func recognizeTextMatch(index int, operand expressions.Expression) *textMatchGroup {
	text, ok := operand.(*expressions.TextMatchExpression)
	if !ok || text.Op() != planpb.OpType_TextMatch || len(text.ExtraValues()) != 0 {
		return nil
	}
	return &textMatchGroup{index: index, node: text}
}

// Requires identical column identity.
func compatibleTextMatches(left, right *textMatchGroup) bool {
	return left.node.Reference().Equal(right.node.Reference())
}

// Space-joins literals in source order without sorting, deduplication or tokenization.
func buildTextMatch(group []*textMatchGroup) expressions.Expression {
	anchor := group[0].node
	literals := make([]string, len(group))
	for i, member := range group {
		literals[i] = member.node.Literal()
	}
	return expressions.NewTextMatchExpression(planpb.OpType_TextMatch, anchor.Reference(), strings.Join(literals, " "), nil)
}

// Prepares independent groups in first-occurrence order; any error prevents partial publication.
func groupTextMatches(source expressions.Expression, operands []expressions.Expression) (expressions.Expression, error) {
	// Recognize option-less text matches and append each to the first compatible column group.
	var groups [][]*textMatchGroup
	for index, operand := range operands {
		occurrence := recognizeTextMatch(index, operand)
		if occurrence == nil {
			continue
		}
		found := false
		for i := range groups {
			if compatibleTextMatches(groups[i][0], occurrence) {
				groups[i] = append(groups[i], occurrence)
				found = true
				break
			}
		}
		if !found {
			groups = append(groups, []*textMatchGroup{occurrence})
		}
	}
	// Replace each qualifying group at its first index and nil out the absorbed operands.
	children := append([]expressions.Expression(nil), operands...)
	changed := false
	for _, group := range groups {
		if len(group) < 2 {
			continue
		}
		children[group[0].index] = buildTextMatch(group)
		for _, member := range group[1:] {
			children[member.index] = nil
		}
		changed = true
	}
	if !changed {
		return source, nil
	}
	// Rebuild the region: drop nil slots, restoring an OR node only when several survive.
	retained := children[:0]
	for _, child := range children {
		if child != nil {
			retained = append(retained, child)
		}
	}
	result := retained[0]
	if len(retained) > 1 {
		result = expressions.NewLogicalExpression(expressions.Or, retained)
	}
	// A replacement that changes the complete result Type is rejected in favor of the source.
	if !result.Type().Equal(source.Type()) {
		return source, nil
	}
	return result, nil
}
