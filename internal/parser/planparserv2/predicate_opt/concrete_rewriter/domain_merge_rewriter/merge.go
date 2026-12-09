package domain_merge_rewriter

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	extraction "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/fact_extraction"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/reconstruction"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
)

// columnGroup collects same-column atoms and their source positions in a flat region.
type columnGroup struct {
	// Shared column identity; ReferenceExpression.Equal includes the full Type.
	operand *expressions.ReferenceExpression
	// Ordered source positions of the group's children.
	indices []int
	// Ordered group members.
	children []expressions.Expression
}

// Combines exact same-column atoms of a flat AND/OR region, skipping Float32
// and leaving unsupported forms, Boolean literals, and single-atom groups
// unchanged.
func mergeSameColumnRegion(operator expressions.LogicalOperator, source expressions.Expression, flatChildren []expressions.Expression, extractor *extraction.ScalarExtractor, reconstructor *reconstruction.ScalarReconstructor) (expressions.Expression, error) {
	var groups []*columnGroup
	for index, child := range flatChildren {
		if _, literal := child.(*expressions.LiteralExpression); literal {
			continue
		}
		// Merging rebuilds literals from semantic summaries and drops template
		// provenance. Leave template-sourced atoms intact so exports can keep
		// their template names and EXPLAIN redaction can elide the values.
		if containsTemplateLiteral(child) {
			continue
		}
		summary, exact := extractor.Extract(child).Summary().Get()
		if !exact {
			continue
		}
		operand := summary.Operand()
		// Float32 literals narrow before comparison, so distinct float64 values
		// can collapse and make set algebra unsound; keep native narrowing shape.
		if operand.Type().Kind() == schemapb.DataType_Float {
			continue
		}
		var group *columnGroup
		for _, candidate := range groups {
			if candidate.operand.Equal(operand) {
				group = candidate
				break
			}
		}
		if group == nil {
			group = &columnGroup{operand: operand}
			groups = append(groups, group)
		}
		group.indices = append(group.indices, index)
		group.children = append(group.children, child)
	}

	children := append([]expressions.Expression(nil), flatChildren...)
	changed := false
	for _, group := range groups {
		if len(group.children) < 2 {
			continue
		}
		groupNode := expressions.NewLogicalExpression(operator, group.children)
		summary, exact := extractor.Extract(groupNode).Summary().Get()
		if !exact {
			continue
		}
		candidate, present := reconstructor.Reconstruct(summary).Get()
		if !present {
			continue
		}
		if !candidate.Type().Equal(groupNode.Type()) {
			continue
		}
		if !strictlySmaller(candidate, groupNode) {
			continue
		}
		children[group.indices[0]] = candidate
		for _, index := range group.indices[1:] {
			children[index] = nil
		}
		changed = true
	}

	if !changed {
		return source, nil
	}
	retained := make([]expressions.Expression, 0, len(children))
	for _, child := range children {
		if child != nil {
			retained = append(retained, child)
		}
	}
	var result expressions.Expression
	if len(retained) == 1 {
		result = retained[0]
	} else {
		result = expressions.NewLogicalExpression(operator, retained)
	}
	if !result.Type().Equal(source.Type()) {
		return source, nil
	}
	return result, nil
}

// Reports whether any literal in the expression carries a template variable
// name, which exports and redaction must preserve.
func containsTemplateLiteral(e expressions.Expression) bool {
	if literal, ok := e.(*expressions.LiteralExpression); ok {
		return literal.TemplateVariableName() != ""
	}
	for _, child := range e.Children() {
		if containsTemplateLiteral(child) {
			return true
		}
	}
	return false
}

// Reports whether candidate is structurally smaller than original, preferring
// fewer nodes and, on ties, fewer non-literal nodes.
func strictlySmaller(candidate, original expressions.Expression) bool {
	c := reconstruction.MeasureExpression(candidate)
	o := reconstruction.MeasureExpression(original)
	if c.NodeCount < o.NodeCount {
		return true
	}
	if c.NodeCount > o.NodeCount {
		return false
	}
	return c.NodeCount-c.LiteralOccurrences < o.NodeCount-o.LiteralOccurrences
}
