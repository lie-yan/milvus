package common_factoring_rewriter

import "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"

// Keeps source occurrences for rebuilding and a set view for intersection.
type factoringGroup struct {
	// Original ordered operands, including unsupported residuals and duplicates.
	operands []expressions.Expression
	// Admitted factors in first-occurrence order.
	factors []expressions.Expression
}

// Extracts from all OR branches or the largest shared-factor group of AND clauses.
func (r *CommonFactoringRewriter) extract(node *expressions.LogicalExpression) (expressions.Expression, error) {
	if node.Operator() == expressions.Not {
		return node, nil
	}
	// 1. Build ordered operand lists and admitted factor sets for each group.
	inner := expressions.And
	if node.Operator() == expressions.And {
		inner = expressions.Or
	}
	groups := make([]factoringGroup, node.ChildCount())
	for i := range groups {
		groups[i].operands = []expressions.Expression{node.ChildAt(i)}
		if child, ok := node.ChildAt(i).(*expressions.LogicalExpression); ok && child.Operator() == inner {
			groups[i].operands = child.Children()
		}
		factors, err := r.admission.admittedFactors(groups[i].operands)
		if err != nil {
			return nil, err
		}
		groups[i].factors = factors
	}

	// 2. Select all OR branches or the largest shared-factor group of AND clauses.
	selected := r.selectGroups(node.Operator(), groups)
	if len(selected) < 2 {
		return node, nil
	}
	// 3. Intersect factors, preserving their order in the first selected group.
	common := groups[selected[0]].factors
	for _, index := range selected[1:] {
		var intersection []expressions.Expression
		for _, factor := range common {
			if r.admission.matcher.contains(groups[index].factors, factor) {
				intersection = append(intersection, factor)
			}
		}
		common = intersection
	}
	if len(common) == 0 {
		return node, nil
	}

	// 4. Remove common occurrences and build the candidate from ordered residuals.
	var originals, residuals []expressions.Expression
	emptyResidual := false
	for _, index := range selected {
		originals = append(originals, node.ChildAt(index))
		var residual []expressions.Expression
		for _, operand := range groups[index].operands {
			if !r.admission.matcher.contains(common, operand) {
				residual = append(residual, operand)
			}
		}
		if len(residual) == 0 {
			emptyResidual = true
		} else {
			residuals = append(residuals, combineLogical(inner, residual))
		}
	}
	source := expressions.NewLogicalExpression(node.Operator(), originals)
	var candidate expressions.Expression
	if emptyResidual {
		// Use the same safety/type-preserving absorption path; never invent a neutral literal.
		var err error
		candidate, err = r.absorb(source)
		if err != nil {
			return nil, err
		}
	} else {
		operands := append([]expressions.Expression(nil), common...)
		operands = append(operands, combineLogical(node.Operator(), residuals))
		candidate = combineLogical(inner, operands)
	}
	// 5. Require omission safety, identical complete type and fewer predicate occurrences.
	allowed, err := r.admission.canReplace(source, candidate)
	if err != nil {
		return nil, err
	}
	if !allowed || predicateOccurrences(candidate) >= predicateOccurrences(source) {
		return node, nil
	}

	// 6. Replace at the first selected position, preserving order and the final complete type.
	var retained []expressions.Expression
	next := 0
	for i := 0; i < node.ChildCount(); i++ {
		if next < len(selected) && i == selected[next] {
			if next == 0 {
				retained = append(retained, candidate)
			}
			next++
		} else {
			retained = append(retained, node.ChildAt(i))
		}
	}
	result := combineLogical(node.Operator(), retained)
	if !result.Type().Equal(node.Type()) {
		return node, nil
	}
	return result, nil
}

// Counts each factor once per clause; first-seen factors break ties.
func (r *CommonFactoringRewriter) selectGroups(operator expressions.LogicalOperator, groups []factoringGroup) []int {
	if operator == expressions.Or {
		selected := make([]int, len(groups))
		for i := range selected {
			selected[i] = i
		}
		return selected
	}
	var factors []expressions.Expression
	for _, group := range groups {
		factors = append(factors, group.factors...)
	}
	var selected []int
	for _, factor := range r.admission.matcher.deduplicateFactors(factors) {
		var occurrences []int
		for i, group := range groups {
			if r.admission.matcher.contains(group.factors, factor) {
				occurrences = append(occurrences, i)
			}
		}
		if len(occurrences) > len(selected) {
			selected = occurrences
		}
	}
	return selected
}

// Counts Boolean leaf occurrences, including repeated references to shared subtrees.
func predicateOccurrences(node expressions.Expression) int {
	group, ok := node.(*expressions.LogicalExpression)
	if !ok {
		return 1
	}
	count := 0
	for i := 0; i < group.ChildCount(); i++ {
		count += predicateOccurrences(group.ChildAt(i))
	}
	return count
}

// Reuses a singleton and flattens newly exposed same-operator chains otherwise.
func combineLogical(operator expressions.LogicalOperator, children []expressions.Expression) expressions.Expression {
	if len(children) == 1 {
		return children[0]
	}
	return flattenRegion(expressions.NewLogicalExpression(operator, children))
}

// Splices same-operator children in source order, preserving duplicates and boundaries.
func flattenRegion(node *expressions.LogicalExpression) *expressions.LogicalExpression {
	if node.Operator() == expressions.Not {
		return node
	}
	// Avoid building a child slice when this region is already flat.
	nested := false
	for i := 0; i < node.ChildCount(); i++ {
		if group, ok := node.ChildAt(i).(*expressions.LogicalExpression); ok && group.Operator() == node.Operator() {
			nested = true
			break
		}
	}
	if !nested {
		return node
	}
	var children []expressions.Expression
	var appendChild func(expressions.Expression)
	appendChild = func(child expressions.Expression) {
		if group, ok := child.(*expressions.LogicalExpression); ok && group.Operator() == node.Operator() {
			for i := 0; i < group.ChildCount(); i++ {
				appendChild(group.ChildAt(i))
			}
		} else {
			children = append(children, child)
		}
	}
	for i := 0; i < node.ChildCount(); i++ {
		appendChild(node.ChildAt(i))
	}
	if len(children) == node.ChildCount() {
		return node
	}
	return expressions.NewLogicalExpression(node.Operator(), children)
}
