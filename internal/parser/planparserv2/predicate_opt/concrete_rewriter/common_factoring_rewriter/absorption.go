package common_factoring_rewriter

import "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"

// Keeps the original group separate from its eligible factor set.
type absorptionGroup struct {
	// First-occurrence representatives of admitted factors.
	factors []expressions.Expression
	// Every operand must be admitted before this group can absorb another.
	allOperandsAdmitted bool
}

// Removes supersets under either Boolean operator without changing surviving groups.
func (r *CommonFactoringRewriter) absorb(node *expressions.LogicalExpression) (expressions.Expression, error) {
	if node.Operator() == expressions.Not {
		return node, nil
	}
	// 1. Build admitted factor sets without changing the original groups.
	inner := expressions.And
	if node.Operator() == expressions.And {
		inner = expressions.Or
	}
	groups := make([]absorptionGroup, node.ChildCount())
	for i := range groups {
		operands := []expressions.Expression{node.ChildAt(i)}
		if group, ok := node.ChildAt(i).(*expressions.LogicalExpression); ok && group.Operator() == inner {
			operands = group.Children()
		}
		groups[i].allOperandsAdmitted = true
		for _, operand := range operands {
			admitted, err := r.admission.canFactor(operand)
			if err != nil {
				return nil, err
			}
			groups[i].allOperandsAdmitted = groups[i].allOperandsAdmitted && admitted
			if admitted {
				groups[i].factors = append(groups[i].factors, operand)
			}
		}
		groups[i].factors = r.admission.matcher.deduplicateFactors(groups[i].factors)
	}
	// 2. Find subset pairs, preferring the first occurrence for equal groups.
	removed := make([]bool, len(groups))
	for i := range groups {
		if removed[i] {
			continue
		}
		for j := i + 1; j < len(groups); j++ {
			if removed[j] {
				continue
			}
			keep, drop := i, j
			if !r.absorbs(groups[i], groups[j]) {
				if !r.absorbs(groups[j], groups[i]) {
					continue
				}
				keep, drop = j, i
			}
			// 3. Check omission safety and complete type for the affected pair before removal.
			source := expressions.NewLogicalExpression(node.Operator(), []expressions.Expression{node.ChildAt(i), node.ChildAt(j)})
			allowed, err := r.admission.canReplace(source, node.ChildAt(keep))
			if err != nil {
				return nil, err
			}
			if allowed {
				removed[drop] = true
				if drop == i {
					break
				}
			}
		}
	}
	// 4. Rebuild survivors in source order and verify the final complete type.
	retained := make([]expressions.Expression, 0, len(groups))
	for i := range groups {
		if !removed[i] {
			retained = append(retained, node.ChildAt(i))
		}
	}
	if len(retained) == len(groups) {
		return node, nil
	}
	candidate := retained[0]
	if len(retained) > 1 {
		candidate = expressions.NewLogicalExpression(node.Operator(), retained)
	}
	if !candidate.Type().Equal(node.Type()) {
		return node, nil
	}
	return candidate, nil
}

// Requires the whole surviving group to be a subset, not merely its eligible part.
func (r *CommonFactoringRewriter) absorbs(subset, superset absorptionGroup) bool {
	if !subset.allOperandsAdmitted || len(subset.factors) == 0 || len(subset.factors) > len(superset.factors) {
		return false
	}
	for _, factor := range subset.factors {
		matched := false
		for _, candidate := range superset.factors {
			if r.admission.matcher.hash(factor) == r.admission.matcher.hash(candidate) && factor.EquivalentConservatively(candidate) {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	return true
}
