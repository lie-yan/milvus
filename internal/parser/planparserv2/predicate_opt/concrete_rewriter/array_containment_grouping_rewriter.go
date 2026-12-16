package concrete_rewriter

import (
	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Combines compatible array containment calls across a logical region without evaluating them.
// Grouping requires stable successful reference bindings and pure, stable, total array containment semantics.
// The current schedule registers the negated-exclusion kind; positive Any/All grouping is added in a later step.
type ArrayContainmentGroupingRewriter struct {
	rewriter.BaseExpressionRewriter[struct{}]
}

var _ rewriter.ExpressionRewriter[struct{}] = (*ArrayContainmentGroupingRewriter)(nil)

// Creates a stateless rule using each array containment call's retained context.
func NewArrayContainmentGroupingRewriter() *ArrayContainmentGroupingRewriter {
	return &ArrayContainmentGroupingRewriter{}
}

// Rewrites children once and publishes only a fully constructed grouping result.
func (r *ArrayContainmentGroupingRewriter) RewriteLogical(node *expressions.LogicalExpression, context struct{}, tree *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	absent := utils.Optional[expressions.Expression]{}
	if node.Operator() != expressions.And {
		return absent, nil
	}
	rebuilt, err := tree.DefaultRewrite(node, context)
	if err != nil {
		return absent, err
	}
	result, err := groupContainments(rebuilt, rebuilt.Children(), []containmentGrouping{negativeContainmentGrouping()})
	if err != nil {
		return absent, err
	}
	return utils.Some(result), nil
}

// Records a source position and its admitted immutable array containment arguments.
type arrayContainment struct {
	// Boundary position used for stable replacement placement.
	index int
	// Array containment invocation; the negated kind records the call beneath logical NOT.
	call *expressions.CallExpression
	// Ordered candidate Values; nested arrays remain individual candidates.
	candidates []*semantics.Value
}

// Binds one grouping kind's recognizer, compatibility test and replacement builder.
type containmentGrouping struct {
	recognize  func(index int, node expressions.Expression) (*arrayContainment, error)
	compatible func(left, right *arrayContainment) bool
	build      func(group []*arrayContainment) (expressions.Expression, error)
}

// Describes negated-exclusion grouping: NOT Contains/ContainsAny merges into NOT ContainsAny under AND.
func negativeContainmentGrouping() containmentGrouping {
	return containmentGrouping{recognize: recognizeArrayExclusion, compatible: compatibleArrayExclusions, build: buildArrayExclusion}
}

// Recognizes literal exclusions over references or shared literal arrays before querying metadata.
func recognizeArrayExclusion(index int, node expressions.Expression) (*arrayContainment, error) {
	not, ok := node.(*expressions.LogicalExpression)
	if !ok || not.Operator() != expressions.Not {
		return nil, nil
	}
	call, ok := not.ChildAt(0).(*expressions.CallExpression)
	if !ok || call.ChildCount() != 2 {
		return nil, nil
	}
	input := call.ChildAt(0)
	switch input.(type) {
	case *expressions.ReferenceExpression, *expressions.LiteralExpression:
	default:
		return nil, nil
	}
	element, array := input.Type().Element()
	if !array || element.Nullable() {
		return nil, nil
	}
	literal, ok := call.ChildAt(1).(*expressions.LiteralExpression)
	if !ok || literal.Type().Nullable() {
		return nil, nil
	}
	name := fu.BuiltInArrayContains
	var candidates []*semantics.Value
	if literal.Type().Equal(element) {
		candidates = []*semantics.Value{literal.Value()}
	} else {
		candidateElement, array := literal.Type().Element()
		if !array || !candidateElement.Equal(element) || literal.Value().ElementCount() == 0 {
			return nil, nil
		}
		name = fu.BuiltInArrayContainsAny
		candidates = literal.Value().Elements()
	}
	metadata, err := call.Context().Metadata(call.Handle())
	if err != nil {
		return nil, err
	}
	if actual, _ := metadata.BuiltInName().Get(); actual != name {
		return nil, nil
	}
	return &arrayContainment{index: index, call: call, candidates: candidates}, nil
}

// Requires identical contexts and reference identity or shared literal nodes, with exact array Types.
func compatibleArrayExclusions(left, right *arrayContainment) bool {
	if left.call.Context() != right.call.Context() {
		return false
	}
	a, b := left.call.ChildAt(0), right.call.ChildAt(0)
	if !a.Type().Equal(b.Type()) {
		return false
	}
	if reference, ok := a.(*expressions.ReferenceExpression); ok {
		return reference.Equal(b)
	}
	return a == b
}

// Prepares independent groups per kind in first-occurrence order; any error prevents partial publication.
func groupContainments(source expressions.Expression, operands []expressions.Expression, kinds []containmentGrouping) (expressions.Expression, error) {
	type collectedGroup struct {
		kind    int
		members []*arrayContainment
	}
	var groups []collectedGroup
	for kind, grouping := range kinds {
		for index, operand := range operands {
			occurrence, err := grouping.recognize(index, operand)
			if err != nil {
				return nil, err
			}
			if occurrence == nil {
				continue
			}
			found := false
			for i := range groups {
				if groups[i].kind != kind {
					continue
				}
				if grouping.compatible(groups[i].members[0], occurrence) {
					groups[i].members = append(groups[i].members, occurrence)
					found = true
					break
				}
			}
			if !found {
				groups = append(groups, collectedGroup{kind: kind, members: []*arrayContainment{occurrence}})
			}
		}
	}
	children := append([]expressions.Expression(nil), operands...)
	changed := false
	for _, collected := range groups {
		if len(collected.members) < 2 {
			continue
		}
		replacement, err := kinds[collected.kind].build(collected.members)
		if err != nil {
			return nil, err
		}
		if replacement == nil {
			continue
		}
		children[collected.members[0].index] = replacement
		for _, member := range collected.members[1:] {
			children[member.index] = nil
		}
		changed = true
	}
	if !changed {
		return source, nil
	}
	retained := children[:0]
	for _, child := range children {
		if child != nil {
			retained = append(retained, child)
		}
	}
	result := retained[0]
	if len(retained) > 1 {
		result = expressions.NewLogicalExpression(expressions.And, retained)
	}
	if !result.Type().Equal(source.Type()) {
		return source, nil
	}
	return result, nil
}

// Concatenates candidates without sorting or deduplication and resolves contains-any through the anchor context.
func buildArrayExclusion(group []*arrayContainment) (expressions.Expression, error) {
	anchor := group[0].call
	input := anchor.ChildAt(0)
	element, _ := input.Type().Element()
	var candidates []*semantics.Value
	for _, member := range group {
		candidates = append(candidates, member.candidates...)
	}
	literal := expressions.NewLiteralExpression(semantics.NewArray(semantics.NewArrayType(element, false), candidates))
	ctx := anchor.Context()
	handle, err := ctx.LookupBuiltInFunction(fu.BuiltInArrayContainsAny, []*semantics.Type{input.Type(), literal.Type()})
	if err != nil {
		var failure *fc.CatalogError
		if errors.As(err, &failure) && failure.Category() == fc.UnsupportedLookup {
			return nil, nil
		}
		return nil, err
	}
	call, err := expressions.NewCallExpression(ctx, handle, []expressions.Expression{input, literal})
	if err != nil {
		return nil, err
	}
	for _, member := range group {
		if !call.Type().Equal(member.call.Type()) {
			return nil, nil
		}
	}
	return expressions.NewLogicalExpression(expressions.Not, []expressions.Expression{call}), nil
}
