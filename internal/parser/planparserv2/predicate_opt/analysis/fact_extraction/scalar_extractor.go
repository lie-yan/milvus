// Package fact_extraction derives exact predicate facts from expression trees.
package fact_extraction

import (
	"math"

	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/facts"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/input_value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/internal/function_admission"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
	finite "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/equatable_value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
)

// Derives exact single-reference summaries under the fixed scalar semantics. The caller supplies the same equality context used for IN evaluation; comparison calls retain their own contexts.
type ScalarExtractor struct {
	// Shared equality context used for IN admission.
	functionContext *fc.FunctionContext
	// Attempt-local comparison-admission memo shared with the owning scoped rewriter.
	comparisons *ComparisonAdmission
	// Results memoized by immutable expression identity, valid for this extractor's lifetime.
	memo map[expressions.Expression]AnalysisResult
}

// Shares the stable equality context used for IN evaluation and owns the attempt-local
// comparison-admission memo that the scoped rewriter reads back for its admission checks.
func NewScalarExtractor(functionContext *fc.FunctionContext) *ScalarExtractor {
	assertions.True(functionContext != nil, "expected a constructed function context")
	return &ScalarExtractor{
		functionContext: functionContext,
		comparisons:     &ComparisonAdmission{},
		memo:            make(map[expressions.Expression]AnalysisResult),
	}
}

// ComparisonAdmission returns the extractor's attempt-local comparison-admission memo.
func (e *ScalarExtractor) ComparisonAdmission() *ComparisonAdmission {
	return e.comparisons
}

// Extracts admitted comparison, IN and logical forms from trusted immutable expressions without evaluation.
// Unsupported forms retain their source; constructed Boolean inputs are required.
func (e *ScalarExtractor) Extract(predicate expressions.Expression) AnalysisResult {
	assertions.True(e != nil && e.functionContext != nil, "expected a constructed scalar extractor")
	assertions.True(predicate != nil, "expected a constructed predicate")
	assertions.True(predicate.Type().Kind() == schemapb.DataType_Bool, "expected a Boolean predicate")
	if result, present := e.memo[predicate]; present {
		return result
	}
	var result AnalysisResult
	switch node := predicate.(type) {
	case *expressions.CallExpression:
		result = e.extractCall(node)
	case *expressions.SpecialFormExpression:
		result = e.extractSpecialForm(node)
	case *expressions.LogicalExpression:
		result = e.extractLogical(node)
	default:
		result = NewUnsupportedAnalysisResult(predicate, "predicate form is not supported")
	}
	e.memo[predicate] = result
	return result
}

// Dispatches admitted calls to their semantic extraction handler. Comparisons are currently the only supported call family.
func (e *ScalarExtractor) extractCall(call *expressions.CallExpression) AnalysisResult {
	operator, present := function_admission.CheckComparison(call)
	if !present {
		return NewUnsupportedAnalysisResult(call, "comparison contract is not supported")
	}
	return e.extractComparison(call, operator)
}

// Dispatches special forms to their extraction handlers.
func (e *ScalarExtractor) extractSpecialForm(node *expressions.SpecialFormExpression) AnalysisResult {
	switch node.Form() {
	case expressions.In:
		return e.extractMembership(node)
	default:
		return NewUnsupportedAnalysisResult(node, "special form is not supported")
	}
}

// Summarizes admitted reference/literal comparisons in either argument order, reversing ordered operators when the literal is on the left. Equality uses finite inclusion/exclusion sets; ordering uses a range set.
func (e *ScalarExtractor) extractComparison(call *expressions.CallExpression, operator fu.OperatorType) AnalysisResult {
	operand, ok := call.ChildAt(0).(*expressions.ReferenceExpression)
	candidate := call.ChildAt(1)
	if !ok {
		operand, ok = call.ChildAt(1).(*expressions.ReferenceExpression)
		candidate = call.ChildAt(0)
		operator = reverseComparison(operator)
	}
	if !ok {
		return NewUnsupportedAnalysisResult(call, "comparison requires a reference and literal")
	}
	literal, present := nonNullCandidate(candidate)
	if !present {
		return NewUnsupportedAnalysisResult(call, "candidate must be a non-null literal with non-null Type")
	}
	// Ordered comparisons describe a range of matching non-null values.
	if operator != fu.Equal && operator != fu.NotEqual {
		set := orderedComparisonSet(operand.Type(), operator, literal)
		return NewExactAnalysisResult(comparisonSummary(operand, set, call))
	}
	// Equality includes the matching values; inequality excludes them from the non-null universe.
	entries := equalityEntriesInPlace([]*semantics.Value{literal})
	var set value_set.ValueSet
	var err error
	if operator == fu.Equal {
		set, err = finite.NewEquatableValueSet(operand.Type(), entries)
	} else {
		set, err = finite.NewExcludedEquatableValueSet(operand.Type(), entries)
	}
	assertions.True(err == nil, "admitted inputs must construct valid outcome regions")
	return NewExactAnalysisResult(comparisonSummary(operand, set, call))
}

// Summarizes reference IN a nonempty list of admitted literals after checking equality through the configured function context. Its inclusion set deduplicates matches and omits NaN, while the summary preserves the source predicate and its null-input outcome.
func (e *ScalarExtractor) extractMembership(node *expressions.SpecialFormExpression) AnalysisResult {
	count := node.ChildCount()
	if count < 2 {
		return NewUnsupportedAnalysisResult(node, "IN requires nonempty candidates")
	}
	operand, ok := node.ChildAt(0).(*expressions.ReferenceExpression)
	if !ok {
		return NewUnsupportedAnalysisResult(node, "IN requires a reference target")
	}
	candidates := make([]*semantics.Value, count-1)
	for i := 1; i < count; i++ {
		value, present := nonNullCandidate(node.ChildAt(i))
		if !present {
			return NewUnsupportedAnalysisResult(node, "candidate must be a non-null literal with non-null Type")
		}
		candidates[i-1] = value
	}
	// SpecialFormExpression construction establishes equal candidate Types
	// apart from outer nullability; admission above requires all to be NonNull.
	admitted, err := e.membershipEquality(operand.Type(), candidates[0].Type())
	if err != nil {
		var lookup *fc.CatalogError
		assertions.True(errors.As(err, &lookup) && lookup.Unsupported(), "constructed equality lookup must only fail through refusal or ambiguity")
		return NewUnsupportedAnalysisResult(node, "membership equality is not supported")
	}
	if !admitted {
		return NewUnsupportedAnalysisResult(node, "membership equality is not supported")
	}
	set, err := finite.NewEquatableValueSet(operand.Type(), equalityEntriesInPlace(candidates))
	assertions.True(err == nil, "admitted inputs must construct valid outcome regions")
	return NewExactAnalysisResult(comparisonSummary(operand, set, node))
}

// membershipEquality routes equality admission through the attempt-local cache.
func (e *ScalarExtractor) membershipEquality(left, right *semantics.Type) (bool, error) {
	return e.comparisons.Check(e.functionContext, fu.Equal, left, right)
}

// Returns a literal's shared Value only when both its payload and declared Type are non-null; other candidates are unsupported without being folded or evaluated first.
func nonNullCandidate(expression expressions.Expression) (*semantics.Value, bool) {
	literal, ok := expression.(*expressions.LiteralExpression)
	if !ok || literal.Type().Nullable() || literal.Value().IsNull() {
		return nil, false
	}
	return literal.Value(), true
}

// Removes NaN because provider equality never matches it; mathematical set identity alone would incorrectly include NaN as a true input. The caller must own the candidate slice; compaction changes its entries.
func equalityEntriesInPlace(candidates []*semantics.Value) []*semantics.Value {
	entries := candidates[:0]
	for _, candidate := range candidates {
		if _, floating := candidate.Type().FloatWidth(); floating && math.IsNaN(candidate.Float()) {
			continue
		}
		entries = append(entries, candidate)
	}
	return entries
}

// Builds parallel outcomes for admitted null-propagating atoms. Non-null inputs never yield NULL; nullable operand NULL inputs always do.
func comparisonSummary(operand *expressions.ReferenceExpression, set value_set.ValueSet, source expressions.Expression) *facts.PredicateSummary {
	trueSet, err := input_value_set.NewInputValueSet(operand.Type(), set, false)
	assertions.True(err == nil, "admitted inputs must construct valid outcome regions")
	// The NULL-outcome region has no non-null members; construct the empty
	// region directly instead of differencing set with itself.
	empty, err := finite.NewEquatableValueSet(operand.Type(), nil)
	assertions.True(err == nil, "admitted scalar domains must construct an empty region")
	nullSet, err := input_value_set.NewInputValueSet(operand.Type(), empty, operand.Type().Nullable())
	assertions.True(err == nil, "admitted inputs must construct valid outcome regions")
	return facts.NewPredicateSummary(operand, trueSet, nullSet, source)
}
