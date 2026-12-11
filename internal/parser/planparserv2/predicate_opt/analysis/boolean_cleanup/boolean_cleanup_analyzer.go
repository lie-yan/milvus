package boolean_cleanup

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Checks whether computations can be omitted under Boolean identities.
// Assumes pure, stable, total admitted functions and successful reference bindings.
type BooleanCleanupAnalyzer struct {
	// Equality lookup service for IN eligibility; calls retain their own contexts.
	functionContext *functioncontext.FunctionContext
}

// Retains the equality context without evaluating expressions.
func NewBooleanCleanupAnalyzer(context *functioncontext.FunctionContext) *BooleanCleanupAnalyzer {
	assertions.True(context != nil, "expected a function context")
	return &BooleanCleanupAnalyzer{functionContext: context}
}

// Recognizes the conservative omission subset without evaluating expressions.
func (a *BooleanCleanupAnalyzer) CanOmit(node expressions.Expression) (bool, error) {
	switch node := node.(type) {
	case *expressions.LiteralExpression, *expressions.ReferenceExpression:
		return true, nil
	case *expressions.LogicalExpression:
		return a.canOmitChildren(node)
	case *expressions.CallExpression:
		metadata, err := node.Context().Metadata(node.Handle())
		if err != nil {
			return false, err
		}
		if !cleanupCallSupported(metadata, node) {
			return false, nil
		}
		return a.canOmitChildren(node)
	case *expressions.SpecialFormExpression:
		return a.canOmitMembership(node)
	default:
		return false, nil
	}
}

// Checks every occurrence so an ineligible sibling does not conceal a later metadata failure.
func (a *BooleanCleanupAnalyzer) canOmitChildren(node expressions.Expression) (bool, error) {
	admitted := true
	for i := 0; i < node.ChildCount(); i++ {
		eligible, err := a.CanOmit(node.ChildAt(i))
		if err != nil {
			return false, merr.Wrapf(err, "Boolean cleanup: child %d eligibility", i)
		}
		admitted = admitted && eligible
	}
	return admitted, nil
}

// Recognizes comparisons and the restricted Int64 array membership family on already bound calls.
func cleanupCallSupported(metadata *functions.FunctionMetadata, call *expressions.CallExpression) bool {
	if call.ChildCount() != 2 {
		return false
	}
	name, _ := metadata.BuiltInName().Get()
	if name != functionutils.BuiltInArrayContains && name != functionutils.BuiltInArrayContainsAny {
		return cleanupComparisonSupported(metadata, call.ChildAt(0).Type(), call.ChildAt(1).Type())
	}
	// Membership classification takes precedence and excludes operator metadata.
	if _, present := metadata.Operator().Get(); present {
		return false
	}
	signature := metadata.Signature()
	first, second := signature.ArgumentTypeAt(0), signature.ArgumentTypeAt(1)
	element, array := first.Element()
	if !signature.ResultType().Equal(semantics.BoolType) || first.Nullable() || second.Nullable() ||
		!array || !element.Equal(semantics.Int64Type) ||
		metadata.NullPolicyAt(0) != functionutils.PropagateNull || metadata.NullPolicyAt(1) != functionutils.NullPolicyUnspecified ||
		call.ChildAt(1).Type().Nullable() {
		return false
	}
	if name == functionutils.BuiltInArrayContains {
		return second.Equal(semantics.Int64Type)
	}
	_, literal := call.ChildAt(1).(*expressions.LiteralExpression)
	return second.Equal(first) && literal
}

// Requires matching scalar domains and the standard NULL-propagating comparison contract.
func cleanupComparisonSupported(metadata *functions.FunctionMetadata, left, right *semantics.Type) bool {
	operator, present := metadata.Operator().Get()
	if !present || !operator.IsComparisonOperator() || !left.EqualIgnoringOuterNullability(right) {
		return false
	}
	switch left.Kind() {
	case schemapb.DataType_Bool:
		if operator != functionutils.Equal && operator != functionutils.NotEqual {
			return false
		}
	case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64,
		schemapb.DataType_Float, schemapb.DataType_Double, schemapb.DataType_VarChar:
	default:
		return false
	}
	return metadata.Signature().ResultType().Equal(semantics.BoolType) &&
		metadata.NullPolicyAt(0) == functionutils.PropagateNull && metadata.NullPolicyAt(1) == functionutils.PropagateNull
}

// Admits the original candidate list before checking the target and required equality signatures.
func (a *BooleanCleanupAnalyzer) canOmitMembership(node *expressions.SpecialFormExpression) (bool, error) {
	if node.Form() != expressions.In || node.ChildCount() < 2 {
		return false, nil
	}
	for i := 1; i < node.ChildCount(); i++ {
		if _, literal := node.ChildAt(i).(*expressions.LiteralExpression); !literal || node.ChildAt(i).Type().Nullable() {
			return false, nil
		}
	}
	admitted, err := a.CanOmit(node.ChildAt(0))
	if err != nil {
		return false, err
	}
	left := node.ChildAt(0).Type()
	var previous *semantics.Type
	for i := 1; i < node.ChildCount(); i++ {
		right := node.ChildAt(i).Type()
		// The target and catalog are fixed; an identical signature has the same safety result.
		if previous != nil && previous.Equal(right) {
			continue
		}
		handle, err := a.functionContext.ComparisonFunction(functionutils.Equal, left, right)
		if err != nil {
			return false, merr.Wrapf(err, "Boolean cleanup: IN candidate %d equality", i-1)
		}
		metadata, err := a.functionContext.Metadata(handle)
		if err != nil {
			return false, err
		}
		// The concrete catalog owns operator identity and binding validation.
		admitted = cleanupComparisonSupported(metadata, left, right) && admitted
		previous = right
	}
	return admitted, nil
}
