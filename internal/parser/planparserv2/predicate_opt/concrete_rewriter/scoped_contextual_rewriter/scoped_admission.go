package scoped_contextual_rewriter

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Admits a changed enclosing use independently of omission eligibility and child proof evidence.
// Unchanged siblings retain their positions even when their computations cannot be omitted.
func canChangeScopedChildren(context *fc.FunctionContext, source expressions.Expression, children []expressions.Expression) (bool, error) {
	assertions.True(context != nil && source != nil, "expected constructed admission inputs")
	if source.ChildCount() != len(children) {
		return false, rewriter.NewInvalidReplacementError(merr.WrapErrServiceInternalMsg("scoped rewrite: changed child count"))
	}
	changed := false
	for i, child := range children {
		assertions.True(child != nil, "expected a constructed replacement child")
		original := source.ChildAt(i)
		if !child.Type().Equal(original.Type()) {
			return false, rewriter.NewInvalidReplacementError(merr.WrapErrServiceInternalMsg("scoped rewrite: child %d Type changed", i))
		}
		changed = changed || child != original
	}
	if !changed {
		return true, nil
	}
	switch node := source.(type) {
	case *expressions.LogicalExpression:
		return true, nil
	case *expressions.CallExpression:
		metadata, err := node.Context().Metadata(node.Handle())
		if err != nil {
			return false, err
		}
		if node.ChildCount() != 2 {
			return false, nil
		}
		name, _ := metadata.BuiltInName().Get()
		if name == fu.BuiltInArrayContains || name == fu.BuiltInArrayContainsAny {
			// Preserve the builtin-first contract; equal per-position Types leave only the proposed literal shape to check.
			if !arrayCallSupported(metadata, node) {
				return false, nil
			}
			if name == fu.BuiltInArrayContainsAny {
				_, literal := children[1].(*expressions.LiteralExpression)
				return literal, nil
			}
			return true, nil
		}
		_, supported := functions.RecognizeScalarComparison(metadata, children[0].Type(), children[1].Type())
		return supported, nil
	case *expressions.SpecialFormExpression:
		if node.Form() != expressions.In || !scopedMembershipShape(node.Children()) || !scopedMembershipShape(children) {
			return false, nil
		}
		admitted := true
		for i := 1; i < len(children); i++ {
			left, right := children[0].Type(), children[i].Type()
			handle, err := context.ComparisonFunction(fu.Equal, left, right)
			if err != nil {
				return false, merr.Wrapf(err, "scoped rewrite: IN candidate %d equality", i-1)
			}
			metadata, err := context.Metadata(handle)
			if err != nil {
				return false, err
			}
			_, supported := functions.RecognizeScalarComparison(metadata, left, right)
			admitted = admitted && supported
		}
		return admitted, nil
	default:
		return false, nil
	}
}

// Requires a nonempty list of nonnullable literal candidates without evaluating the target.
func scopedMembershipShape(children []expressions.Expression) bool {
	if len(children) < 2 {
		return false
	}
	for _, child := range children[1:] {
		if _, literal := child.(*expressions.LiteralExpression); !literal || child.Type().Nullable() {
			return false
		}
	}
	return true
}

// Admits the selected Int64 array builtins on an already bound binary call.
func arrayCallSupported(metadata *functions.FunctionMetadata, call *expressions.CallExpression) bool {
	name, _ := metadata.BuiltInName().Get()
	// Membership classification takes precedence and excludes operator metadata.
	if _, present := metadata.Operator().Get(); present {
		return false
	}
	signature := metadata.Signature()
	first, second := signature.ArgumentTypeAt(0), signature.ArgumentTypeAt(1)
	element, array := first.Element()
	if !signature.ResultType().Equal(semantics.BoolType) || first.Nullable() || second.Nullable() ||
		!array || !element.Equal(semantics.Int64Type) ||
		metadata.NullPolicyAt(0) != fu.PropagateNull || metadata.NullPolicyAt(1) != fu.NullPolicyUnspecified ||
		call.ChildAt(1).Type().Nullable() {
		return false
	}
	if name == fu.BuiltInArrayContains {
		return second.Equal(semantics.Int64Type)
	}
	_, literal := call.ChildAt(1).(*expressions.LiteralExpression)
	return second.Equal(first) && literal
}
