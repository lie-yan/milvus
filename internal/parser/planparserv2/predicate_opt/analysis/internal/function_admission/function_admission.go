package function_admission

import (
	"errors"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
)

// Inspects the call's retained context without resolving a replacement or executing arguments.
func CheckComparison(call *expressions.CallExpression) (fu.OperatorType, bool) {
	metadata, err := call.Context().Metadata(call.Handle())
	assertions.True(err == nil, "constructed call must retain a valid context and handle")
	if call.ChildCount() == 2 {
		if operator, ok := functions.RecognizeScalarComparison(metadata, call.ChildAt(0).Type(), call.ChildAt(1).Type()); ok {
			return operator, true
		}
	}
	return 0, false
}

// Reports whether IN equality resolves unambiguously to the admitted scalar contract.
func CheckMembershipEquality(context *fc.FunctionContext, left, right *semantics.Type) bool {
	if !functions.IsScalarComparisonDomain(fu.Equal, left, right) {
		return false
	}
	handle, err := context.ComparisonFunction(fu.Equal, left, right)
	if err != nil {
		var lookup *fc.CatalogError
		assertions.True(errors.As(err, &lookup) && lookup.Unsupported(), "constructed equality lookup must only fail through refusal or ambiguity")
		return false
	}
	metadata, err := context.Metadata(handle)
	assertions.True(err == nil, "resolved equality must retain a valid handle")
	if operator, ok := functions.RecognizeScalarComparison(metadata, left, right); !ok || operator != fu.Equal {
		return false
	}
	return true
}
