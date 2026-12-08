package function_admission

import (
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

// Checks scalar comparison admission between two domains without execution, preserving catalog outcomes.
// Callers that cannot tolerate a catalog error treat any error as a refusal.
func CheckComparisonAdmission(context *fc.FunctionContext, operator fu.OperatorType, left, right *semantics.Type) (bool, error) {
	if !functions.IsScalarComparisonDomain(operator, left, right) {
		return false, nil
	}
	handle, err := context.ComparisonFunction(operator, left, right)
	if err != nil {
		return false, err
	}
	metadata, err := context.Metadata(handle)
	if err != nil {
		return false, err
	}
	if resolved, ok := functions.RecognizeScalarComparison(metadata, left, right); !ok || resolved != operator {
		return false, nil
	}
	return true, nil
}
