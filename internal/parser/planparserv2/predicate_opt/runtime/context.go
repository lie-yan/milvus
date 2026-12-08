package runtime

import (
	"sync"

	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
)

var sharedFunctionContext = sync.OnceValue(func() *functioncontext.FunctionContext {
	catalog := functioncontext.NewFunctionCatalog(append(ScalarComparisonDeclarations(), ScalarArithmeticDeclarations()...))
	return functioncontext.NewFunctionContext(catalog, nil)
})

// SharedFunctionContext returns a lazily initialized, concurrent-safe context without evaluators.
func SharedFunctionContext() *functioncontext.FunctionContext {
	return sharedFunctionContext()
}
