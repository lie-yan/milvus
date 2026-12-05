package expressions

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Builds a comparison with strict NULL propagation and no evaluator, independent of native lowering.
func callTestCatalog() *context.FunctionCatalog {
	metadata := functions.NewFunctionMetadata(
		functions.NewFunctionSignature([]*semantics.Type{semantics.Int64Type, semantics.Int64Type}, semantics.BoolType),
		"equal", utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Some(functionutils.Equal),
		[]functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull},
	)
	declaration := functions.DeclarationFromMetadata(functionutils.NewFunctionName("test", "equal"), metadata)
	return context.NewFunctionCatalog([]declarations.FunctionDeclaration{declaration})
}

// Verify effective typing, operand ownership, identity and successful rebuilding without an evaluator or carrier.
func TestCallExpression(t *testing.T) {
	catalog := callTestCatalog()
	ctx := context.NewFunctionContext(catalog, nil)
	handle, err := ctx.ComparisonFunction(functionutils.Equal, semantics.Int64TypeNullable, semantics.Int64Type)
	require.NoError(t, err)
	left, err := NewLiteralExpression(semantics.NewInteger(semantics.Int64TypeNullable, 18))
	require.NoError(t, err)
	right, err := NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 21))
	require.NoError(t, err)
	args := []Expression{left, right}
	call, err := NewCallExpression(ctx, handle, args)
	require.NoError(t, err)
	require.Same(t, ctx, call.Context())
	require.Same(t, handle, call.Handle())
	require.Equal(t, CallKind, call.Kind())
	require.True(t, call.Type().Equal(semantics.BoolTypeNullable))
	require.False(t, handle.Signature().ResultType().Nullable())
	args[0] = right
	call.Children()[0] = right
	require.Same(t, left, call.ChildAt(0))
	require.Equal(t, 2, call.ChildCount())
	unchanged, err := call.WithChildren(call.Children())
	require.NoError(t, err)
	require.Same(t, call, unchanged)
	same, err := NewCallExpression(ctx, handle, call.Children())
	require.NoError(t, err)
	// Native storage does not participate in semantic call identity.
	same.expr = &planpb.Expr{}
	require.True(t, call.Equal(same))
	otherContext, err := NewCallExpression(context.NewFunctionContext(catalog, nil), handle, call.Children())
	require.NoError(t, err)
	require.False(t, call.Equal(otherContext))
	replaced, err := call.WithChildren([]Expression{left, left})
	require.NoError(t, err)
	require.True(t, replaced.Type().Equal(call.Type()))
	require.Same(t, handle, replaced.(*CallExpression).Handle())
	require.False(t, call.Equal(replaced))
	require.Same(t, right, call.ChildAt(1))
	require.Contains(t, call.String(), "test.equal")
	exported, err := call.ToExpr()
	require.Nil(t, exported)
	var failure *ExpressionError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, UnsupportedExpression, failure.Category())
}

// Verify ownership and binding errors survive, and replacements cannot change arity or effective result Type.
func TestCallBindingFailures(t *testing.T) {
	ctx := context.NewFunctionContext(callTestCatalog(), nil)
	handle, err := ctx.ComparisonFunction(functionutils.Equal, semantics.Int64Type, semantics.Int64Type)
	require.NoError(t, err)
	integer, err := NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1))
	require.NoError(t, err)
	nullable, err := NewLiteralExpression(semantics.NewInteger(semantics.Int64TypeNullable, 1))
	require.NoError(t, err)
	boolean, err := NewLiteralExpression(semantics.NewBool(semantics.BoolType, true))
	require.NoError(t, err)
	call, err := NewCallExpression(ctx, handle, []Expression{integer, integer})
	require.NoError(t, err)
	for _, args := range [][]Expression{{integer}, {nullable, integer}} {
		replacement, err := call.WithChildren(args)
		require.Nil(t, replacement)
		var failure *ExpressionError
		require.ErrorAs(t, err, &failure)
		require.Equal(t, IncompatibleChildren, failure.Category())
	}
	_, err = call.WithChildren([]Expression{boolean, integer})
	var binding *functions.FunctionBindingError
	require.ErrorAs(t, err, &binding)
	require.True(t, binding.Unsupported())
	_, err = NewCallExpression(ctx, handle, nil)
	require.ErrorAs(t, err, &binding)
	foreign := context.NewFunctionContext(callTestCatalog(), nil)
	_, err = NewCallExpression(foreign, handle, call.Children())
	var ownership *context.CatalogError
	require.ErrorAs(t, err, &ownership)
	require.Equal(t, context.IncompatibleHandle, ownership.Category())
}
