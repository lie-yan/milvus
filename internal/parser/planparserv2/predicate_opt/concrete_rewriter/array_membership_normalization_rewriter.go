package concrete_rewriter

import (
	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Replaces singleton literal contains-any with contains, preserving input evaluation and complete Types.
// Registered membership functions must supply matching, stable, effect-free and successful semantics.
type ArrayMembershipNormalizationRewriter struct {
	rewriter.BaseExpressionRewriter[struct{}]
}

var _ rewriter.ExpressionRewriter[struct{}] = (*ArrayMembershipNormalizationRewriter)(nil)

// Creates a stateless rule; each call supplies its own lookup context.
func NewArrayMembershipNormalizationRewriter() *ArrayMembershipNormalizationRewriter {
	return &ArrayMembershipNormalizationRewriter{}
}

// Rewrites children once and retains the rebuilt call when normalization is inapplicable.
func (r *ArrayMembershipNormalizationRewriter) RewriteCall(node *expressions.CallExpression, context struct{}, tree *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	rebuilt, err := tree.DefaultRewrite(node, context)
	if err != nil {
		return utils.Optional[expressions.Expression]{}, err
	}
	result, err := normalizeSingletonMembership(rebuilt.(*expressions.CallExpression))
	if err != nil {
		return utils.Optional[expressions.Expression]{}, err
	}
	return utils.Some(result), nil
}

// Inspects literal shape before querying the source and replacement invocation contracts.
func normalizeSingletonMembership(call *expressions.CallExpression) (expressions.Expression, error) {
	if call.ChildCount() != 2 {
		return call, nil
	}
	input := call.ChildAt(0)
	element, array := input.Type().Element()
	if !array || element.Nullable() {
		return call, nil
	}
	literal, ok := call.ChildAt(1).(*expressions.LiteralExpression)
	if !ok || literal.Type().Nullable() {
		return call, nil
	}
	candidateElement, array := literal.Type().Element()
	if !array || !candidateElement.Equal(element) || literal.Value().ElementCount() != 1 {
		return call, nil
	}
	ctx := call.Context()
	source, err := ctx.Metadata(call.Handle())
	if err != nil {
		return nil, err
	}
	if !membershipMetadataSupported(source, functionutils.BuiltInArrayContainsAny) {
		return call, nil
	}
	handle, err := ctx.LookupBuiltInFunction(functionutils.BuiltInArrayContains, []*semantics.Type{input.Type(), element})
	if err != nil {
		// Only an explicit catalog miss is benign; ambiguity and contract failures propagate.
		var failure *functioncontext.CatalogError
		if errors.As(err, &failure) && failure.Category() == functioncontext.UnsupportedLookup {
			return call, nil
		}
		return nil, err
	}
	target, err := ctx.Metadata(handle)
	if err != nil {
		return nil, err
	}
	if !membershipMetadataSupported(target, functionutils.BuiltInArrayContains) {
		return call, nil
	}
	// The sole element has the same provenance as its containing literal.
	value := literal.Value().ElementAt(0)
	var candidate *expressions.LiteralExpression
	if name := literal.TemplateVariableName(); name != "" {
		candidate = expressions.NewTemplateLiteralExpression(value, name)
	} else {
		candidate = expressions.NewLiteralExpression(value)
	}
	replacement, err := expressions.NewCallExpression(ctx, handle, []expressions.Expression{input, candidate})
	if err != nil {
		return nil, err
	}
	if !replacement.Type().Equal(call.Type()) {
		return call, nil
	}
	return replacement, nil
}

// Recognizes the generic nonnullable-element membership family independently of concrete element semantics.
func membershipMetadataSupported(metadata *functions.FunctionMetadata, name functionutils.BuiltInFunctionName) bool {
	actual, present := metadata.BuiltInName().Get()
	if !present || actual != name {
		return false
	}
	if _, present := metadata.Operator().Get(); present {
		return false
	}
	signature := metadata.Signature()
	if signature.ArgumentCount() != 2 || !signature.ResultType().Equal(semantics.BoolType) {
		return false
	}
	input := signature.ArgumentTypeAt(0)
	element, array := input.Element()
	if !array || input.Nullable() || element.Nullable() ||
		metadata.NullPolicyAt(0) != functionutils.PropagateNull || metadata.NullPolicyAt(1) != functionutils.NullPolicyUnspecified {
		return false
	}
	if name == functionutils.BuiltInArrayContains {
		return signature.ArgumentTypeAt(1).Equal(element)
	}
	return name == functionutils.BuiltInArrayContainsAny && signature.ArgumentTypeAt(1).Equal(input)
}
