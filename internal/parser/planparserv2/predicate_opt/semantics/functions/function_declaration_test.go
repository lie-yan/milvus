package functions

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Verify conversion preserves identity and implementation semantics while isolating mutable policies.
func TestDeclarationFromMetadata(t *testing.T) {
	name := functionutils.NewFunctionName("milvus.scalar.v1", "equal")
	signature := NewFunctionSignature([]*semantics.Type{semantics.Int64Type, semantics.Int64Type}, semantics.BoolType)
	metadata := NewFunctionMetadata(signature, "integer equality", utils.Some(functionutils.BuiltInInt64Equal), utils.Some(functionutils.Equal), []functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull})
	declaration := DeclarationFromMetadata(name, metadata)
	require.Equal(t, name, declaration.Name)
	require.Equal(t, metadata.DisplayName(), declaration.DisplayName)
	require.Equal(t, metadata.BuiltInName(), declaration.BuiltInName)
	require.Equal(t, metadata.Operator(), declaration.Operator)
	require.Equal(t, metadata.NullPolicies(), declaration.NullPolicies)
	require.Equal(t, signature.ArgumentCount(), declaration.Signature.ArgumentCount())
	for i, typ := range signature.ArgumentTypes() {
		require.Same(t, typ, declaration.Signature.ArgumentAt(i).Type())
	}
	require.Same(t, signature.ResultType(), declaration.Signature.Result().Type())
	declaration.NullPolicies[0] = functionutils.NullPolicyUnspecified
	require.Equal(t, functionutils.PropagateNull, metadata.NullPolicyAt(0))
}

// Verify invalid declaration semantics assert at construction in debug builds.
func TestFunctionDeclarationAssertions(t *testing.T) {
	if !assertions.Enabled {
		t.Skip("requires debug assertions")
	}
	for _, mutate := range []func(*FunctionDeclaration){
		func(d *FunctionDeclaration) { d.Signature = nil },
		func(d *FunctionDeclaration) { d.NullPolicies = nil },
		func(d *FunctionDeclaration) { d.NullPolicies[0] = functionutils.PassNull },
		func(d *FunctionDeclaration) { d.BuiltInName = utils.Some(functionutils.BuiltInFunctionName("")) },
		func(d *FunctionDeclaration) { d.Operator = utils.Some(functionutils.OperatorType(0)) },
		func(d *FunctionDeclaration) { d.Operator = utils.Some(functionutils.Negate) },
	} {
		invalid := NewFunctionDeclaration(functionutils.NewFunctionName("test", "equal"), DeclarationFromSignature(NewFunctionSignature([]*semantics.Type{semantics.Int64Type, semantics.Int64Type}, semantics.BoolType)), "", utils.Some(functionutils.BuiltInInt64Equal), utils.Some(functionutils.Equal), []functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull})
		mutate(&invalid)
		require.Panics(t, func() {
			NewFunctionDeclaration(invalid.Name, invalid.Signature, invalid.DisplayName, invalid.BuiltInName, invalid.Operator, invalid.NullPolicies)
		})
	}
}
