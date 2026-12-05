package functions

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Verify conversion preserves identity and implementation semantics while isolating mutable policies.
func TestDeclarationFromMetadata(t *testing.T) {
	name := functionutils.FunctionName{Namespace: "milvus.scalar.v1", Name: "equal"}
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
