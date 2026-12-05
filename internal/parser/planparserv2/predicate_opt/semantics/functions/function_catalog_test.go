package functions

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

func catalogDeclaration(variable string) FunctionDeclaration {
	text := declarations.NewParameterizedTypeSignature(semantics.NewVarCharType(nil, false), []declarations.TypeSignatureParameter{declarations.VariableParameter(variable)}, false)
	return NewFunctionDeclaration(
		functionutils.NewFunctionName("test", "equal"),
		declarations.NewDeclarationSignature([]*declarations.TypeSignature{text, text}, declarations.NewConcreteTypeSignature(semantics.BoolType)),
		"first",
		utils.Some(functionutils.BuiltInFunctionName("text_equal")),
		utils.Some(functionutils.Equal),
		[]functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull},
	)
}

// Verify canonical registration order, alpha-equivalent deduplication and independent input ownership.
func TestFunctionCatalogConstruction(t *testing.T) {
	first := catalogDeclaration("n")
	duplicate := catalogDeclaration("m")
	duplicate.DisplayName = "duplicate"
	other := catalogDeclaration("p")
	other.Name = functionutils.NewFunctionName("test", "other")
	plain := DeclarationFromMetadata(functionutils.NewFunctionName("test", "constant"), NewFunctionMetadata(NewFunctionSignature(nil, semantics.BoolType), "", utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Optional[functionutils.OperatorType]{}, nil))
	definitions := []FunctionDeclaration{first, duplicate, other, plain}
	catalog := NewFunctionCatalog(definitions)
	require.Len(t, catalog.entries, 3)
	require.Equal(t, []int{0}, catalog.byName[first.Name])
	require.Equal(t, []int{1}, catalog.byName[other.Name])
	require.Equal(t, []int{2}, catalog.byName[plain.Name])
	require.Equal(t, []int{0, 1}, catalog.byBuiltIn["text_equal"])
	require.Equal(t, []int{0, 1}, catalog.byOperator[functionutils.Equal])
	require.Len(t, catalog.byBuiltIn, 1)
	require.Len(t, catalog.byOperator, 1)
	require.Same(t, first.Signature, catalog.entries[0].Signature)
	require.Equal(t, "first", catalog.entries[0].DisplayName)
	definitions[0].Name.Name = "changed"
	first.NullPolicies[0] = functionutils.NullPolicyUnspecified
	require.Equal(t, "equal", catalog.entries[0].Name.Name)
	require.Equal(t, functionutils.PropagateNull, catalog.entries[0].NullPolicies[0])
	empty := NewFunctionCatalog(nil)
	require.Empty(t, empty.entries)
	require.NotNil(t, empty.byName)
	require.NotNil(t, empty.byBuiltIn)
	require.NotNil(t, empty.byOperator)
}

// Verify conflicting duplicates assert only in debug builds.
func TestFunctionCatalogAssertions(t *testing.T) {
	if !assertions.Enabled {
		t.Skip("requires debug assertions")
	}
	for _, mutate := range []func(*FunctionDeclaration){
		func(d *FunctionDeclaration) { d.NullPolicies[0] = functionutils.NullPolicyUnspecified },
		func(d *FunctionDeclaration) { d.BuiltInName = utils.Some(functionutils.BuiltInFunctionName("other")) },
		func(d *FunctionDeclaration) { d.Operator = utils.Some(functionutils.NotEqual) },
	} {
		first, conflict := catalogDeclaration("n"), catalogDeclaration("m")
		mutate(&conflict)
		require.Panics(t, func() { NewFunctionCatalog([]FunctionDeclaration{first, conflict}) })
	}
}
