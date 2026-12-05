package declarations

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Verify syntax construction owns slices, shares the base and defers type-specific validation.
func TestParameterizedTypeSignature(t *testing.T) {
	base := semantics.NewVarCharType(nil, false)
	parameters := []TypeSignatureParameter{VariableParameter("n")}
	signature := NewParameterizedTypeSignature(base, parameters, true)
	parameters[0] = LiteralParameter(32)
	require.Equal(t, ParameterizedSignatureKind, signature.Kind())
	require.Same(t, base, signature.Base())
	require.True(t, signature.Nullability())
	view := signature.Parameters()
	require.Equal(t, "n", view[0].Variable())
	view[0] = UnboundedParameter()
	require.Equal(t, "n", signature.Parameters()[0].Variable())
	// Multiple parameters and non-VarChar bases remain syntax until resolution.
	generic := NewParameterizedTypeSignature(semantics.Int64Type, []TypeSignatureParameter{LiteralParameter(2), VariableParameter("p")}, false)
	require.Len(t, generic.Parameters(), 2)
	require.Same(t, semantics.Int64Type, generic.Base())
	require.False(t, generic.Nullability())
	require.Empty(t, NewParameterizedTypeSignature(base, nil, false).Parameters())
}

// Verify finite and unbounded arguments retain their representation without eager normalization.
func TestLiteralParameters(t *testing.T) {
	base := semantics.NewVarCharType(nil, false)
	for _, number := range []uint64{0, 32, ^uint64(0)} {
		parameter := LiteralParameter(number)
		signature := NewParameterizedTypeSignature(base, []TypeSignatureParameter{parameter}, false)
		require.Equal(t, ParameterizedSignatureKind, signature.Kind())
		require.Equal(t, LiteralParameterKind, signature.Parameters()[0].Kind())
		require.Equal(t, number, signature.Parameters()[0].Literal())
	}
	signature := NewParameterizedTypeSignature(base, []TypeSignatureParameter{UnboundedParameter()}, true)
	require.Equal(t, UnboundedParameterKind, signature.Parameters()[0].Kind())
	fixed := NewConcreteTypeSignature(semantics.BoolTypeNullable)
	require.Equal(t, ConcreteSignatureKind, fixed.Kind())
	require.Same(t, semantics.BoolTypeNullable, fixed.Type())
	require.True(t, fixed.Nullability())
}

// Verify nested and named parameters represent array<varchar(n)> and named struct fields.
func TestNestedTypeParameters(t *testing.T) {
	textBase := semantics.NewVarCharType(nil, false)
	text := NewParameterizedTypeSignature(textBase, []TypeSignatureParameter{VariableParameter("n")}, true)
	arrayBase := semantics.NewArrayType(textBase, false)
	array := NewParameterizedTypeSignature(arrayBase, []TypeSignatureParameter{TypeParameter(text)}, false)
	require.Equal(t, TypeParameterKind, array.Parameters()[0].Kind())
	require.Same(t, text, array.Parameters()[0].Type())
	structure := NewParameterizedTypeSignature(semantics.NewStructType(nil, false), []TypeSignatureParameter{NamedTypeParameter("items", array)}, true)
	field := structure.Parameters()[0]
	require.Equal(t, NamedTypeParameterKind, field.Kind())
	require.Equal(t, "items", field.Name())
	require.Same(t, array, field.Type())
	require.Equal(t, "n", field.Type().Parameters()[0].Type().Parameters()[0].Variable())
}

// Verify debug assertions enforce object validity and active-alternative access, not type grammar.
func TestTypeSignatureAssertions(t *testing.T) {
	if !assertions.Enabled {
		t.Skip("requires debug assertions")
	}
	for _, invalid := range []func(){
		func() { VariableParameter("") },
		func() { NewConcreteTypeSignature(nil) },
		func() { NewParameterizedTypeSignature(nil, nil, false) },
		func() { NewParameterizedTypeSignature(semantics.BoolType, []TypeSignatureParameter{{}}, false) },
		func() { TypeParameter(nil) },
		func() { TypeParameter(&TypeSignature{}) },
		func() { NamedTypeParameter("", NewConcreteTypeSignature(semantics.BoolType)) },
	} {
		require.Panics(t, invalid)
	}
	concrete := NewConcreteTypeSignature(semantics.BoolType)
	symbolic := NewParameterizedTypeSignature(semantics.NewVarCharType(nil, false), []TypeSignatureParameter{VariableParameter("n")}, false)
	for _, invalid := range []func(){
		func() { concrete.Base() }, func() { concrete.Parameters() }, func() { symbolic.Type() },
		func() { UnboundedParameter().Literal() }, func() { LiteralParameter(0).Variable() },
		func() { LiteralParameter(0).Type() }, func() { TypeParameter(concrete).Name() },
	} {
		require.Panics(t, invalid)
	}
}
