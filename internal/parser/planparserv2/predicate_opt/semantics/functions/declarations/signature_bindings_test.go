package declarations

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/stretchr/testify/require"
	"testing"
)

// Verify exact bounds, repeated-variable conflicts and isolation from other calls and caller slices.
func TestBindTypeSignatures(t *testing.T) {
	n := textSignature("n")
	bound := uint64(32)
	text := semantics.NewVarCharType(&bound, true)
	signatures, actual := []*TypeSignature{n, n}, []*semantics.Type{text, text}
	bindings, ok := BindTypeSignatures(signatures, actual)
	require.True(t, ok)
	signatures[0] = textSignature("changed")
	actual[0] = semantics.BoolType
	resolved, err := bindings.Resolve(n)
	require.NoError(t, err)
	require.True(t, resolved.Equal(text.WithNullability(false)))
	require.True(t, text.Nullable())
	otherBound := uint64(64)
	for _, other := range []*semantics.Type{semantics.NewVarCharType(&otherBound, false), semantics.NewVarCharType(nil, false), semantics.BoolType} {
		partial, ok := BindTypeSignatures([]*TypeSignature{n, n}, []*semantics.Type{text, other})
		require.False(t, ok)
		require.Nil(t, partial)
	}
	for _, limit := range []*uint64{new(uint64), &otherBound, nil} {
		typ := semantics.NewVarCharType(limit, false)
		independent, ok := BindTypeSignatures([]*TypeSignature{n}, []*semantics.Type{typ})
		require.True(t, ok)
		got, err := independent.Resolve(n)
		require.NoError(t, err)
		require.True(t, got.Equal(typ))
	}
	again, err := bindings.Resolve(n)
	require.NoError(t, err)
	require.True(t, again.Equal(resolved))
	failed, ok := BindTypeSignatures([]*TypeSignature{n}, nil)
	require.False(t, ok)
	require.Nil(t, failed)
}

// Verify recursive binding preserves exact nested nullability, field names and shared variables.
func TestBindNestedSignatures(t *testing.T) {
	base := semantics.NewVarCharType(nil, false)
	n := NewParameterizedTypeSignature(base, []TypeSignatureParameter{VariableParameter("n")}, true)
	array := NewParameterizedTypeSignature(semantics.NewArrayType(base, false), []TypeSignatureParameter{TypeParameter(n)}, false)
	record := NewParameterizedTypeSignature(semantics.NewStructType(nil, false), []TypeSignatureParameter{NamedTypeParameter("items", array), NamedTypeParameter("name", n)}, false)
	limit := uint64(12)
	text := semantics.NewVarCharType(&limit, true)
	actual := semantics.NewStructType([]semantics.StructField{{Name: "items", Type: semantics.NewArrayType(text, false)}, {Name: "name", Type: text}}, true)
	bindings, ok := BindTypeSignatures([]*TypeSignature{record}, []*semantics.Type{actual})
	require.True(t, ok)
	resolved, err := bindings.Resolve(record)
	require.NoError(t, err)
	require.True(t, resolved.Equal(actual.WithNullability(false)))
	fields := actual.Fields()
	for _, change := range []func([]semantics.StructField){
		func(f []semantics.StructField) { f[0].Name = "other" },
		func(f []semantics.StructField) { f[0], f[1] = f[1], f[0] },
		func(f []semantics.StructField) { f[0].Type = f[0].Type.WithNullability(true) },
		func(f []semantics.StructField) {
			f[0].Type = semantics.NewArrayType(text.WithNullability(false), false)
		},
		func(f []semantics.StructField) {
			other := uint64(13)
			f[1].Type = semantics.NewVarCharType(&other, true)
		},
	} {
		changed := append([]semantics.StructField(nil), fields...)
		change(changed)
		failed, ok := BindTypeSignatures([]*TypeSignature{record}, []*semantics.Type{semantics.NewStructType(changed, false)})
		require.False(t, ok)
		require.Nil(t, failed)
	}
	// Fixed nested domains also retain nullability, unlike the argument root.
	fixedArray := NewParameterizedTypeSignature(semantics.NewArrayType(base, false), []TypeSignatureParameter{TypeParameter(NewConcreteTypeSignature(text))}, false)
	_, ok = BindTypeSignatures([]*TypeSignature{fixedArray}, []*semantics.Type{semantics.NewArrayType(text.WithNullability(false), false)})
	require.False(t, ok)
}
