package declarations

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/stretchr/testify/require"
	"testing"
)

// Verify concrete resolution covers finite extremes, unboundedness, empty composites and parameterless scalars.
func TestResolveTypes(t *testing.T) {
	bindings, ok := BindTypeSignatures(nil, nil)
	require.True(t, ok)
	base := semantics.NewVarCharType(nil, false)
	for _, number := range []uint64{0, 32, ^uint64(0)} {
		signature := NewParameterizedTypeSignature(base, []TypeSignatureParameter{LiteralParameter(number)}, true)
		typ, err := bindings.Resolve(signature)
		require.NoError(t, err)
		require.True(t, typ.Equal(semantics.NewVarCharType(&number, true)))
		_, ok := BindTypeSignatures([]*TypeSignature{signature}, []*semantics.Type{typ})
		require.True(t, ok)
		_, ok = BindTypeSignatures([]*TypeSignature{signature}, []*semantics.Type{semantics.NewVarCharType(nil, false)})
		require.False(t, ok)
	}
	unbounded := NewParameterizedTypeSignature(base, []TypeSignatureParameter{UnboundedParameter()}, false)
	typ, err := bindings.Resolve(unbounded)
	require.NoError(t, err)
	require.True(t, typ.Equal(base))
	_, ok = BindTypeSignatures([]*TypeSignature{unbounded}, []*semantics.Type{base})
	require.True(t, ok)
	for _, base := range []*semantics.Type{semantics.BoolType, semantics.Int64Type, semantics.Float32Type, semantics.NewStructType(nil, false)} {
		signature := NewParameterizedTypeSignature(base, nil, true)
		typ, err := bindings.Resolve(signature)
		require.NoError(t, err)
		require.True(t, typ.Equal(base.WithNullability(true)))
		_, ok := BindTypeSignatures([]*TypeSignature{signature}, []*semantics.Type{typ})
		require.True(t, ok)
	}
	fixed := NewConcreteTypeSignature(semantics.Int8TypeNullable)
	typ, err = bindings.Resolve(fixed)
	require.NoError(t, err)
	require.Same(t, semantics.Int8TypeNullable, typ)
}

// Verify unsupported grammars fail consistently in matching and resolution; missing variables retain a distinct cause.
func TestResolveFailures(t *testing.T) {
	bindings, _ := BindTypeSignatures(nil, nil)
	text := semantics.NewVarCharType(nil, false)
	fixed := NewConcreteTypeSignature(semantics.BoolType)
	invalid := []*TypeSignature{
		NewParameterizedTypeSignature(text, nil, false),
		NewParameterizedTypeSignature(text, []TypeSignatureParameter{TypeParameter(fixed)}, false),
		NewParameterizedTypeSignature(semantics.BoolType, []TypeSignatureParameter{LiteralParameter(1)}, false),
		NewParameterizedTypeSignature(semantics.NewArrayType(text, false), nil, false),
		NewParameterizedTypeSignature(semantics.NewArrayType(text, false), []TypeSignatureParameter{NamedTypeParameter("x", fixed)}, false),
		NewParameterizedTypeSignature(semantics.NewStructType(nil, false), []TypeSignatureParameter{TypeParameter(fixed)}, false),
		NewParameterizedTypeSignature(semantics.NewStructType(nil, false), []TypeSignatureParameter{NamedTypeParameter("x", fixed), NamedTypeParameter("x", fixed)}, false),
	}
	for _, signature := range invalid {
		typ, err := bindings.Resolve(signature)
		require.Nil(t, typ)
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
		partial, ok := BindTypeSignatures([]*TypeSignature{signature}, []*semantics.Type{signature.Base()})
		require.False(t, ok)
		require.Nil(t, partial)
	}
	missing := textSignature("missing")
	nested := NewParameterizedTypeSignature(semantics.NewArrayType(text, false), []TypeSignatureParameter{TypeParameter(missing)}, false)
	typ, err := bindings.Resolve(nested)
	require.Nil(t, typ)
	require.ErrorIs(t, err, merr.ErrServiceInternal)
	require.ErrorContains(t, err, "array element")
}
