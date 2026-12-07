package expressions

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Verify exact typing, leaf rebuilding, structural identity and independently mutable exports.
func TestLiteralExpression(t *testing.T) {
	value := semantics.NewInteger(semantics.Int64TypeNullable, 18)
	literal, err := NewLiteralExpression(value)
	require.NoError(t, err)
	require.Same(t, value, literal.Value())
	require.Same(t, value.Type(), literal.Type())
	require.Equal(t, LiteralKind, literal.Kind())
	require.Empty(t, literal.Children())
	require.Zero(t, literal.ChildCount())
	rebuilt, err := literal.WithChildren(nil)
	require.NoError(t, err)
	require.Same(t, literal, rebuilt)
	_, err = literal.WithChildren([]Expression{literal})
	var failure *ExpressionError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, IncompatibleChildren, failure.Category())
	same, err := NewLiteralExpression(semantics.NewInteger(semantics.Int64TypeNullable, 18))
	require.NoError(t, err)
	// Encoding-only metadata must not affect typed value identity.
	same.native.carrier.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
	require.True(t, literal.Equal(same))
	differentType, err := NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 18))
	require.NoError(t, err)
	require.False(t, literal.Equal(differentType))
	differentValue, err := NewLiteralExpression(semantics.NewInteger(semantics.Int64TypeNullable, 21))
	require.NoError(t, err)
	require.False(t, literal.Equal(differentValue))
	first, err := literal.ToExpr()
	require.NoError(t, err)
	first.GetValueExpr().Value = semantics.NewInteger(semantics.Int64Type, 99).ToGenericValue()
	second, err := literal.ToExpr()
	require.NoError(t, err)
	require.Equal(t, int64(18), second.GetValueExpr().Value.GetInt64Val())
	require.Equal(t, int64(18), literal.Value().Integer())
	require.Equal(t, value.String(), literal.String())
	_, err = proto.Marshal(second)
	require.NoError(t, err)
	if assertions.Enabled {
		require.Panics(t, func() { literal.ChildAt(0) })
		require.Panics(t, func() { _, _ = NewLiteralExpression(nil) })
	}
}

// Verify composite constants remain leaves and unsupported content is refused before native export.
func TestLiteralEncoding(t *testing.T) {
	arrayType := semantics.NewArrayType(semantics.Int64TypeNullable, false)
	array := semantics.NewArray(arrayType, []*semantics.Value{semantics.NewInteger(semantics.Int64TypeNullable, 1)})
	literal, err := NewLiteralExpression(array)
	require.NoError(t, err)
	require.Zero(t, literal.ChildCount())
	native, err := literal.ToExpr()
	require.NoError(t, err)
	require.True(t, array.Equal(semantics.ValueFromGenericValue(arrayType, native.GetValueExpr().Value)))
	for _, value := range []*semantics.Value{
		semantics.NewNull(semantics.Int64TypeNullable),
		semantics.NewStruct(semantics.NewStructType(nil, false), nil),
		semantics.NewArray(arrayType, []*semantics.Value{semantics.NewNull(semantics.Int64TypeNullable)}),
		semantics.NewVarChar(semantics.NewVarCharType(nil, false), string([]byte{0xff})),
	} {
		expression, err := NewLiteralExpression(value)
		require.Nil(t, expression)
		var failure *ExpressionError
		require.ErrorAs(t, err, &failure)
		require.Equal(t, UnsupportedExpression, failure.Category())
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	}
}
