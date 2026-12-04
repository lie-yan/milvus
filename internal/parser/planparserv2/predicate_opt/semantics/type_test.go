package semantics

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Verify numeric companions preserve native kinds and widths while differing only in nullability.
func TestNumericTypes(t *testing.T) {
	cases := []struct {
		base, nullable *Type
		kind           schemapb.DataType
		width          int
		floating       bool
	}{
		{Int8Type, Int8TypeNullable, schemapb.DataType_Int8, 8, false},
		{Int16Type, Int16TypeNullable, schemapb.DataType_Int16, 16, false},
		{Int32Type, Int32TypeNullable, schemapb.DataType_Int32, 32, false},
		{Int64Type, Int64TypeNullable, schemapb.DataType_Int64, 64, false},
		{Float32Type, Float32TypeNullable, schemapb.DataType_Float, 32, true},
		{Float64Type, Float64TypeNullable, schemapb.DataType_Double, 64, true},
	}
	for _, c := range cases {
		t.Run(c.kind.String(), func(t *testing.T) {
			fresh, err := NewScalarType(c.kind, false)
			require.NoError(t, err)
			require.Equal(t, c.kind, c.base.Kind())
			require.True(t, c.base.Equal(fresh))
			require.False(t, c.base.Nullable())
			require.True(t, c.nullable.Nullable())
			require.False(t, c.base.Equal(c.nullable))
			require.True(t, c.base.EqualIgnoringOuterNullability(c.nullable))
			require.True(t, c.base.WithNullability(true).Equal(c.nullable))
			require.True(t, c.nullable.WithNullability(false).Equal(c.base))
			iw, integer := c.base.IntegerWidth()
			fw, floating := c.base.FloatWidth()
			require.Equal(t, !c.floating, integer)
			require.Equal(t, c.floating, floating)
			if c.floating {
				require.Equal(t, c.width, fw)
				require.Zero(t, iw)
			} else {
				require.Equal(t, c.width, iw)
				require.Zero(t, fw)
			}
		})
	}
	require.False(t, Int8Type.Equal(Int64Type))
	require.False(t, Float32Type.Equal(Float64Type))
	for _, kind := range []schemapb.DataType{schemapb.DataType_Bool, schemapb.DataType_JSON, schemapb.DataType_Timestamptz} {
		typ, err := NewScalarType(kind, true)
		require.NoError(t, err)
		require.Equal(t, kind, typ.Kind())
		width, ok := typ.IntegerWidth()
		require.Zero(t, width)
		require.False(t, ok)
		width, ok = typ.FloatWidth()
		require.Zero(t, width)
		require.False(t, ok)
	}
}

// Verify composite types preserve nested nullability and own their layouts, with equality sensitive to field names and order.
// Reject schema exports that would lose struct fields.
func TestCompositeTypeOwnershipAndEquality(t *testing.T) {
	fields := []StructField{{Name: "age", Type: Int64TypeNullable}, {Name: "score", Type: Float32Type}}
	record, err := NewStructType(fields, false)
	require.NoError(t, err)
	fields[0].Name = "changed"
	record.Fields()[0].Name = "also changed"
	field, ok := record.Field("age")
	require.True(t, ok)
	require.True(t, field.Type.Equal(Int64TypeNullable))
	_, ok = record.Field("Age")
	require.False(t, ok)
	array, err := NewArrayType(record, true)
	require.NoError(t, err)
	nested, err := NewArrayType(array, false)
	require.NoError(t, err)
	inner, ok := nested.WithNullability(true).Element()
	require.True(t, ok)
	require.True(t, inner.Equal(array))
	element, ok := array.WithNullability(false).Element()
	require.True(t, ok)
	require.True(t, element.Equal(record))
	require.True(t, array.Nullable())
	require.False(t, record.Nullable())
	if assertions.Enabled {
		require.PanicsWithValue(t, "predicate_opt: Fields requires a Struct Type", func() { array.Fields() })
		require.PanicsWithValue(t, "predicate_opt: Field requires a Struct Type", func() { array.Field("age") })
	}
	altered, err := NewArrayType(record.WithNullability(true), true)
	require.NoError(t, err)
	require.False(t, array.EqualIgnoringOuterNullability(altered))
	for _, changed := range [][]StructField{
		{{Name: "other", Type: Int64TypeNullable}, {Name: "score", Type: Float32Type}},
		{{Name: "score", Type: Float32Type}, {Name: "age", Type: Int64TypeNullable}},
		{{Name: "age", Type: Int64Type}, {Name: "score", Type: Float32Type}},
	} {
		other, err := NewStructType(changed, false)
		require.NoError(t, err)
		require.False(t, record.Equal(other))
	}
	for _, typ := range []*Type{record, array, nested} {
		exported, err := typ.ToTypeSchema()
		require.Nil(t, exported)
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	}
	empty, err := NewStructType(nil, false)
	require.NoError(t, err)
	require.NotNil(t, empty.Fields())
	require.Empty(t, empty.Fields())
	require.Equal(t, "Array<Struct{\"age\": Int64?, \"score\": Float!}!>?", array.String())
}

// Verify schema round trips normalize bounds without sharing mutable input or output data.
// Keep an unbounded VarChar distinct from a zero-byte bound.
func TestTypeSchemaRoundTripAndOwnership(t *testing.T) {
	bound := uint64(32)
	varchar, err := NewVarCharType(&bound, true)
	require.NoError(t, err)
	bound = 99
	n, ok := varchar.MaxBytes()
	require.True(t, ok)
	require.Equal(t, uint64(32), n)
	unbounded, err := NewVarCharType(nil, true)
	require.NoError(t, err)
	zero := uint64(0)
	empty, err := NewVarCharType(&zero, true)
	require.NoError(t, err)
	require.False(t, empty.Equal(unbounded))
	n, ok = unbounded.MaxBytes()
	require.False(t, ok)
	require.Zero(t, n)
	array, err := NewArrayType(varchar, false)
	require.NoError(t, err)
	source, err := array.ToTypeSchema()
	require.NoError(t, err)
	source.GetArrayElement().TypeParams[0].Value = "00032"
	imported, err := TypeFromTypeSchema(source)
	require.NoError(t, err)
	require.True(t, array.Equal(imported))
	source.GetArrayElement().TypeParams[0].Value = "99"
	require.True(t, array.Equal(imported))
	exported, err := imported.ToTypeSchema()
	require.NoError(t, err)
	require.Equal(t, "32", exported.GetArrayElement().TypeParams[0].Value)
	exported.GetArrayElement().Nullable = false
	require.True(t, array.Equal(imported))
}

// Verify malformed, unsupported and unresolved descriptors produce distinguishable errors instead of incomplete Types.
func TestInvalidAndUnsupportedTypes(t *testing.T) {
	leaf := func(kind schemapb.DataType, params ...*commonpb.KeyValuePair) *schemapb.TypeSchema {
		return &schemapb.TypeSchema{Kind: &schemapb.TypeSchema_LeafType{LeafType: kind}, TypeParams: params}
	}
	param := func(value string) *commonpb.KeyValuePair {
		return &commonpb.KeyValuePair{Key: "max_length", Value: value}
	}
	cycle := &schemapb.TypeSchema{}
	cycle.Kind = &schemapb.TypeSchema_ArrayElement{ArrayElement: cycle}
	invalid := []*schemapb.TypeSchema{nil, {}, cycle, leaf(schemapb.DataType_None), leaf(schemapb.DataType_Array),
		{Kind: &schemapb.TypeSchema_ArrayElement{}},
		{Kind: (*schemapb.TypeSchema_LeafType)(nil), TypeParams: []*commonpb.KeyValuePair{param("1")}},
		leaf(schemapb.DataType_VarChar, nil), leaf(schemapb.DataType_VarChar, param("1"), param("1")),
		leaf(schemapb.DataType_Int64, param("1")),
	}
	for _, value := range []string{"", "-1", "+1", "x", "18446744073709551616"} {
		invalid = append(invalid, leaf(schemapb.DataType_VarChar, param(value)))
	}
	for _, source := range invalid {
		typ, err := TypeFromTypeSchema(source)
		require.Nil(t, typ)
		require.ErrorIs(t, err, merr.ErrServiceInternal)
	}
	for _, source := range []*schemapb.TypeSchema{
		leaf(schemapb.DataType_FloatVector),
		leaf(schemapb.DataType_VarChar, &commonpb.KeyValuePair{Key: "future_param", Value: "1"}),
	} {
		typ, err := TypeFromTypeSchema(source)
		require.Nil(t, typ)
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	}
	for _, kind := range []schemapb.DataType{schemapb.DataType_Struct, schemapb.DataType_ArrayOfStruct} {
		typ, err := TypeFromTypeSchema(leaf(kind))
		require.Nil(t, typ)
		var unresolved *UnresolvedTypeError
		require.ErrorAs(t, err, &unresolved)
	}
	for _, element := range []*Type{nil, {}} {
		_, err := NewArrayType(element, false)
		require.ErrorIs(t, err, merr.ErrServiceInternal)
	}
	for _, fields := range [][]StructField{
		{{Name: "", Type: Int8Type}}, {{Name: "x"}}, {{Name: "x", Type: &Type{}}},
		{{Name: "x", Type: Int8Type}, {Name: "x", Type: Int64Type}},
	} {
		_, err := NewStructType(fields, false)
		require.ErrorIs(t, err, merr.ErrServiceInternal)
	}
}
