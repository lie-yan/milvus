package expressions

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Verify column identity, exact typing and leaf reconstruction without diagnostic-name identity.
func TestReferenceExpression(t *testing.T) {
	column := &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64, Nullable: true}
	reference := NewReferenceExpression(column, semantics.Int64TypeNullable, "age")
	require.Same(t, semantics.Int64TypeNullable, reference.Type())
	require.Equal(t, int64(100), reference.FieldID())
	require.Equal(t, "age", reference.DisplayName())
	require.Equal(t, ReferenceKind, reference.Kind())
	require.Empty(t, reference.Children())
	require.Zero(t, reference.ChildCount())
	rebuilt, err := reference.WithChildren(nil)
	require.NoError(t, err)
	require.Same(t, reference, rebuilt)
	_, err = reference.WithChildren([]Expression{reference})
	var failure *ExpressionError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, IncompatibleChildren, failure.Category())
	require.True(t, reference.Equal(NewReferenceExpression(column, semantics.Int64TypeNullable, "renamed")))
	column.FieldId++
	require.False(t, reference.Equal(NewReferenceExpression(column, semantics.Int64TypeNullable, "age")))
	require.Contains(t, reference.String(), "age")
	if assertions.Enabled {
		require.Panics(t, func() { reference.ChildAt(0) })
		require.Panics(t, func() { NewReferenceExpression(nil, semantics.Int64TypeNullable, "") })
		require.Panics(t, func() { NewReferenceExpression(column, semantics.Int64Type, "") })
	}
}

// Verify resolved path typing, native metadata preservation and isolation from source/accessor/export mutation.
func TestReferenceOwnership(t *testing.T) {
	column := &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_JSON, NestedPath: []string{"name"}, IsPartitionKey: true}
	column.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
	bound := uint64(32)
	typ := semantics.NewVarCharType(&bound, true)
	reference := NewReferenceExpression(column, typ, "name")
	expected := proto.Clone(column).(*planpb.ColumnInfo)
	column.NestedPath[0] = "changed"
	reference.NestedPath()[0] = "changed again"
	reference.ColumnInfo().FieldId = 999
	first, err := reference.ToExpr()
	require.NoError(t, err)
	require.True(t, proto.Equal(expected, first.GetColumnExpr().Info))
	first.GetColumnExpr().Info.NestedPath[0] = "export changed"
	second, err := reference.ToExpr()
	require.NoError(t, err)
	require.True(t, proto.Equal(expected, second.GetColumnExpr().Info))
	require.Same(t, typ, reference.Type())
	require.False(t, reference.Equal(NewReferenceExpression(expected, semantics.NewVarCharType(nil, true), "name")))
	differentPath := proto.Clone(expected).(*planpb.ColumnInfo)
	differentPath.NestedPath[0] = "other"
	require.False(t, reference.Equal(NewReferenceExpression(differentPath, typ, "name")))
	differentFlags := proto.Clone(expected).(*planpb.ColumnInfo)
	differentFlags.IsPartitionKey = false
	differentFlags.ProtoReflect().SetUnknown(nil)
	require.True(t, reference.Equal(NewReferenceExpression(differentFlags, typ, "name")))
	differentFlags.IsElementLevel = true
	require.False(t, reference.Equal(NewReferenceExpression(differentFlags, typ, "name")))
}
