package translation

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Uses authoritative field lookup and the public inference-first import path.
func referenceTranslator(t *testing.T, fields ...*schemapb.FieldSchema) *Translator {
	t.Helper()
	schema, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: fields})
	require.NoError(t, err)
	return NewTranslator(schema, functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog(nil), nil))
}

// Preserve scalar widths, nullability, varchar bounds and owned native metadata.
func TestTranslateReference(t *testing.T) {
	for _, kind := range []schemapb.DataType{
		schemapb.DataType_Bool, schemapb.DataType_Int8,
		schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Timestamptz,
		schemapb.DataType_Float, schemapb.DataType_Double, schemapb.DataType_VarChar, schemapb.DataType_String,
	} {
		t.Run(kind.String(), func(t *testing.T) {
			field := &schemapb.FieldSchema{FieldID: 100, Name: "field", DataType: kind, Nullable: true}
			var expected *semantics.Type
			switch kind {
			case schemapb.DataType_VarChar:
				field.TypeParams = []*commonpb.KeyValuePair{{Key: "max_length", Value: "+32"}}
				bound := uint64(32)
				expected = semantics.NewVarCharType(&bound, true)
			case schemapb.DataType_String:
				expected = semantics.NewVarCharType(nil, true)
			default:
				expected = semantics.NewScalarType(kind, true)
			}
			translator := referenceTranslator(t, field)
			column := &planpb.ColumnInfo{FieldId: 100, DataType: kind, Nullable: true}
			source := &planpb.Expr{Expr: &planpb.Expr_ColumnExpr{ColumnExpr: &planpb.ColumnExpr{Info: column}}}
			for _, context := range []*semantics.Type{nil, expected, expected.WithNullability(false)} {
				result, err := translator.FromExpr(source, context)
				require.NoError(t, err)
				require.True(t, result.Type().Equal(expected))
				reference := result.(*expressions.ReferenceExpression)
				require.Equal(t, field.Name, reference.DisplayName())
				exported, err := reference.ToExpr()
				require.NoError(t, err)
				require.True(t, proto.Equal(source, exported))
			}
			if assertions.Enabled {
				var incompatible *semantics.Type
				switch kind {
				case schemapb.DataType_Int64:
					incompatible = semantics.Int32Type
				case schemapb.DataType_VarChar:
					bound := uint64(64)
					incompatible = semantics.NewVarCharType(&bound, true)
				default:
					incompatible = semantics.Int64Type
				}
				require.Panics(t, func() { _, _ = translator.FromExpr(source, incompatible) })
			}
			result, err := translator.FromExpr(source, nil)
			require.NoError(t, err)
			column.FieldId = 999
			require.Equal(t, int64(100), result.(*expressions.ReferenceExpression).FieldID())
		})
	}
}

// Assert trusted source contracts in debug builds while retaining capability refusals in both modes.
func TestTranslateReferenceFailures(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64})
	for _, test := range []struct {
		name  string
		edit  func(*planpb.Expr)
		cause error
	}{
		{"nil arm", func(e *planpb.Expr) { e.Expr = (*planpb.Expr_ColumnExpr)(nil) }, merr.ErrServiceInternal},
		{"nil payload", func(e *planpb.Expr) { e.Expr = &planpb.Expr_ColumnExpr{} }, merr.ErrServiceInternal},
		{"nil column", func(e *planpb.Expr) { e.GetColumnExpr().Info = nil }, merr.ErrServiceInternal},
		{"missing field", func(e *planpb.Expr) { e.GetColumnExpr().Info.FieldId = 999 }, merr.ErrServiceInternal},
		{"wrong kind", func(e *planpb.Expr) { e.GetColumnExpr().Info.DataType = schemapb.DataType_Int8 }, merr.ErrServiceInternal},
		{"wrong nullable", func(e *planpb.Expr) { e.GetColumnExpr().Info.Nullable = true }, merr.ErrServiceInternal},
		{"wrong flag", func(e *planpb.Expr) { e.GetColumnExpr().Info.IsPrimaryKey = true }, merr.ErrServiceInternal},
		{"path", func(e *planpb.Expr) { e.GetColumnExpr().Info.NestedPath = []string{"x"} }, merr.ErrServiceUnimplemented},
		{"element", func(e *planpb.Expr) { e.GetColumnExpr().Info.IsElementLevel = true }, merr.ErrServiceUnimplemented},
	} {
		t.Run(test.name, func(t *testing.T) {
			source := &planpb.Expr{Expr: &planpb.Expr_ColumnExpr{ColumnExpr: &planpb.ColumnExpr{Info: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64}}}}
			test.edit(source)
			if test.cause == merr.ErrServiceInternal {
				if assertions.Enabled {
					require.Panics(t, func() { _, _ = translator.FromExpr(source, nil) })
				}
				return
			}
			result, err := translator.FromExpr(source, nil)
			require.Nil(t, result)
			require.ErrorIs(t, err, test.cause)
		})
	}
}

// A missing VARCHAR bound is unbounded; a present bound must be positive.
func TestReferenceBounds(t *testing.T) {
	field := &schemapb.FieldSchema{FieldID: 100, Name: "text", DataType: schemapb.DataType_VarChar}
	translator := referenceTranslator(t, field)
	result, err := translator.translateReference(&planpb.ColumnInfo{FieldId: 100, DataType: field.DataType}, nil, nil)
	require.NoError(t, err)
	require.True(t, semantics.NewVarCharType(nil, false).Equal(result.Type()))
	if !assertions.Enabled {
		return
	}
	for _, bound := range []string{"", "0", "-1", "invalid"} {
		field := &schemapb.FieldSchema{FieldID: 100, Name: "text", DataType: schemapb.DataType_VarChar}
		field.TypeParams = []*commonpb.KeyValuePair{{Key: "max_length", Value: bound}}
		translator := referenceTranslator(t, field)
		require.Panics(t, func() {
			_, _ = translator.translateReference(&planpb.ColumnInfo{FieldId: 100, DataType: field.DataType}, nil, nil)
		})
	}
}

// Schema lookup includes flattened children; only top-level scalar fields are admitted.
func TestReferenceScope(t *testing.T) {
	child := &schemapb.FieldSchema{FieldID: 101, Name: "items[value]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64}
	schema, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{StructArrayFields: []*schemapb.StructArrayFieldSchema{{Name: "items", Fields: []*schemapb.FieldSchema{child}}}})
	require.NoError(t, err)
	translator := NewTranslator(schema, functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog(nil), nil))
	column := &planpb.ColumnInfo{FieldId: child.FieldID, DataType: child.DataType, ElementType: child.ElementType}
	result, err := translator.translateReference(column, nil, nil)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	for _, path := range [][]string{nil, {"0"}} {
		column.NestedPath = path
		for _, tr := range []*Translator{translator, referenceTranslator(t, child)} {
			result, err = tr.translateReference(column, nil, nil)
			require.Nil(t, result)
			require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
		}
	}
}
