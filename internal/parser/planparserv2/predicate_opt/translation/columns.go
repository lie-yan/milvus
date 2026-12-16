package translation

import (
	"slices"
	"strconv"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Resolves a plain column and constructs an owned reference, including for inline operands.
func (t *Translator) translateReference(column *planpb.ColumnInfo, expectedType *semantics.Type, context *planpb.Expr) (expressions.Expression, error) {
	field, err := t.resolveColumn(column)
	if err != nil {
		return nil, err
	}
	if len(column.NestedPath) != 0 {
		if field.DataType == schemapb.DataType_Array {
			return translateArrayReference(column, field, expectedType, context)
		}
		typ, found := t.inference.ResolvedType(column, context)
		if !found {
			return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unresolved JSON path context")
		}
		return expressions.NewReferenceExpression(column, typ, field.Name), nil
	}
	typ, err := referenceType(field, expectedType)
	if err != nil {
		return nil, err
	}
	return expressions.NewReferenceExpression(column, typ, field.Name), nil
}

// Resolves trusted plain-column metadata independently of scalar Type construction.
func (t *Translator) resolveColumn(column *planpb.ColumnInfo) (*schemapb.FieldSchema, error) {
	assertions.True(column != nil, "expected a column descriptor")
	if column.IsElementLevel || (len(column.NestedPath) != 0 && column.DataType != schemapb.DataType_JSON && column.DataType != schemapb.DataType_Array) {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported column path or scope")
	}
	field, err := t.schema.GetFieldFromID(column.FieldId)
	assertions.True(err == nil, "expected a column belonging to the schema")
	if !slices.Contains(t.schema.TopLevelFields(), field) || typeutil.IsStructSubField(field.Name) {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: struct-array subfield")
	}
	if assertions.Enabled {
		assertions.True(column.DataType == field.DataType && column.Nullable == field.Nullable &&
			column.ElementType == field.ElementType && column.IsPrimaryKey == field.IsPrimaryKey &&
			column.IsAutoID == field.AutoID && column.IsPartitionKey == field.IsPartitionKey &&
			column.IsClusteringKey == field.IsClusteringKey, "expected column metadata consistent with schema")
	}
	return field, nil
}

// Admits scalar constant-index predicates while preserving native storage metadata.
func translateArrayReference(column *planpb.ColumnInfo, field *schemapb.FieldSchema, expectedType *semantics.Type, context *planpb.Expr) (expressions.Expression, error) {
	if context != nil {
		switch context.Expr.(type) {
		case *planpb.Expr_UnaryRangeExpr, *planpb.Expr_BinaryRangeExpr, *planpb.Expr_TermExpr:
		default:
			return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported indexed array context")
		}
	}
	if len(column.NestedPath) != 1 {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: array access requires one index")
	}
	index, err := strconv.ParseInt(column.NestedPath[0], 10, 64)
	assertions.True(err == nil && index >= 0, "expected a parsed nonnegative int64 array index")
	// Missing indexes are nullable even when the array row and its elements are not.
	element := &schemapb.FieldSchema{DataType: field.ElementType, Nullable: true,
		TypeParams: field.TypeParams, IndexParams: field.IndexParams, TypeSchema: field.TypeSchema}
	typ, err := referenceType(element, expectedType)
	if err != nil {
		return nil, err
	}
	return expressions.NewIndexedReferenceExpression(column, typ, field.Name, index), nil
}

// Resolves complete scalar typing and contextual constraints before reference construction.
func referenceType(field *schemapb.FieldSchema, expectedType *semantics.Type) (*semantics.Type, error) {
	if field.TypeSchema != nil {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported field schema extension")
	}
	var typ *semantics.Type
	switch field.DataType {
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16,
		schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Timestamptz, schemapb.DataType_Float, schemapb.DataType_Double:
		// Reuse the shared predefined descriptors; the hot comparison path
		// constructs a reference type per comparison.
		typ = semantics.PredefinedScalarType(field.DataType, field.Nullable)
	case schemapb.DataType_String:
		// Legacy String has the unbounded text domain. The reference retains
		// its native String descriptor for export.
		typ = semantics.NewVarCharType(nil, field.Nullable)
	case schemapb.DataType_VarChar:
		// Preserve parameter precedence without appending into borrowed schema storage.
		params := typeutil.NewKvPairs(slices.Concat(field.IndexParams, field.TypeParams))
		bound, err := params.Get("max_length")
		if err != nil {
			// An absent max_length describes a genuinely unbounded VARCHAR;
			// do not collapse it to a zero-byte bound.
			typ = semantics.NewVarCharType(nil, field.Nullable)
		} else {
			maxLength, err := strconv.ParseInt(bound, 10, 64)
			assertions.True(err == nil && maxLength > 0, "expected a positive varchar schema bound")
			maxBytes := uint64(maxLength)
			typ = semantics.NewVarCharType(&maxBytes, field.Nullable)
		}
	default:
		return nil, merr.Wrapf(merr.ErrServiceUnimplemented, "predicate translation: unsupported reference domain %s", field.DataType)
	}
	if assertions.Enabled {
		assertions.True(expectedType == nil || typ.EqualIgnoringOuterNullability(expectedType), "expected contextual Type consistent with schema")
	}
	return typ, nil
}
