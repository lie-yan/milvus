package translation

import (
	"errors"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Recognizes only missing compatible overloads, not ambiguity or contract failures sharing the same code.
func missingOverload(err error) bool {
	var lookup *functioncontext.CatalogError
	return errors.As(err, &lookup) && lookup.Category() == functioncontext.UnsupportedLookup
}

// Preserves a known numeric range at its existing scalar-predicate boundary until transparent expansion is available.
func (t *Translator) preserveBinaryRange(source *planpb.Expr, expectedType *semantics.Type) (expressions.Expression, error) {
	rangeExpr := source.GetBinaryRangeExpr()
	assertions.True(rangeExpr != nil && rangeExpr.LowerValue != nil && rangeExpr.UpperValue != nil, "expected populated range operands")
	assertions.True(rangeExpr.LowerTemplateVariableName == "" && rangeExpr.UpperTemplateVariableName == "", "expected bound range values")
	if len(rangeExpr.ProtoReflect().GetUnknown()) != 0 {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unknown range semantics")
	}
	reference, err := t.translateReference(rangeExpr.ColumnInfo, nil)
	if err != nil {
		return nil, err
	}
	_, integer := reference.Type().IntegerWidth()
	_, floating := reference.Type().FloatWidth()
	if !integer && !floating {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: opaque range requires a known numeric domain")
	}
	typ := semantics.BoolType.WithNullability(reference.Type().Nullable())
	if assertions.Enabled {
		assertions.True(expectedType == nil || typ.Equal(expectedType), "expected range result Type consistent with its field")
	}
	return expressions.NewOpaqueExpression(source, typ, "binary range"), nil
}

// Retains plain-array length predicates without imposing a nonexistent right arithmetic operand.
func (t *Translator) preserveArrayLengthComparison(source *planpb.Expr, expectedType *semantics.Type) (expressions.Expression, error) {
	node := source.GetBinaryArithOpEvalRangeExpr()
	field, err := t.resolveColumn(node.ColumnInfo)
	if err != nil {
		return nil, err
	}
	if field.DataType != schemapb.DataType_Array || len(field.ProtoReflect().GetUnknown()) != 0 {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: array length fallback requires a plain array field")
	}
	assertions.True(node.Value != nil, "expected an array length comparison value")
	typ := semantics.BoolType.WithNullability(field.Nullable)
	if assertions.Enabled {
		assertions.True(expectedType == nil || typ.Equal(expectedType), "expected array length comparison result Type")
	}
	return expressions.NewOpaqueExpression(source, typ, "array length comparison"), nil
}
