package translation

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Constructs an ordinary comparison with field-first operands and catalog-derived effective typing.
func (t *Translator) translateUnaryRange(source *planpb.UnaryRangeExpr, expectedType *semantics.Type) (expressions.Expression, error) {
	assertions.True(source != nil, "expected a unary range payload")
	assertions.True(source.TemplateVariableName == "", "expected a bound unary range")
	if assertions.Enabled {
		assertions.True(len(source.ProtoReflect().GetUnknown()) == 0, "expected known unary range metadata")
	}
	operator, err := comparisonOperator(source.Op)
	if err != nil {
		return nil, err
	}
	assertions.True(len(source.ExtraValues) == 0, "expected an ordinary comparison without extra values")
	reference, err := t.translateReference(source.ColumnInfo, nil)
	if err != nil {
		return nil, err
	}
	if (reference.Type().Kind() == schemapb.DataType_Bool || reference.Type().Kind() == schemapb.DataType_VarChar) &&
		operator != functionutils.Equal && operator != functionutils.NotEqual {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: ordered Bool/VarChar comparison is unsupported")
	}
	if assertions.Enabled {
		assertions.True(expectedType == nil || expectedType.Equal(semantics.BoolType.WithNullability(reference.Type().Nullable())), "expected comparison result Type consistent with operands")
	}
	literal, err := translateInlineLiteral(source.Value, reference.Type())
	if err != nil {
		return nil, err
	}
	handle, err := t.functions.ComparisonFunction(operator, reference.Type(), literal.Type())
	if err != nil {
		return nil, err
	}
	call, err := expressions.NewCallExpression(t.functions, handle, []expressions.Expression{reference, literal})
	if err != nil {
		return nil, err
	}
	return call, nil
}

// Maps native comparison codes explicitly, preserving operand direction.
func comparisonOperator(operator planpb.OpType) (functionutils.OperatorType, error) {
	switch operator {
	case planpb.OpType_Equal:
		return functionutils.Equal, nil
	case planpb.OpType_NotEqual:
		return functionutils.NotEqual, nil
	case planpb.OpType_LessThan:
		return functionutils.LessThan, nil
	case planpb.OpType_LessEqual:
		return functionutils.LessThanOrEqual, nil
	case planpb.OpType_GreaterThan:
		return functionutils.GreaterThan, nil
	case planpb.OpType_GreaterEqual:
		return functionutils.GreaterThanOrEqual, nil
	default:
		return 0, merr.Wrapf(merr.ErrServiceUnimplemented, "predicate translation: unsupported comparison operator %s", operator)
	}
}
