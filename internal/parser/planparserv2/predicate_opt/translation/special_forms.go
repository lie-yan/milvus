package translation

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Constructs scalar membership while preserving candidate order and duplicates.
func (t *Translator) translateTerm(source *planpb.TermExpr, expectedType *semantics.Type) (expressions.Expression, error) {
	assertions.True(source != nil, "expected a term payload")
	assertions.True(source.TemplateVariableName == "", "expected bound membership values")
	if assertions.Enabled {
		assertions.True(len(source.ProtoReflect().GetUnknown()) == 0, "expected known term metadata")
	}
	if source.IsInField || len(source.Values) == 0 {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: reverse or empty membership is unsupported")
	}
	reference, err := t.translateReference(source.ColumnInfo, nil)
	if err != nil {
		return nil, err
	}
	if assertions.Enabled {
		assertions.True(expectedType == nil || semantics.BoolType.EqualIgnoringOuterNullability(expectedType), "expected membership result Type consistent with target")
	}
	arguments := make([]expressions.Expression, 1, len(source.Values)+1)
	arguments[0] = reference
	for _, value := range source.Values {
		literal, err := translateInlineLiteral(value, reference.Type())
		if err != nil {
			return nil, err
		}
		arguments = append(arguments, literal)
	}
	membership, err := expressions.NewSpecialFormExpression(expressions.In, arguments)
	if err != nil {
		return nil, err
	}
	return membership, nil
}

// Constructs a plain-column NULL test, representing IS NOT NULL as NOT(IS_NULL).
func (t *Translator) translateNull(source *planpb.NullExpr, expectedType *semantics.Type) (expressions.Expression, error) {
	assertions.True(source != nil, "expected a null-test payload")
	if assertions.Enabled {
		assertions.True(len(source.ProtoReflect().GetUnknown()) == 0, "expected known null-test metadata")
		assertions.True(expectedType == nil || semantics.BoolType.EqualIgnoringOuterNullability(expectedType), "expected a nonnullable Bool null-test result")
	}
	if source.Op != planpb.NullExpr_IsNull && source.Op != planpb.NullExpr_IsNotNull {
		return nil, merr.Wrapf(merr.ErrServiceUnimplemented, "predicate translation: unsupported null operator %s", source.Op)
	}
	reference, err := t.translateReference(source.ColumnInfo, nil)
	if err != nil {
		return nil, err
	}
	isNull, err := expressions.NewSpecialFormExpression(expressions.IsNull, []expressions.Expression{reference})
	if err != nil {
		return nil, err
	}
	if source.Op == planpb.NullExpr_IsNull {
		return isNull, nil
	}
	not, err := expressions.NewLogicalExpression(expressions.Not, []expressions.Expression{isNull})
	if err != nil {
		return nil, err
	}
	return not, nil
}
