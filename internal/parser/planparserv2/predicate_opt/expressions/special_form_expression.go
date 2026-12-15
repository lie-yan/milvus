package expressions

import (
	"cmp"
	"math"
	"slices"
	"strings"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Selects IN or NULL testing; zero is invalid.
type SpecialForm uint8

const (
	// Tests a target against ordered candidates using IN predicate semantics.
	In SpecialForm = iota + 1
	// Tests one value for NULL and returns nonnullable Bool.
	IsNull
)

// Returns a diagnostic name; callers use defined constants only.
func (f SpecialForm) String() string {
	switch f {
	case In:
		return "IN"
	case IsNull:
		return "IS_NULL"
	default:
		assertions.True(false, "expected a defined special form")
		return ""
	}
}

// Represents immutable form-specific semantics independently of native encoding.
// Ordered operands and complete result typing are retained without a native carrier.
type SpecialFormExpression struct {
	// IN predicate or NULL test semantics.
	form SpecialForm
	// Complete derived Boolean result Type.
	typ *semantics.Type
	// Privately owned ordered operand slice.
	arguments []Expression
}

var _ Expression = (*SpecialFormExpression)(nil)

// Copies operands and derives the Boolean result Type under asserted form, arity and operand preconditions.
// IN requires a target and matching candidate domains ignoring only outer nullability; IS_NULL requires one operand.
func NewSpecialFormExpression(form SpecialForm, arguments []Expression) *SpecialFormExpression {
	assertions.True(form == In || form == IsNull, "expected a defined special form")
	assertions.True(len(arguments) > 0 && (form != IsNull || len(arguments) == 1), "special form operand count must match form")
	if assertions.Enabled {
		for _, argument := range arguments {
			assertions.True(argument != nil, "expected a constructed special form operand")
		}
	}
	typ := semantics.BoolType
	if form == In {
		target := arguments[0].Type()
		nullable := target.Nullable()
		for _, candidate := range arguments[1:] {
			if assertions.Enabled {
				assertions.True(target.EqualIgnoringOuterNullability(candidate.Type()), "IN candidate domain must match target")
			}
			nullable = nullable || candidate.Type().Nullable()
		}
		typ = typ.WithNullability(nullable)
	}
	return &SpecialFormExpression{form: form, typ: typ, arguments: append([]Expression(nil), arguments...)}
}

// Returns the IN predicate or NULL-test discriminator.
func (e *SpecialFormExpression) Form() SpecialForm { return e.form }

// Returns the complete derived Boolean result Type.
func (e *SpecialFormExpression) Type() *semantics.Type { return e.typ }

// Identifies a form with semantics distinct from ordinary scalar calls.
func (e *SpecialFormExpression) Kind() ExpressionKind { return SpecialFormKind }

// Returns ordered immutable operands in a caller-owned slice.
func (e *SpecialFormExpression) Children() []Expression {
	return append([]Expression(nil), e.arguments...)
}

// Returns the operand count without copying them.
func (e *SpecialFormExpression) ChildCount() int { return len(e.arguments) }

// Returns an existing operand; the index must be in range.
func (e *SpecialFormExpression) ChildAt(index int) Expression {
	return e.arguments[index]
}

// Preserves the form and complete result Type, reusing unchanged operand pointers.
// IN candidate counts may change provided the target and typing contracts remain valid.
func (e *SpecialFormExpression) WithChildren(children []Expression) (Expression, error) {
	if len(children) == 0 || (e.form == IsNull && len(children) != 1) {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: special form operand count is invalid")}
	}
	if assertions.Enabled {
		for _, child := range children {
			assertions.True(child != nil, "expected a constructed special form operand")
		}
	}
	if e.form == In {
		target := children[0].Type()
		for _, candidate := range children[1:] {
			if !target.EqualIgnoringOuterNullability(candidate.Type()) {
				return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: IN candidate domain differs from target")}
			}
		}
	}
	replacement := NewSpecialFormExpression(e.form, children)
	if !e.typ.Equal(replacement.typ) {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: replacement changes special form result Type")}
	}
	unchanged := len(children) == len(e.arguments)
	if unchanged {
		for i, child := range children {
			unchanged = unchanged && child == e.arguments[i]
		}
	}
	if unchanged {
		return e, nil
	}
	return replacement, nil
}

// Compares form, complete Type and ordered operands independently of native representation.
func (e *SpecialFormExpression) Equal(other Expression) bool {
	special, ok := other.(*SpecialFormExpression)
	if !ok || e.form != special.form || !e.typ.Equal(special.typ) || len(e.arguments) != len(special.arguments) {
		return false
	}
	for i, argument := range e.arguments {
		if !argument.Equal(special.arguments[i]) {
			return false
		}
	}
	return true
}

// Returns typed diagnostic text without evaluating or reordering operands.
func (e *SpecialFormExpression) String() string {
	arguments := make([]string, len(e.arguments))
	for i, argument := range e.arguments {
		arguments[i] = argument.String()
	}
	return e.form.String() + "(" + strings.Join(arguments, ", ") + "): " + e.typ.String()
}

// Encodes plain-column NULL tests and nonempty scalar IN predicates with literal candidates.
// Paths, element-level references and other operand shapes require separate lowering contracts.
func (e *SpecialFormExpression) ToExpr() (*planpb.Expr, error) {
	reference, ok := e.arguments[0].(*ReferenceExpression)
	if !ok {
		return nil, unsupportedSpecialForm("target must be a plain column reference")
	}
	column := reference.ColumnInfo()
	if len(column.NestedPath) != 0 || column.IsElementLevel {
		return nil, unsupportedSpecialForm("path and element-level targets are not supported")
	}
	if e.form == IsNull {
		return &planpb.Expr{Expr: &planpb.Expr_NullExpr{NullExpr: &planpb.NullExpr{ColumnInfo: column, Op: planpb.NullExpr_IsNull}}}, nil
	}
	if len(e.arguments) == 1 {
		return nil, unsupportedSpecialForm("empty IN export is not supported")
	}
	switch reference.Type().Kind() {
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Float, schemapb.DataType_Double, schemapb.DataType_VarChar:
	default:
		return nil, unsupportedSpecialForm("IN target domain has no supported encoding")
	}
	values := make([]*planpb.GenericValue, len(e.arguments)-1)
	templateVariableName := ""
	for i, candidate := range e.arguments[1:] {
		literal, ok := candidate.(*LiteralExpression)
		if !ok {
			return nil, unsupportedSpecialForm("IN candidates must be native-backed literals")
		}
		if _, floating := literal.Type().FloatWidth(); floating && math.IsNaN(literal.Value().Float()) {
			return nil, unsupportedSpecialForm("NaN IN predicate literal is unsupported")
		}
		values[i] = literal.Value().GetGenericValue()
		if i == 0 {
			templateVariableName = literal.TemplateVariableName()
		}
	}
	slices.SortStableFunc(values, compareInPredicateValues)
	return &planpb.Expr{Expr: &planpb.Expr_TermExpr{TermExpr: &planpb.TermExpr{ColumnInfo: column, Values: values, TemplateVariableName: templateVariableName}}}, nil
}

// Reports an encoding capability refusal independently of semantic validity.
func unsupportedSpecialForm(reason string) error {
	return &ExpressionError{category: UnsupportedExpression, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: "+reason)}
}

// Marks a package-owned expression variant.
func (*SpecialFormExpression) isExpression() {}

// Orders homogeneous scalar payloads; equal values retain their original order and duplicates.
func compareInPredicateValues(left, right *planpb.GenericValue) int {
	switch value := left.Val.(type) {
	case *planpb.GenericValue_BoolVal:
		if value.BoolVal == right.GetBoolVal() {
			return 0
		}
		if !value.BoolVal {
			return -1
		}
		return 1
	case *planpb.GenericValue_Int64Val:
		return cmp.Compare(value.Int64Val, right.GetInt64Val())
	case *planpb.GenericValue_FloatVal:
		return cmp.Compare(value.FloatVal, right.GetFloatVal())
	case *planpb.GenericValue_StringVal:
		return cmp.Compare(value.StringVal, right.GetStringVal())
	default:
		assertions.True(false, "expected a supported IN predicate scalar")
		return 0
	}
}
