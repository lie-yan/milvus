package translation

import (
	"math"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Constructs a present scalar under a matching contextual Type; Value constructors assert domain and representability preconditions.
func translateLiteral(source *planpb.GenericValue, typ *semantics.Type) (expressions.Expression, error) {
	assertions.True(source != nil && source.Val != nil, "expected a present native value")
	assertions.True(typ != nil, "expected a complete literal Type")
	if len(source.ProtoReflect().GetUnknown()) != 0 {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported value metadata")
	}
	var value *semantics.Value
	switch payload := source.Val.(type) {
	case *planpb.GenericValue_BoolVal:
		assertions.True(payload != nil, "expected a Boolean payload")
		value = semantics.NewBool(typ, payload.BoolVal)
	case *planpb.GenericValue_Int64Val:
		assertions.True(payload != nil, "expected an integer payload")
		value = semantics.NewInteger(typ, payload.Int64Val)
	case *planpb.GenericValue_FloatVal:
		assertions.True(payload != nil, "expected a floating-point payload")
		if math.IsNaN(payload.FloatVal) {
			return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: NaN payload preservation is unsupported")
		}
		value = semantics.NewFloat(typ, payload.FloatVal)
	case *planpb.GenericValue_StringVal:
		assertions.True(payload != nil, "expected a string payload")
		value = semantics.NewVarChar(typ, payload.StringVal)
	default:
		return nil, merr.Wrapf(merr.ErrServiceUnimplemented, "predicate translation: unsupported literal payload %T", source.Val)
	}
	if !expressions.LiteralEncodable(value) {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported native literal encoding")
	}
	return expressions.NewLiteralExpression(value), nil
}

// Materializes an inline present value in the field domain, removing only outer nullability.
func translateInlineLiteral(source *planpb.GenericValue, fieldType *semantics.Type) (expressions.Expression, error) {
	assertions.True(fieldType != nil, "expected a resolved field Type")
	return translateLiteral(source, fieldType.WithNullability(false))
}

// Supplies the parser's default numeric literal domain when no contextual Type is provided.
func numericLiteralType(source *planpb.GenericValue) (*semantics.Type, error) {
	assertions.True(source != nil && source.Val != nil, "expected a present numeric value")
	switch source.Val.(type) {
	case *planpb.GenericValue_Int64Val:
		return semantics.Int64Type, nil
	case *planpb.GenericValue_FloatVal:
		return semantics.Float64Type, nil
	default:
		return nil, unavailableType("literal requires contextual typing")
	}
}
