package translation

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Preserve exact values and contextual nullability independently of mutable source payloads.
func TestTranslateLiteral(t *testing.T) {
	translator := referenceTranslator(t)
	bound := uint64(2)
	for _, value := range []*semantics.Value{
		semantics.NewBool(semantics.BoolType, false),
		semantics.NewInteger(semantics.Int8TypeNullable, -128),
		semantics.NewInteger(semantics.Int64Type, math.MaxInt64),
		semantics.NewFloat(semantics.Float32Type, 1.5),
		semantics.NewFloat(semantics.Float64Type, math.Copysign(0, -1)),
		semantics.NewFloat(semantics.Float64Type, math.Inf(1)),
		semantics.NewVarChar(semantics.NewVarCharType(&bound, true), "é"),
	} {
		t.Run(value.String(), func(t *testing.T) {
			payload := value.ToGenericValue()
			source := &planpb.Expr{Expr: &planpb.Expr_ValueExpr{ValueExpr: &planpb.ValueExpr{Value: payload}}}
			result, err := translator.FromExpr(source, value.Type())
			require.NoError(t, err)
			literal := result.(*expressions.LiteralExpression)
			require.True(t, value.Equal(literal.Value()))
			payload.Reset()
			require.True(t, value.Equal(literal.Value()))
		})
	}
	result, err := translateInlineLiteral(semantics.NewInteger(semantics.Int64Type, 18).ToGenericValue(), semantics.Int64TypeNullable)
	require.NoError(t, err)
	require.True(t, result.Type().Equal(semantics.Int64Type))
}

// Assert trusted value contracts in debug builds and preserve capability/encoding errors in both modes.
func TestTranslateLiteralRefusals(t *testing.T) {
	bound := uint64(1)
	integer := semantics.NewInteger(semantics.Int64Type, 128).ToGenericValue()
	for _, test := range []struct {
		name      string
		value     *planpb.GenericValue
		typ       *semantics.Type
		assertion bool
	}{
		{"missing type", integer, nil, true},
		{"width", integer, semantics.Int8Type, true},
		{"wrong domain", integer, semantics.BoolType, true},
		{"precision", semantics.NewFloat(semantics.Float64Type, 0.1).ToGenericValue(), semantics.Float32Type, true},
		{"nan", semantics.NewFloat(semantics.Float64Type, math.NaN()).ToGenericValue(), semantics.Float64Type, false},
		{"byte bound", semantics.NewVarChar(semantics.NewVarCharType(nil, false), "é").ToGenericValue(), semantics.NewVarCharType(&bound, false), true},
		{"array", &planpb.GenericValue{Val: &planpb.GenericValue_ArrayVal{ArrayVal: &planpb.Array{}}}, semantics.NewArrayType(semantics.Int64Type, false), false},
		{"bytes", &planpb.GenericValue{Val: &planpb.GenericValue_BytesVal{BytesVal: []byte{1}}}, semantics.Int64Type, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			if test.assertion {
				if assertions.Enabled {
					require.Panics(t, func() { _, _ = translateLiteral(test.value, test.typ) })
				}
				return
			}
			result, err := translateLiteral(test.value, test.typ)
			require.Nil(t, result)
			require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
		})
	}
	invalidString := semantics.NewVarChar(semantics.NewVarCharType(nil, false), "\xff")
	result, err := translateLiteral(invalidString.ToGenericValue(), invalidString.Type())
	require.Nil(t, result)
	var encodingError *expressions.ExpressionError
	require.ErrorAs(t, err, &encodingError)
	require.Equal(t, expressions.UnsupportedExpression, encodingError.Category())
	if assertions.Enabled {
		require.Panics(t, func() { _, _ = translateLiteral(nil, semantics.Int64Type) })
		require.Panics(t, func() { _, _ = translateLiteral(&planpb.GenericValue{}, semantics.Int64Type) })
	}
}

// Do not discard template annotations or unknown metadata while materializing a literal.
func TestLiteralMetadata(t *testing.T) {
	translator := referenceTranslator(t)
	unknown := []byte{0xa0, 0x06, 0x01}
	for _, edit := range []func(*planpb.Expr){
		func(e *planpb.Expr) { e.IsTemplate = true },
		func(e *planpb.Expr) { e.ProtoReflect().SetUnknown(unknown) },
		func(e *planpb.Expr) { e.GetValueExpr().TemplateVariableName = "value" },
		func(e *planpb.Expr) { e.GetValueExpr().ProtoReflect().SetUnknown(unknown) },
		func(e *planpb.Expr) { e.GetValueExpr().Value.ProtoReflect().SetUnknown(unknown) },
	} {
		source := &planpb.Expr{Expr: &planpb.Expr_ValueExpr{ValueExpr: &planpb.ValueExpr{Value: semantics.NewBool(semantics.BoolType, true).ToGenericValue()}}}
		edit(source)
		result, err := translator.FromExpr(source, semantics.BoolType)
		require.Nil(t, result)
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	}
}

// Infer the fixed nonnullable Boolean Type without needing literal context.
func TestTranslateAlwaysTrue(t *testing.T) {
	translator := referenceTranslator(t)
	source := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	for _, typ := range []*semantics.Type{nil, semantics.BoolType, semantics.BoolTypeNullable} {
		result, err := translator.FromExpr(source, typ)
		require.NoError(t, err)
		require.True(t, result.Type().Equal(semantics.BoolType))
		require.True(t, result.(*expressions.LiteralExpression).Value().Bool())
	}
	result, err := translator.FromExpr(source, semantics.Int64Type)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceInternal)
	source.GetAlwaysTrueExpr().ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
	result, err = translator.FromExpr(source, nil)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
}

// Default numeric literal Types allow ordinary recursive translation without arithmetic-specific dispatch.
func TestNumericLiteralDefaults(t *testing.T) {
	translator := referenceTranslator(t)
	for _, value := range []*semantics.Value{
		semantics.NewInteger(semantics.Int64Type, 256),
		semantics.NewFloat(semantics.Float64Type, 1.5),
	} {
		source := &planpb.Expr{Expr: &planpb.Expr_ValueExpr{ValueExpr: &planpb.ValueExpr{Value: value.ToGenericValue()}}}
		result, err := translator.FromExpr(source, nil)
		require.NoError(t, err)
		require.True(t, result.(*expressions.LiteralExpression).Value().Equal(value))
	}
}
