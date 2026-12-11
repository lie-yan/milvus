package common_factoring_rewriter

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/expression_fingerprint"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func admissionRef(typ *semantics.Type) *expressions.ReferenceExpression {
	return expressions.NewReferenceExpression(&planpb.ColumnInfo{FieldId: 1, DataType: typ.Kind(), Nullable: typ.Nullable()}, typ, "column")
}

func admissionCall(t *testing.T, ctx *fc.FunctionContext, op fu.OperatorType, left, right expressions.Expression) *expressions.CallExpression {
	t.Helper()
	handle, err := ctx.ComparisonFunction(op, left.Type(), right.Type())
	require.NoError(t, err)
	call, err := expressions.NewCallExpression(ctx, handle, []expressions.Expression{left, right})
	require.NoError(t, err)
	return call
}

func admissionIN(reference expressions.Expression, values ...expressions.Expression) *expressions.SpecialFormExpression {
	return expressions.NewSpecialFormExpression(expressions.In, append([]expressions.Expression{reference}, values...))
}

func admissionOpaque() *expressions.OpaqueExpression {
	return expressions.NewOpaqueExpression(&planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}, semantics.BoolType, "opaque")
}

func TestAdmittedScalarFactors(t *testing.T) {
	ctx := runtime.SharedFunctionContext()
	admission := newFactorAdmission(ctx)
	bound := uint64(12)
	values := []*semantics.Value{
		semantics.NewBool(semantics.BoolType, true),
		semantics.NewInteger(semantics.Int8Type, -1), semantics.NewInteger(semantics.Int16Type, -1),
		semantics.NewInteger(semantics.Int32Type, -1), semantics.NewInteger(semantics.Int64Type, -1),
		semantics.NewFloat(semantics.Float32Type, 1.5), semantics.NewFloat(semantics.Float64Type, math.Copysign(0, -1)),
		semantics.NewVarChar(semantics.NewVarCharType(&bound, false), "value"),
	}
	for _, value := range values {
		for _, nullable := range []bool{false, true} {
			ref := admissionRef(value.Type().WithNullability(nullable))
			literal := expressions.NewTemplateLiteralExpression(value, "bound")
			operators := []fu.OperatorType{fu.Equal, fu.NotEqual, fu.LessThan, fu.LessThanOrEqual, fu.GreaterThan, fu.GreaterThanOrEqual}
			if value.Type().Kind() == schemapb.DataType_Bool {
				operators = operators[:2]
			}
			for _, op := range operators {
				for _, children := range [][2]expressions.Expression{{ref, literal}, {literal, ref}} {
					ok, err := admission.canFactor(admissionCall(t, ctx, op, children[0], children[1]))
					require.NoError(t, err)
					require.True(t, ok, "%s %v", value.Type(), op)
				}
			}
			ok, err := admission.canFactor(admissionIN(ref, literal, literal))
			require.NoError(t, err)
			require.True(t, ok)
		}
	}
}

func TestRejectedFactorShapes(t *testing.T) {
	ctx := runtime.SharedFunctionContext()
	a := newFactorAdmission(ctx)
	ref := admissionRef(semantics.Int64Type)
	literal := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1))
	predicate := admissionCall(t, ctx, fu.Equal, ref, literal)
	path := expressions.NewReferenceExpression(&planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_Int64, NestedPath: []string{"key"}}, semantics.Int64Type, "")
	element := expressions.NewReferenceExpression(&planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_Int64, IsElementLevel: true}, semantics.Int64Type, "")
	nan := expressions.NewLiteralExpression(semantics.NewFloat(semantics.Float64Type, math.NaN()))
	floating := admissionRef(semantics.Float64Type)
	nullable := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64TypeNullable, 1))
	arithHandle, err := ctx.ArithmeticFunction(fu.Add, []*semantics.Type{semantics.Int64Type, semantics.Int64Type})
	require.NoError(t, err)
	arithmetic, err := expressions.NewCallExpression(ctx, arithHandle, []expressions.Expression{ref, literal})
	require.NoError(t, err)
	arrayType := semantics.NewArrayType(semantics.Int64Type, false)
	arrayRef := expressions.NewReferenceExpression(&planpb.ColumnInfo{FieldId: 2, DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64}, arrayType, "")
	arrayLiteral := expressions.NewLiteralExpression(semantics.NewArray(arrayType, []*semantics.Value{literal.Value()}))
	for _, node := range []expressions.Expression{
		ref, literal, logical(expressions.Not, predicate), logical(expressions.And, predicate, predicate),
		expressions.NewSpecialFormExpression(expressions.IsNull, []expressions.Expression{ref}),
		admissionOpaque(), expressions.NewElementFilterExpression(admissionOpaque(), predicate, "items"),
		admissionCall(t, ctx, fu.Equal, ref, ref), admissionCall(t, ctx, fu.Equal, literal, literal),
		admissionCall(t, ctx, fu.Equal, path, literal), admissionCall(t, ctx, fu.Equal, element, literal),
		admissionCall(t, ctx, fu.Equal, arithmetic, literal), arithmetic,
		admissionCall(t, ctx, fu.Equal, floating, nan), admissionIN(floating, nan),
		admissionIN(ref), admissionIN(ref, nullable), admissionIN(ref, ref), admissionIN(path, literal),
		admissionIN(element, literal), admissionIN(arithmetic, literal), admissionIN(arrayRef, arrayLiteral),
	} {
		ok, err := a.canFactor(node)
		require.NoError(t, err)
		require.False(t, ok, "%T", node)
	}
}

func TestAdmissionAndGroupingAreSeparate(t *testing.T) {
	ctx := runtime.SharedFunctionContext()
	ref := admissionRef(semantics.Int64Type)
	one := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1))
	two := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 2))
	first := admissionCall(t, ctx, fu.Equal, ref, one)
	same := admissionCall(t, ctx, fu.Equal, ref, one)
	other := admissionCall(t, ctx, fu.Equal, ref, two)
	in := admissionIN(ref, one, two)
	for _, force := range []bool{false, true} {
		a := newFactorAdmission(ctx)
		if force {
			a.matcher.hash = func(expressions.Expression) expression_fingerprint.Fingerprint {
				return expression_fingerprint.Fingerprint{}
			}
		}
		input := []expressions.Expression{admissionOpaque(), first, same, other, in, in}
		factors, err := a.admittedFactors(input)
		require.NoError(t, err)
		require.Equal(t, []expressions.Expression{first, other, in}, factors)
		require.Len(t, input, 6)
		// Finding eligible factors does not permit dropping an unsafe residual.
		ok, err := a.canReplace(logical(expressions.Or, first, logical(expressions.And, same, input[0])), first)
		require.NoError(t, err)
		require.False(t, ok)
	}
}

func TestAffectedGroupSafetyAndType(t *testing.T) {
	ctx := runtime.SharedFunctionContext()
	a := newFactorAdmission(ctx)
	literal := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1))
	factor := admissionCall(t, ctx, fu.Equal, admissionRef(semantics.Int64Type), literal)
	residual := logical(expressions.Not, factor)
	ok, err := a.canFactor(residual)
	require.NoError(t, err)
	require.False(t, ok) // Safe residuals need not themselves be factors.
	source := logical(expressions.Or, factor, logical(expressions.And, factor, residual))
	ok, err = a.canReplace(source, factor)
	require.NoError(t, err)
	require.True(t, ok)
	nullableFactor := admissionCall(t, ctx, fu.Equal, admissionRef(semantics.Int64TypeNullable), literal)
	source = logical(expressions.Or, factor, logical(expressions.And, factor, nullableFactor))
	ok, err = a.canReplace(source, factor)
	require.NoError(t, err)
	require.False(t, ok) // Absorption would narrow conservative result nullability.
	ok, err = a.canReplace(factor, admissionOpaque())
	require.NoError(t, err)
	require.False(t, ok)
}

func TestAdmissionCatalogFailures(t *testing.T) {
	metadata := functions.NewFunctionMetadata(functions.NewFunctionSignature([]*semantics.Type{semantics.Int64Type, semantics.Int64Type}, semantics.BoolType),
		"eq", utils.Optional[fu.BuiltInFunctionName]{}, utils.Some(fu.Equal), []fu.NullPolicy{fu.PropagateNull, fu.PropagateNull})
	declaration := functions.DeclarationFromMetadata(fu.NewFunctionName("test", "eq"), metadata)
	duplicate := declaration
	duplicate.Name = fu.NewFunctionName("test", "another_eq")
	ref := admissionRef(semantics.Int64Type)
	literal := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1))
	in := admissionIN(ref, literal)
	for _, tc := range []struct {
		declarations []declarations.FunctionDeclaration
		category     fc.CatalogErrorCategory
	}{
		{nil, fc.UnsupportedLookup},
		{[]declarations.FunctionDeclaration{declaration, duplicate}, fc.AmbiguousLookup},
	} {
		a := newFactorAdmission(fc.NewFunctionContext(fc.NewFunctionCatalog(tc.declarations), nil))
		ok, err := a.canFactor(in)
		require.False(t, ok)
		var failure *fc.CatalogError
		require.ErrorAs(t, err, &failure)
		require.Equal(t, tc.category, failure.Category())
		admitted := admissionCall(t, runtime.SharedFunctionContext(), fu.Equal, ref, literal)
		factors, err := a.admittedFactors([]expressions.Expression{admitted, admissionOpaque(), in})
		require.Nil(t, factors)
		require.ErrorAs(t, err, &failure)
		require.Equal(t, tc.category, failure.Category())
		// An unsafe sibling or mismatching result type must not conceal lookup errors.
		ok, err = a.canReplace(logical(expressions.Or, admissionOpaque(), in), in)
		require.False(t, ok)
		require.ErrorAs(t, err, &failure)
		ok, err = a.canReplace(admissionOpaque(), in)
		require.False(t, ok)
		require.ErrorAs(t, err, &failure)
		ok, err = a.canReplace(admissionRef(semantics.BoolTypeNullable), in)
		require.False(t, ok)
		require.ErrorAs(t, err, &failure)
	}
}

func TestAdmissionMetadataAndNoEvaluation(t *testing.T) {
	ref := admissionRef(semantics.Int64Type)
	literal := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1))
	for _, tc := range []struct {
		operator utils.Optional[fu.OperatorType]
		policy   fu.NullPolicy
		result   *semantics.Type
		want     bool
	}{
		{utils.Some(fu.Equal), fu.PropagateNull, semantics.BoolType, true},
		{utils.Some(fu.Equal), fu.NullPolicyUnspecified, semantics.BoolType, false},
		{utils.Some(fu.Equal), fu.PropagateNull, semantics.BoolTypeNullable, false},
		{utils.Optional[fu.OperatorType]{}, fu.PropagateNull, semantics.BoolType, false},
	} {
		metadata := functions.NewFunctionMetadata(functions.NewFunctionSignature([]*semantics.Type{semantics.Int64Type, semantics.Int64Type}, tc.result),
			"eq", utils.Optional[fu.BuiltInFunctionName]{}, tc.operator, []fu.NullPolicy{fu.PropagateNull, tc.policy})
		name := fu.NewFunctionName("test", "eq")
		declaration := functions.DeclarationFromMetadata(name, metadata)
		executions := 0
		ctx := fc.NewFunctionContext(fc.NewFunctionCatalog([]declarations.FunctionDeclaration{declaration}), []fc.ImplementationRegistration{{
			Name: name, Signature: declaration.Signature,
			Implementation: func([]*semantics.Value) (*semantics.Value, error) {
				executions++
				return semantics.NewBool(tc.result, true), nil
			},
		}})
		handle, err := ctx.LookupFunction(name, []*semantics.Type{ref.Type(), literal.Type()})
		require.NoError(t, err)
		call, err := expressions.NewCallExpression(ctx, handle, []expressions.Expression{ref, literal})
		require.NoError(t, err)
		// A call uses its retained context even when the attempt has no declarations.
		a := newFactorAdmission(fc.NewFunctionContext(fc.NewFunctionCatalog(nil), nil))
		ok, err := a.canFactor(call)
		require.NoError(t, err)
		require.Equal(t, tc.want, ok)
		ok, err = a.canReplace(call, call)
		require.NoError(t, err)
		require.Equal(t, tc.want, ok)
		require.Zero(t, executions)
	}
}
