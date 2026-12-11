package boolean_cleanup_test

import (
	"fmt"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/boolean_cleanup"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func integer(value int64) expressions.Expression {
	return expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, value))
}

func membership(target expressions.Expression, candidates ...expressions.Expression) *expressions.SpecialFormExpression {
	return expressions.NewSpecialFormExpression(expressions.In, append([]expressions.Expression{target}, candidates...))
}

func BenchmarkMembershipSafety(b *testing.B) {
	analyzer := boolean_cleanup.NewBooleanCleanupAnalyzer(runtime.SharedFunctionContext())
	for _, n := range []int{1, 8, 64, 1024} {
		values := make([]expressions.Expression, n)
		for i := range values {
			values[i] = integer(int64(i))
		}
		node := membership(integer(0), values...)
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				admitted, err := analyzer.CanOmit(node)
				if err != nil || !admitted {
					b.Fatalf("membership safety: admitted=%t, err=%v", admitted, err)
				}
			}
		})
	}
}

// Counts real catalog resolutions; tests using this hook cannot run in parallel.
func countLookups(t *testing.T) *int {
	t.Helper()
	count := 0
	var original func(*fc.FunctionContext, fu.OperatorType, *semantics.Type, *semantics.Type) (*fc.FunctionHandle, error)
	patch := mockey.Mock((*fc.FunctionContext).ComparisonFunction).Origin(&original).To(func(ctx *fc.FunctionContext, op fu.OperatorType, left, right *semantics.Type) (*fc.FunctionHandle, error) {
		count++
		return original(ctx, op, left, right)
	}).Build()
	t.Cleanup(func() { patch.UnPatch() })
	return &count
}

func TestMembershipLookupReuse(t *testing.T) {
	count := countLookups(t)
	analyzer := boolean_cleanup.NewBooleanCleanupAnalyzer(runtime.SharedFunctionContext())
	node := membership(integer(0), integer(1), integer(2), integer(3))
	for attempt := 1; attempt <= 2; attempt++ {
		admitted, err := analyzer.CanOmit(node)
		require.NoError(t, err)
		require.True(t, admitted)
		require.Equal(t, attempt, *count) // No reuse across safety checks.
	}
	// Equal complete types need not share a pointer.
	bound := uint64(32)
	text := func() expressions.Expression {
		typ := semantics.NewVarCharType(&bound, false)
		return expressions.NewLiteralExpression(semantics.NewVarChar(typ, "a"))
	}
	admitted, err := analyzer.CanOmit(membership(text(), text(), text(), text()))
	require.NoError(t, err)
	require.True(t, admitted)
	require.Equal(t, 3, *count)
}

func TestMembershipLookupPrevalidation(t *testing.T) {
	count := countLookups(t)
	analyzer := boolean_cleanup.NewBooleanCleanupAnalyzer(runtime.SharedFunctionContext())
	nullable := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64TypeNullable, 1))
	computed := expressions.NewSpecialFormExpression(expressions.IsNull, []expressions.Expression{integer(0)})
	boolean := expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, true))
	for _, node := range []*expressions.SpecialFormExpression{
		membership(integer(0)),
		membership(integer(0), integer(1), integer(2), nullable),
		membership(boolean, boolean, computed),
	} {
		admitted, err := analyzer.CanOmit(node)
		require.NoError(t, err)
		require.False(t, admitted)
	}
	require.Zero(t, *count)
}

func TestMembershipLookupRefusalAndErrors(t *testing.T) {
	count := countLookups(t)
	definitions := runtime.ScalarComparisonDeclarations()
	// Successful resolution can still fail the omission-policy check.
	for i := range definitions {
		definitions[i].NullPolicies = []fu.NullPolicy{fu.NullPolicyUnspecified, fu.NullPolicyUnspecified}
	}
	refusing := boolean_cleanup.NewBooleanCleanupAnalyzer(fc.NewFunctionContext(fc.NewFunctionCatalog(definitions), nil))
	admitted, err := refusing.CanOmit(membership(integer(0), integer(1), integer(2), integer(3)))
	require.NoError(t, err)
	require.False(t, admitted)
	require.Equal(t, 1, *count)
	// A different analyzer/context must resolve independently and preserve the typed error.
	missing := boolean_cleanup.NewBooleanCleanupAnalyzer(fc.NewFunctionContext(fc.NewFunctionCatalog(nil), nil))
	admitted, err = missing.CanOmit(membership(integer(0), integer(1), integer(2)))
	require.False(t, admitted)
	var failure *fc.CatalogError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, fc.UnsupportedLookup, failure.Category())
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	require.Contains(t, err.Error(), "IN candidate 0 equality")
	require.Equal(t, 2, *count)
	// An unomittable target must not conceal a later equality lookup error.
	target := expressions.NewSpecialFormExpression(expressions.IsNull, []expressions.Expression{integer(0)})
	boolean := expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, true))
	admitted, err = missing.CanOmit(membership(target, boolean, boolean))
	require.False(t, admitted)
	require.ErrorAs(t, err, &failure)
	require.Equal(t, 3, *count)
}

func TestMembershipLookupChangedType(t *testing.T) {
	if assertions.Enabled {
		t.Skip("mixed domains violate the debug IN construction contract")
	}
	count := countLookups(t)
	analyzer := boolean_cleanup.NewBooleanCleanupAnalyzer(runtime.SharedFunctionContext())
	bad := expressions.NewLiteralExpression(semantics.NewFloat(semantics.Float64Type, 3))
	admitted, err := analyzer.CanOmit(membership(integer(0), integer(1), integer(2), bad))
	require.False(t, admitted)
	var failure *fc.CatalogError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, fc.UnsupportedLookup, failure.Category())
	require.Contains(t, err.Error(), "IN candidate 2 equality")
	require.Equal(t, 2, *count)
}
