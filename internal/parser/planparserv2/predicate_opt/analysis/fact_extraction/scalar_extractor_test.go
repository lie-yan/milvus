package fact_extraction

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/facts"
	inputs "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/input_value_set"
	finite "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/equatable_value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func testContext(typ *semantics.Type, operators []fu.OperatorType, calls *int) *fc.FunctionContext {
	var ds []declarations.FunctionDeclaration
	var registrations []fc.ImplementationRegistration
	for i, op := range operators {
		metadata := functions.NewFunctionMetadata(functions.NewFunctionSignature([]*semantics.Type{typ, typ}, semantics.BoolType), "comparison", utils.Optional[fu.BuiltInFunctionName]{}, utils.Some(op), []fu.NullPolicy{fu.PropagateNull, fu.PropagateNull})
		d := functions.DeclarationFromMetadata(fu.NewFunctionName("test", fmt.Sprint(i)), metadata)
		ds = append(ds, d)
		registrations = append(registrations, fc.ImplementationRegistration{Name: d.Name, Signature: d.Signature, Implementation: func([]*semantics.Value) (*semantics.Value, error) {
			*calls++
			return semantics.NewBool(semantics.BoolType, true), nil
		}})
	}
	return fc.NewFunctionContext(fc.NewFunctionCatalog(ds), registrations)
}
func testRef(typ *semantics.Type, id int64) *expressions.ReferenceExpression {
	return expressions.NewReferenceExpression(&planpb.ColumnInfo{FieldId: id, DataType: typ.Kind(), Nullable: typ.Nullable()}, typ, "x")
}
func testLiteral(t *testing.T, v *semantics.Value) *expressions.LiteralExpression {
	t.Helper()
	x, err := expressions.NewLiteralExpression(v)
	require.NoError(t, err)
	return x
}
func testCall(t *testing.T, c *fc.FunctionContext, op fu.OperatorType, a, b expressions.Expression) *expressions.CallExpression {
	t.Helper()
	h, err := c.ComparisonFunction(op, a.Type(), b.Type())
	require.NoError(t, err)
	x, err := expressions.NewCallExpression(c, h, []expressions.Expression{a, b})
	require.NoError(t, err)
	return x
}
func testLogical(t *testing.T, op expressions.LogicalOperator, children ...expressions.Expression) *expressions.LogicalExpression {
	t.Helper()
	x, err := expressions.NewLogicalExpression(op, children)
	require.NoError(t, err)
	return x
}
func summaryTruth(s *facts.PredicateSummary, v *semantics.Value) semantics.TruthValue {
	if v.IsNull() {
		truth, _ := s.NullTruth().Get()
		return truth
	}
	if s.TrueSet().NonNullValues().Contains(v) {
		return semantics.True
	}
	if s.NullSet().NonNullValues().Contains(v) {
		return semantics.Null
	}
	return semantics.False
}

// Checks both orientations of every admitted operator against independent native scalar comparisons, with no evaluator calls.
func TestScalarComparisons(t *testing.T) {
	types := []*semantics.Type{semantics.BoolType, semantics.Int8Type, semantics.Int16Type, semantics.Int32Type, semantics.Int64Type, semantics.Float32Type, semantics.Float64Type, semantics.NewVarCharType(nil, false)}
	bound := uint64(2)
	types = append(types, semantics.NewVarCharType(&bound, false))
	for _, typ := range types {
		t.Run(typ.String(), func(t *testing.T) {
			var samples []*semantics.Value
			if typ.Equal(semantics.BoolType) {
				samples = []*semantics.Value{semantics.NewBool(typ, false), semantics.NewBool(typ, true)}
			} else if _, ok := typ.IntegerWidth(); ok {
				for _, v := range []int64{-1, 0, 1} {
					samples = append(samples, semantics.NewInteger(typ, v))
				}
			} else if _, ok := typ.FloatWidth(); ok {
				for _, v := range []float64{math.Inf(-1), -1, math.Copysign(0, -1), 0, 1, math.Inf(1), math.NaN()} {
					samples = append(samples, semantics.NewFloat(typ, v))
				}
			} else {
				for _, v := range []string{"", "a", "b"} {
					samples = append(samples, semantics.NewVarChar(typ, v))
				}
			}
			operators := []fu.OperatorType{fu.Equal, fu.NotEqual}
			if !typ.Equal(semantics.BoolType) {
				operators = append(operators, fu.LessThan, fu.LessThanOrEqual, fu.GreaterThan, fu.GreaterThanOrEqual)
			}
			calls := 0
			c := testContext(typ, operators, &calls)
			// Calls retain their own context even when the extractor has no matching IN overloads.
			extractor := NewScalarExtractor(fc.NewFunctionContext(fc.NewFunctionCatalog(nil), nil))
			operand := testRef(typ.WithNullability(true), 1)
			for _, candidate := range samples {
				for _, op := range operators {
					for _, reverse := range []bool{false, true} {
						a, b := expressions.Expression(operand), expressions.Expression(testLiteral(t, candidate))
						if reverse {
							a, b = b, a
						}
						source := testCall(t, c, op, a, b)
						result := extractor.Extract(source)
						require.Equal(t, Exact, result.Status())
						s, present := result.Summary().Get()
						require.True(t, present)
						require.Same(t, source, s.Source())
						require.Same(t, source.Type(), s.Type())
						require.Equal(t, semantics.Null, summaryTruth(s, semantics.NewNull(operand.Type())))
						for _, input := range samples {
							left, right := input, candidate
							if reverse {
								left, right = right, left
							}
							want := semantics.False
							if nativeCompare(left, right, op) {
								want = semantics.True
							}
							require.Equal(t, want, summaryTruth(s, input), "op %v reverse %v input %v literal %v", op, reverse, input, candidate)
						}
					}
				}
			}
			require.Zero(t, calls)
		})
	}
}

func nativeCompare(a, b *semantics.Value, op fu.OperatorType) bool {
	var less, equal bool
	if _, ok := a.Type().FloatWidth(); ok {
		x, y := a.Float(), b.Float()
		if math.IsNaN(x) || math.IsNaN(y) {
			return op == fu.NotEqual
		}
		less, equal = x < y, x == y
	} else if _, ok := a.Type().IntegerWidth(); ok {
		less, equal = a.Integer() < b.Integer(), a.Integer() == b.Integer()
	} else if a.Type().Equal(semantics.BoolType) {
		equal = a.Bool() == b.Bool()
	} else {
		order := strings.Compare(a.VarChar(), b.VarChar())
		less, equal = order < 0, order == 0
	}
	switch op {
	case fu.Equal:
		return equal
	case fu.NotEqual:
		return !equal
	case fu.LessThan:
		return less
	case fu.LessThanOrEqual:
		return less || equal
	case fu.GreaterThan:
		return !less && !equal
	default:
		return !less
	}
}

// Exhausts three-valued point assignments, including NULL outcomes on non-null inputs, independently of extraction admission.
func TestOutcomeComposition(t *testing.T) {
	typ := semantics.BoolTypeNullable
	region := func(mask int) *inputs.InputValueSet {
		var values []*semantics.Value
		for bit := 0; bit < 2; bit++ {
			if mask&(1<<bit) != 0 {
				values = append(values, semantics.NewBool(semantics.BoolType, bit == 1))
			}
		}
		s, err := finite.NewEquatableValueSet(semantics.BoolType, values)
		require.NoError(t, err)
		r, err := inputs.NewInputValueSet(typ, s, mask&4 != 0)
		require.NoError(t, err)
		return r
	}
	makeOutcomes := func(code int) (predicateInputSets, [3]semantics.TruthValue) {
		var truth [3]semantics.TruthValue
		tm, nm := 0, 0
		for i := range truth {
			truth[i] = semantics.TruthValue(code % 3)
			code /= 3
			if truth[i] == semantics.True {
				tm |= 1 << i
			}
			if truth[i] == semantics.Null {
				nm |= 1 << i
			}
		}
		return predicateInputSets{region(tm), region(nm)}, truth
	}
	check := func(p predicateInputSets, want [3]semantics.TruthValue) {
		for i := 0; i < 3; i++ {
			tv, nv := p.trueSet.IncludesNull(), p.nullSet.IncludesNull()
			if i < 2 {
				v := semantics.NewBool(semantics.BoolType, i == 1)
				tv = p.trueSet.NonNullValues().Contains(v)
				nv = p.nullSet.NonNullValues().Contains(v)
			}
			got := semantics.False
			if tv {
				got = semantics.True
			}
			if nv {
				require.False(t, tv)
				got = semantics.Null
			}
			require.Equal(t, want[i], got)
		}
	}
	for a := 0; a < 27; a++ {
		p, pt := makeOutcomes(a)
		nt := pt
		for i, v := range nt {
			if v == semantics.False {
				nt[i] = semantics.True
			} else if v == semantics.True {
				nt[i] = semantics.False
			}
		}
		check(p.negate(), nt)
		for b := 0; b < 27; b++ {
			q, qt := makeOutcomes(b)
			for _, op := range []expressions.LogicalOperator{expressions.And, expressions.Or} {
				var want [3]semantics.TruthValue
				for i := range want {
					x, y := pt[i], qt[i]
					if op == expressions.And {
						if x == semantics.False || y == semantics.False {
							want[i] = semantics.False
						} else if x == semantics.Null || y == semantics.Null {
							want[i] = semantics.Null
						} else {
							want[i] = semantics.True
						}
					} else {
						if x == semantics.True || y == semantics.True {
							want[i] = semantics.True
						} else if x == semantics.Null || y == semantics.Null {
							want[i] = semantics.Null
						} else {
							want[i] = semantics.False
						}
					}
				}
				check(p.combine(op, q), want)
			}
		}
	}
}

// Exercises recursive extraction, IN deduplication/NaN handling, reference identity and ambiguous equality refusal.
func TestMembershipAndLogicalAdmission(t *testing.T) {
	typ := semantics.Float64Type
	calls := 0
	ctx := testContext(typ, []fu.OperatorType{fu.Equal, fu.LessThan}, &calls)
	extractor := NewScalarExtractor(ctx)
	x := testRef(typ.WithNullability(true), 1)
	lit := func(v float64) *expressions.LiteralExpression { return testLiteral(t, semantics.NewFloat(typ, v)) }
	in := func(target expressions.Expression, candidates ...expressions.Expression) *expressions.SpecialFormExpression {
		children := append([]expressions.Expression{target}, candidates...)
		node, err := expressions.NewSpecialFormExpression(expressions.In, children)
		require.NoError(t, err)
		return node
	}
	member := in(x, lit(0), lit(math.Copysign(0, -1)), lit(math.NaN()))
	eq := testCall(t, ctx, fu.Equal, x, lit(0))
	less := testCall(t, ctx, fu.LessThan, x, lit(1))
	yes := testLiteral(t, semantics.NewBool(semantics.BoolType, true))
	no := testLiteral(t, semantics.NewBool(semantics.BoolType, false))
	for _, tc := range []struct {
		node  expressions.Expression
		truth []semantics.TruthValue
	}{
		{member, []semantics.TruthValue{semantics.False, semantics.True, semantics.False, semantics.False, semantics.Null}},
		{testLogical(t, expressions.And, yes, member, less), []semantics.TruthValue{semantics.False, semantics.True, semantics.False, semantics.False, semantics.Null}},
		{testLogical(t, expressions.Not, member), []semantics.TruthValue{semantics.True, semantics.False, semantics.True, semantics.True, semantics.Null}},
		{testLogical(t, expressions.Or, no, member, less), []semantics.TruthValue{semantics.True, semantics.True, semantics.False, semantics.False, semantics.Null}},
		{testLogical(t, expressions.And, eq, no), []semantics.TruthValue{semantics.False, semantics.False, semantics.False, semantics.False, semantics.False}},
		{testLogical(t, expressions.Or, eq, yes), []semantics.TruthValue{semantics.True, semantics.True, semantics.True, semantics.True, semantics.True}},
	} {
		result := extractor.Extract(tc.node)
		require.Equal(t, Exact, result.Status())
		s, _ := result.Summary().Get()
		require.Same(t, tc.node.Type(), s.Type())
		values := []*semantics.Value{semantics.NewFloat(typ, -1), semantics.NewFloat(typ, 0), semantics.NewFloat(typ, 1), semantics.NewFloat(typ, math.NaN()), semantics.NewNull(x.Type())}
		for i, v := range values {
			require.Equal(t, tc.truth[i], summaryTruth(s, v))
		}
	}
	other := testRef(x.Type(), 2)
	opaque := expressions.NewOpaqueExpression(&planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}, semantics.BoolType, "unsupported")
	nullableLiteral := testLiteral(t, semantics.NewFloat(typ.WithNullability(true), 0))
	for _, node := range []expressions.Expression{opaque, yes, testLogical(t, expressions.And, yes, no), testLogical(t, expressions.Or, eq, testCall(t, ctx, fu.Equal, other, lit(0))), testLogical(t, expressions.And, no, opaque), testCall(t, ctx, fu.Equal, x, other), in(x, nullableLiteral), in(lit(0), lit(1))} {
		result := extractor.Extract(node)
		require.Equal(t, Unsupported, result.Status())
		require.Same(t, node, result.Source())
		reason, present := result.Reason().Get()
		require.True(t, present)
		require.NotEmpty(t, reason)
	}
	missing := NewScalarExtractor(fc.NewFunctionContext(fc.NewFunctionCatalog(nil), nil))
	result := missing.Extract(member)
	require.Equal(t, Unsupported, result.Status())
	ambiguous := NewScalarExtractor(testContext(typ, []fu.OperatorType{fu.Equal, fu.Equal}, &calls))
	for _, node := range []expressions.Expression{member, testLogical(t, expressions.And, no, opaque, member)} {
		result := ambiguous.Extract(node)
		require.Equal(t, Unsupported, result.Status())
		require.Same(t, node, result.Source())
	}
	require.Zero(t, calls)
}
