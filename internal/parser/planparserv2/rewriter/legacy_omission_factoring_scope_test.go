package rewriter_test

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/rewriter"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Separates accepted reduction, accepted opaque preservation and whole-attempt refusal.
func TestLegacyOmissionFactoringScopeCoverage(t *testing.T) {
	fields := []*schemapb.FieldSchema{
		{FieldID: 100, Name: "x", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: 101, Name: "a", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: 102, Name: "b", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: 103, Name: "j", DataType: schemapb.DataType_JSON, Nullable: true},
		{FieldID: 104, Name: "s", DataType: schemapb.DataType_String, Nullable: true},
		{FieldID: 105, Name: "f", DataType: schemapb.DataType_Float, Nullable: true},
		{FieldID: 106, Name: "tiny", DataType: schemapb.DataType_Int8, Nullable: true},
		{FieldID: 107, Name: "text", DataType: schemapb.DataType_VarChar, Nullable: true, TypeParams: []*commonpb.KeyValuePair{{Key: "max_length", Value: "2"}}},
	}
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: fields})
	require.NoError(t, err)
	col := func(id int64) *planpb.ColumnInfo {
		return &planpb.ColumnInfo{FieldId: id, DataType: fields[id-100].DataType, Nullable: true}
	}
	iv := func(v int64) *planpb.GenericValue {
		return &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: v}}
	}
	fv := func(v float64) *planpb.GenericValue {
		return &planpb.GenericValue{Val: &planpb.GenericValue_FloatVal{FloatVal: v}}
	}
	sv := func(v string) *planpb.GenericValue {
		return &planpb.GenericValue{Val: &planpb.GenericValue_StringVal{StringVal: v}}
	}
	eq := func(id int64, v *planpb.GenericValue) *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: col(id), Op: planpb.OpType_Equal, Value: v}}}
	}
	and := func(a, b *planpb.Expr) *planpb.Expr { return tailLogical(planpb.BinaryExpr_LogicalAnd, a, b) }
	or := func(a, b *planpb.Expr) *planpb.Expr { return tailLogical(planpb.BinaryExpr_LogicalOr, a, b) }
	f, a, b := eq(100, iv(1)), eq(101, iv(1)), eq(102, iv(1))
	source := func(f *planpb.Expr) *planpb.Expr { return or(and(f, a), and(proto.Clone(f).(*planpb.Expr), b)) }
	exists := func(path string) *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_ExistsExpr{ExistsExpr: &planpb.ExistsExpr{Info: &planpb.ColumnInfo{FieldId: 103, DataType: schemapb.DataType_JSON, NestedPath: []string{path}}}}}
	}
	nativeRange := &planpb.Expr{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: &planpb.BinaryRangeExpr{ColumnInfo: col(106), LowerValue: iv(-200), UpperValue: iv(100), LowerInclusive: true, UpperInclusive: true}}}
	for _, tc := range []struct {
		name          string
		factor, input *planpb.Expr
		copies        int
		refused       bool
	}{
		{"scalar", f, source(f), 1, false},
		{"exists_residual", f, or(and(f, exists("a")), and(proto.Clone(f).(*planpb.Expr), exists("b"))), 1, false},
		{"legacy_string", eq(104, sv("a")), source(eq(104, sv("a"))), 2, true},
		{"exact_float32", eq(105, fv(1.5)), source(eq(105, fv(1.5))), 1, false},
		{"narrowing_float32", eq(105, fv(0.1)), source(eq(105, fv(0.1))), 2, true},
		{"integer_width", eq(106, iv(200)), source(eq(106, iv(200))), 2, true},
		{"varchar_bound", eq(107, sv("long")), source(eq(107, sv("long"))), 2, true},
		{"native_range", nativeRange, source(nativeRange), 2, false},
		{"sampling_body", f, &planpb.Expr{Expr: &planpb.Expr_RandomSampleExpr{RandomSampleExpr: &planpb.RandomSampleExpr{SampleFactor: 0.5, Predicate: source(f)}}}, 2, false},
		{"element_document", f, &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{StructName: "items", ElementExpr: &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 200, DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64, IsElementLevel: true}, Op: planpb.OpType_Equal, Value: iv(1)}}}, Predicate: source(f)}}}, 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			omissionConfig(t)(true, false)
			original := proto.Clone(tc.input)
			baseline := rewriter.RewriteExpr(proto.Clone(tc.input).(*planpb.Expr))
			hooks := rewriter.OmitLegacyRulesForTest(t, "factor_or", "factor_and")
			omitted := rewriter.RewriteExpr(proto.Clone(tc.input).(*planpb.Expr))
			require.Positive(t, hooks["factor_or"]+hooks["factor_and"])
			// Native scalar simplification can already remove impossible out-of-width equalities.
			// Check the raw optimizer boundary too, independently of that retained legacy prefix.
			validated := 0
			result, err := builtin.Optimize(tc.input, helper, func(*planpb.Expr) error { validated++; return nil })
			if tc.refused {
				require.Nil(t, result)
				require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
				require.Zero(t, validated)
				require.Same(t, tc.input, builtin.Apply(tc.input, helper, func(*planpb.Expr) error { t.Fatal("refused input reached validation"); return nil }))
			} else {
				require.NoError(t, err)
				require.Equal(t, 1, validated)
				require.Equal(t, tc.copies, countScopePredicate(result, tc.factor))
				served, err := builtin.Optimize(omitted, helper, func(*planpb.Expr) error { return nil })
				require.NoError(t, err)
				require.Equal(t, tc.copies, countScopePredicate(served, tc.factor))
				require.Equal(t, 1, countScopePredicate(baseline, tc.factor))
			}
			require.True(t, proto.Equal(original, tc.input))
		})
	}
}

// Includes wrapper bodies when counting native predicate occurrences.
func countScopePredicate(root, needle *planpb.Expr) int {
	count := 0
	var visit func(protoreflect.Message)
	visit = func(m protoreflect.Message) {
		if e, ok := m.Interface().(*planpb.Expr); ok && proto.Equal(e, needle) {
			count++
			return
		}
		m.Range(func(f protoreflect.FieldDescriptor, v protoreflect.Value) bool {
			if f.Message() == nil {
				return true
			}
			if f.IsList() {
				for i := 0; i < v.List().Len(); i++ {
					visit(v.List().Get(i).Message())
				}
			} else {
				visit(v.Message())
			}
			return true
		})
	}
	visit(root.ProtoReflect())
	return count
}
