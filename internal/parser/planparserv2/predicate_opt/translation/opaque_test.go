package translation

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/membership/roaringfilter"
	"github.com/milvus-io/milvus/client/v3/membership/sbbf"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Preserve typed regions as owned occurrence leaves, including beneath Boolean composition.
func TestOpaqueFallback(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64, Nullable: true})
	column := &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64, Nullable: true}
	value := semantics.NewInteger(semantics.Int64Type, 18).GetGenericValue()
	for _, source := range []*planpb.Expr{
		{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: &planpb.BinaryRangeExpr{ColumnInfo: column, LowerValue: value, UpperValue: semantics.NewInteger(semantics.Int64Type, 21).GetGenericValue(), LowerInclusive: true}}},
		{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: column, Op: planpb.OpType_GreaterThan, Value: value}}},
		{Expr: &planpb.Expr_CompareExpr{CompareExpr: &planpb.CompareExpr{LeftColumnInfo: column, RightColumnInfo: column, Op: planpb.OpType_Equal}}},
	} {
		original := proto.Clone(source)
		result, err := translator.FromExpr(source, nil)
		require.NoError(t, err)
		require.Equal(t, expressions.OpaqueKind, result.Kind())
		require.True(t, result.Type().Equal(semantics.BoolTypeNullable))
		require.Empty(t, result.Children())
		another, err := translator.FromExpr(source, semantics.BoolTypeNullable)
		require.NoError(t, err)
		require.False(t, result.Equal(another))
		rebuilt, err := result.WithChildren(nil)
		require.NoError(t, err)
		require.Same(t, result, rebuilt)
		parent := &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: source}}}
		logical, err := translator.FromExpr(parent, nil)
		require.NoError(t, err)
		require.Equal(t, expressions.OpaqueKind, logical.ChildAt(0).Kind())
		source.Reset()
		exported, err := result.ToExpr()
		require.NoError(t, err)
		require.True(t, proto.Equal(original, exported))
		proto.Clone(exported).(*planpb.Expr).Reset()
		again, err := result.ToExpr()
		require.NoError(t, err)
		require.True(t, proto.Equal(original, again))
	}
}

// A supplied Type alone cannot admit deferred sampling, scoped references or unknown typing metadata.
func TestOpaqueFallbackRefusals(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64})
	rangeExpr := &planpb.BinaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64, NestedPath: []string{"x"}}, LowerValue: semantics.NewInteger(semantics.Int64Type, 1).GetGenericValue(), UpperValue: semantics.NewInteger(semantics.Int64Type, 2).GetGenericValue()}
	for _, source := range []*planpb.Expr{
		{Expr: &planpb.Expr_RandomSampleExpr{RandomSampleExpr: &planpb.RandomSampleExpr{SampleFactor: 0.5}}},
		{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: rangeExpr}},
	} {
		result, err := translator.FromExpr(source, semantics.BoolType)
		require.Nil(t, result)
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	}
	rangeExpr.ColumnInfo.NestedPath = nil
	rangeExpr.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
	result, err := translator.FromExpr(&planpb.Expr{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: rangeExpr}}, nil)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
}

// Ambiguity shares the unsupported sentinel but must propagate rather than silently becoming opaque.
func TestOpaqueFallbackPreservesCatalogFailure(t *testing.T) {
	metadata := functions.NewFunctionMetadata(functions.NewFunctionSignature([]*semantics.Type{semantics.Int64Type, semantics.Int64Type}, semantics.BoolType), "equal", utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Some(functionutils.Equal), []functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull})
	catalog := functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{
		functions.DeclarationFromMetadata(functionutils.NewFunctionName("test", "first"), metadata),
		functions.DeclarationFromMetadata(functionutils.NewFunctionName("test", "second"), metadata),
	})
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64})
	translator.functions = functioncontext.NewFunctionContext(catalog, nil)
	source := &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64}, Op: planpb.OpType_Equal, Value: semantics.NewInteger(semantics.Int64Type, 18).GetGenericValue()}}}
	result, err := translator.FromExpr(source, nil)
	require.Nil(t, result)
	var lookup *functioncontext.CatalogError
	require.ErrorAs(t, err, &lookup)
	require.Equal(t, functioncontext.AmbiguousLookup, lookup.Category())
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
}

// Preserve JSON paths and array/JSON containment without decoding operands or resolving scalar references.
func TestOpaqueJSONPredicates(t *testing.T) {
	translator := referenceTranslator(t)
	path := &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_JSON, NestedPath: []string{"a"}}
	integer := semantics.NewInteger(semantics.Int64Type, 1).GetGenericValue()
	text := &planpb.GenericValue{Val: &planpb.GenericValue_StringVal{StringVal: "x"}}
	for _, test := range []struct {
		name   string
		source *planpb.Expr
	}{
		{"exists", &planpb.Expr{Expr: &planpb.Expr_ExistsExpr{ExistsExpr: &planpb.ExistsExpr{Info: path}}}},
		{"array_contains", &planpb.Expr{Expr: &planpb.Expr_JsonContainsExpr{JsonContainsExpr: &planpb.JSONContainsExpr{
			ColumnInfo: &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64},
			Op:         planpb.JSONContainsExpr_Contains, Elements: []*planpb.GenericValue{integer}, ElementsSameType: true,
		}}}},
		{"json_contains_all", &planpb.Expr{Expr: &planpb.Expr_JsonContainsExpr{JsonContainsExpr: &planpb.JSONContainsExpr{
			ColumnInfo: path, Op: planpb.JSONContainsExpr_ContainsAll, Elements: []*planpb.GenericValue{text, integer, text},
		}}}},
		{"json_contains_any", &planpb.Expr{Expr: &planpb.Expr_JsonContainsExpr{JsonContainsExpr: &planpb.JSONContainsExpr{
			ColumnInfo: path, Op: planpb.JSONContainsExpr_ContainsAny,
			Elements: []*planpb.GenericValue{{Val: &planpb.GenericValue_ArrayVal{ArrayVal: &planpb.Array{Array: []*planpb.GenericValue{integer}}}}},
		}}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			source := proto.Clone(test.source).(*planpb.Expr)
			// Nested metadata belongs to the preserved carrier, not a transparent semantic projection.
			if node := source.GetJsonContainsExpr(); node != nil {
				node.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
			} else {
				source.GetExistsExpr().ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
			}
			original := proto.Clone(source)
			result, err := translator.FromExpr(source, semantics.BoolTypeNullable)
			require.NoError(t, err)
			require.Equal(t, expressions.OpaqueKind, result.Kind())
			require.True(t, result.Type().Equal(semantics.BoolTypeNullable))
			require.Zero(t, result.ChildCount())
			require.Empty(t, result.Children())
			require.True(t, proto.Equal(original, source))
			parent := &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: source}}}
			logical, err := translator.FromExpr(parent, nil)
			require.NoError(t, err)
			require.True(t, logical.Type().Equal(semantics.BoolTypeNullable))
			require.Equal(t, expressions.OpaqueKind, logical.ChildAt(0).Kind())
			if assertions.Enabled {
				require.Panics(t, func() { _, _ = translator.FromExpr(source, semantics.Int64Type) })
				if node := source.GetJsonContainsExpr(); node != nil {
					node.TemplateVariableName = "pending"
					require.Panics(t, func() { _, _ = translator.FromExpr(source, nil) })
					node.TemplateVariableName = ""
				}
			}
			source.IsTemplate = true
			failed, err := translator.FromExpr(source, nil)
			require.Nil(t, failed)
			require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
			source.IsTemplate = false
			source.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
			failed, err = translator.FromExpr(source, nil)
			require.Nil(t, failed)
			require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
			if node := source.GetJsonContainsExpr(); node != nil {
				node.ColumnInfo.Reset()
				if len(node.Elements) != 0 {
					node.Elements[0].Reset()
				}
			} else {
				source.GetExistsExpr().Info.Reset()
			}
			source.Reset()
			exported, err := result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(original, exported))
			proto.Clone(exported).(*planpb.Expr).Reset()
			exported, err = result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(original, exported))
		})
	}
}

// Preserve spatial payload shapes and calendar arithmetic without interpreting their operands.
func TestOpaqueSpatialAndTimestampPredicates(t *testing.T) {
	translator := referenceTranslator(t)
	geometry := &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Geometry}
	for _, test := range []struct {
		name   string
		source *planpb.Expr
	}{
		{"is_valid", &planpb.Expr{Expr: &planpb.Expr_GisfunctionFilterExpr{GisfunctionFilterExpr: &planpb.GISFunctionFilterExpr{
			ColumnInfo: geometry, Op: planpb.GISFunctionFilterExpr_STIsValid,
		}}}},
		{"within_distance", &planpb.Expr{Expr: &planpb.Expr_GisfunctionFilterExpr{GisfunctionFilterExpr: &planpb.GISFunctionFilterExpr{
			ColumnInfo: geometry, Op: planpb.GISFunctionFilterExpr_DWithin, WktString: "POINT (1 2)", Distance: 12.5,
		}}}},
		{"calendar_comparison", &planpb.Expr{Expr: &planpb.Expr_TimestamptzArithCompareExpr{TimestamptzArithCompareExpr: &planpb.TimestamptzArithCompareExpr{
			TimestamptzColumn: &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Timestamptz, Nullable: true},
			ArithOp:           planpb.ArithOpType_Sub, Interval: &planpb.Interval{Years: 1, Months: 2, Days: 3, Hours: 4, Minutes: 5, Seconds: 6},
			CompareOp: planpb.OpType_GreaterEqual, CompareValue: &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: 1735689600000000}},
		}}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			source := proto.Clone(test.source).(*planpb.Expr)
			original := proto.Clone(source)
			result, err := translator.FromExpr(source, nil)
			require.NoError(t, err)
			require.Equal(t, expressions.OpaqueKind, result.Kind())
			require.True(t, result.Type().Equal(semantics.BoolTypeNullable))
			require.Zero(t, result.ChildCount())
			require.True(t, proto.Equal(original, source))
			if node := source.GetGisfunctionFilterExpr(); node != nil {
				node.ColumnInfo.Reset()
				node.WktString = "changed"
				node.Distance = 0
			} else {
				source.GetTimestamptzArithCompareExpr().Interval.Reset()
				source.GetTimestamptzArithCompareExpr().CompareValue.Reset()
			}
			exported, err := result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(original, exported))
			proto.Clone(exported).(*planpb.Expr).Reset()
			exported, err = result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(original, exported))
		})
	}
}

// Retain materialized membership blobs as owned opaque leaves without decoding or evaluating them.
func TestOpaqueMembershipFilters(t *testing.T) {
	bloom, err := sbbf.NewBuilder(2, 0.01)
	require.NoError(t, err)
	bloom.AddInt64(-1)
	bloom.AddInt64(42)
	roaring, err := roaringfilter.Build([]int64{-1, 42})
	require.NoError(t, err)
	column := &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64}
	translator := referenceTranslator(t)
	for _, test := range []struct {
		name   string
		source *planpb.Expr
	}{
		{"bloom", &planpb.Expr{Expr: &planpb.Expr_BloomFilterExpr{BloomFilterExpr: &planpb.BloomFilterExpr{ColumnInfo: column, FilterBlob: bloom.Marshal()}}}},
		{"roaring", &planpb.Expr{Expr: &planpb.Expr_RoaringFilterExpr{RoaringFilterExpr: &planpb.RoaringFilterExpr{ColumnInfo: column, BitmapBlob: roaring}}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			source := proto.Clone(test.source).(*planpb.Expr)
			original := proto.Clone(source)
			result, err := translator.FromExpr(source, nil)
			require.NoError(t, err)
			require.Equal(t, expressions.OpaqueKind, result.Kind())
			require.True(t, result.Type().Equal(semantics.BoolTypeNullable))
			require.Zero(t, result.ChildCount())
			require.True(t, proto.Equal(original, source))
			mutate := func(expr *planpb.Expr) {
				if node := expr.GetBloomFilterExpr(); node != nil {
					node.FilterBlob[0] ^= 0xff
					node.ColumnInfo.Reset()
				} else {
					node := expr.GetRoaringFilterExpr()
					node.BitmapBlob[0] ^= 0xff
					node.ColumnInfo.Reset()
				}
			}
			mutate(source)
			exported, err := result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(original, exported))
			mutate(proto.Clone(exported).(*planpb.Expr))
			exported, err = result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(original, exported))
		})
	}
}

// Keep every quantifier and its element scope intact through Boolean composition and exports.
func TestOpaqueMatchPredicate(t *testing.T) {
	translator := referenceTranslator(t)
	for _, mode := range []planpb.MatchType{planpb.MatchType_MatchAll, planpb.MatchType_MatchAny, planpb.MatchType_MatchLeast, planpb.MatchType_MatchMost, planpb.MatchType_MatchExact} {
		t.Run(mode.String(), func(t *testing.T) {
			count := int64(0)
			if mode == planpb.MatchType_MatchLeast || mode == planpb.MatchType_MatchMost || mode == planpb.MatchType_MatchExact {
				count = 2
			}
			source := &planpb.Expr{Expr: &planpb.Expr_MatchExpr{MatchExpr: &planpb.MatchExpr{
				StructName: "items", MatchType: mode, Count: count,
				Predicate: &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{
					ColumnInfo: &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64, IsElementLevel: true, Nullable: true},
					Op:         planpb.OpType_GreaterThan, Value: semantics.NewInteger(semantics.Int64Type, 10).GetGenericValue(),
				}}},
			}}}
			original := proto.Clone(source)
			for _, expected := range []*semantics.Type{nil, semantics.BoolType, semantics.BoolTypeNullable} {
				result, err := translator.FromExpr(source, expected)
				require.NoError(t, err)
				require.Equal(t, expressions.OpaqueKind, result.Kind())
				require.True(t, result.Type().Equal(semantics.BoolTypeNullable))
				require.Empty(t, result.Children())
			}
			parent := &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: source}}}
			result, err := translator.FromExpr(parent, nil)
			require.NoError(t, err)
			require.True(t, result.Type().Equal(semantics.BoolTypeNullable))
			source.GetMatchExpr().Predicate.GetUnaryRangeExpr().ColumnInfo.Reset()
			source.GetMatchExpr().Count = 99
			source.GetMatchExpr().StructName = "changed"
			exported, err := result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(original, exported.GetUnaryExpr().Child))
			proto.Clone(exported).(*planpb.Expr).GetUnaryExpr().Child.GetMatchExpr().Predicate.Reset()
			exported, err = result.ToExpr()
			require.NoError(t, err)
			require.True(t, proto.Equal(original, exported.GetUnaryExpr().Child))
		})
	}
}
