package rewriter_test

import (
	"fmt"
	"math"
	"math/big"
	"math/rand"
	"sort"
	"strings"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	parser "github.com/milvus-io/milvus/internal/parser/planparserv2"
	extraction "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/fact_extraction"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/reconstruction"
	cr "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter"
	merge "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/domain_merge_rewriter"
	scoped "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/concrete_rewriter/scoped_contextual_rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	typedrewriter "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/translation"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/rewriter"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Flattening is preparation, not credited as a DomainMerge reduction. No scoped,
// factoring or Boolean-cleanup pass can mask missing DomainMerge coverage here.
func omissionDomainMerge(t *testing.T, source *planpb.Expr, schema *typeutil.SchemaHelper) (*planpb.Expr, bool) {
	t.Helper()
	snapshot := proto.Clone(source)
	context := runtime.SharedFunctionContext()
	root, err := translation.NewTranslator(schema, context).FromExpr(source, nil)
	require.NoError(t, err)
	require.NoError(t, expressions.CheckSanity(root))
	flat, err := typedrewriter.NewExpressionTreeRewriter[struct{}](cr.NewLogicalFlatteningRewriter()).Rewrite(root, struct{}{})
	require.NoError(t, err)
	merged, err := typedrewriter.NewExpressionTreeRewriter[struct{}](merge.NewDomainMergeRewriter(context)).Rewrite(flat, struct{}{})
	require.NoError(t, err)
	require.True(t, flat.Type().Equal(merged.Type()))
	require.NoError(t, expressions.CheckSanity(merged))
	before, after := reconstruction.MeasureExpression(flat), reconstruction.MeasureExpression(merged)
	changed := !flat.Equal(merged)
	if changed {
		require.True(t, after.NodeCount < before.NodeCount || after.NodeCount == before.NodeCount && after.NodeCount-after.LiteralOccurrences < before.NodeCount-before.LiteralOccurrences, "DomainMerge must reduce typed structure")
	}
	result, err := merged.ToExpr()
	require.NoError(t, err)
	require.True(t, proto.Equal(snapshot, source), "standalone merge mutated input")
	return result, changed
}

func scalarOmissionGroups() map[string][]string {
	discrete := []string{"C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08"}
	ranges := []string{"C09", "C10", "C11", "C12", "C13"}
	return map[string][]string{"discrete": discrete, "range": ranges, "all": append(append([]string{}, discrete...), ranges...)}
}

// ---------------------------------------------------------------------------
// Three-valued oracle
//
// The oracle evaluates a planpb predicate against one row with SQL/Kleene
// semantics, which is what segcore's ConjunctExpr (AND/OR) and
// ThreeValuedLogicOp::Not implement. A NULL column makes a comparison UNKNOWN.
// Comparing the full TRUE/FALSE/UNKNOWN value (not only the rows that pass a
// WHERE) is what makes an equivalence safe under an outer NOT.
// Floating comparisons follow IEEE semantics and IN uses equality. This oracle
// intentionally does not model the native binary-search NaN membership bug.
// ---------------------------------------------------------------------------

type tri int8

const (
	triFalse tri = iota
	triTrue
	triUnknown
)

func (v tri) String() string {
	return [...]string{"FALSE", "TRUE", "UNKNOWN"}[v]
}

func triAnd(a, b tri) tri {
	if a == triFalse || b == triFalse {
		return triFalse
	}
	if a == triTrue && b == triTrue {
		return triTrue
	}
	return triUnknown
}

func triOr(a, b tri) tri {
	if a == triTrue || b == triTrue {
		return triTrue
	}
	if a == triFalse && b == triFalse {
		return triFalse
	}
	return triUnknown
}

func triNot(a tri) tri {
	switch a {
	case triTrue:
		return triFalse
	case triFalse:
		return triTrue
	}
	return triUnknown
}

func boolTri(b bool) tri {
	if b {
		return triTrue
	}
	return triFalse
}

// Rows map field IDs to scalar values or JSON objects (map[string]any).
// Missing or nil entries are NULL.
type oracleRow map[int64]any

// compareLiteral returns -1/0/1 comparing a row value with a literal.
func compareLiteral(t testing.TB, v any, lit *planpb.GenericValue) int {
	cmpFloat := func(a, b float64) int {
		switch {
		case a < b:
			return -1
		case a > b:
			return 1
		}
		return 0
	}
	switch x := v.(type) {
	case int64:
		switch l := lit.GetVal().(type) {
		case *planpb.GenericValue_Int64Val:
			switch {
			case x < l.Int64Val:
				return -1
			case x > l.Int64Val:
				return 1
			}
			return 0
		case *planpb.GenericValue_FloatVal:
			if math.IsInf(l.FloatVal, 0) {
				return -int(math.Copysign(1, l.FloatVal))
			}
			return new(big.Rat).SetInt64(x).Cmp(new(big.Rat).SetFloat64(l.FloatVal))
		}
	case float32:
		if l, ok := lit.GetVal().(*planpb.GenericValue_FloatVal); ok {
			return cmpFloat(float64(x), float64(float32(l.FloatVal)))
		}
	case float64:
		switch l := lit.GetVal().(type) {
		case *planpb.GenericValue_Int64Val:
			if math.IsInf(x, 0) {
				return int(math.Copysign(1, x))
			}
			return new(big.Rat).SetFloat64(x).Cmp(new(big.Rat).SetInt64(l.Int64Val))
		case *planpb.GenericValue_FloatVal:
			return cmpFloat(x, l.FloatVal)
		}
	case string:
		if l, ok := lit.GetVal().(*planpb.GenericValue_StringVal); ok {
			return strings.Compare(x, l.StringVal)
		}
	case bool:
		if l, ok := lit.GetVal().(*planpb.GenericValue_BoolVal); ok {
			if x == l.BoolVal {
				return 0
			}
			if !x {
				return -1
			}
			return 1
		}
	}
	t.Fatalf("oracle: cannot compare %T with literal %v", v, lit)
	return 0
}

func evalCompare(t testing.TB, op planpb.OpType, v any, lit *planpb.GenericValue) tri {
	// IEEE unordered comparisons are false except !=. Do not derive equality
	// from !(a < b) && !(a > b): that would make NaN match every IN entry.
	rowFloat, rowIsFloat := v.(float64)
	if rowIsFloat && math.IsNaN(rowFloat) || math.IsNaN(lit.GetFloatVal()) {
		return boolTri(op == planpb.OpType_NotEqual)
	}
	if op == planpb.OpType_PrefixMatch {
		return boolTri(strings.HasPrefix(v.(string), lit.GetStringVal()))
	}
	c := compareLiteral(t, v, lit)
	switch op {
	case planpb.OpType_GreaterThan:
		return boolTri(c > 0)
	case planpb.OpType_GreaterEqual:
		return boolTri(c >= 0)
	case planpb.OpType_LessThan:
		return boolTri(c < 0)
	case planpb.OpType_LessEqual:
		return boolTri(c <= 0)
	case planpb.OpType_Equal:
		return boolTri(c == 0)
	case planpb.OpType_NotEqual:
		return boolTri(c != 0)
	}
	t.Fatalf("oracle: unsupported op %v", op)
	return triUnknown
}

// JSON path access and contextual type checks are independent of inference and sets.
func oracleColumnValue(row oracleRow, column *planpb.ColumnInfo) any {
	value := row[column.GetFieldId()]
	if column.GetDataType() == schemapb.DataType_JSON {
		for _, key := range column.GetNestedPath() {
			object, ok := value.(map[string]any)
			if !ok {
				return nil
			}
			value = object[key]
		}
	}
	return value
}

func evalColumnCompare(t testing.TB, column *planpb.ColumnInfo, op planpb.OpType, value any, literal *planpb.GenericValue) tri {
	if value == nil {
		return triUnknown
	}
	if column.GetDataType() == schemapb.DataType_JSON {
		compatible := false
		switch value.(type) {
		case int64, float64:
			switch literal.GetVal().(type) {
			case *planpb.GenericValue_Int64Val, *planpb.GenericValue_FloatVal:
				compatible = true
			}
		case string:
			_, compatible = literal.GetVal().(*planpb.GenericValue_StringVal)
		case bool:
			_, compatible = literal.GetVal().(*planpb.GenericValue_BoolVal)
		}
		if !compatible {
			return triUnknown
		}
	}
	return evalCompare(t, op, value, literal)
}

// evalOracle evaluates e on row.
func evalOracle(t testing.TB, e *planpb.Expr, row oracleRow, counter *int) tri {
	leaf := func() {
		if counter != nil {
			*counter++
		}
	}
	switch real := e.GetExpr().(type) {
	case *planpb.Expr_AlwaysTrueExpr:
		return triTrue
	case *planpb.Expr_ValueExpr:
		return boolTri(real.ValueExpr.GetValue().GetBoolVal())
	case *planpb.Expr_UnaryExpr:
		if real.UnaryExpr.GetOp() != planpb.UnaryExpr_Not {
			t.Fatalf("oracle: unsupported unary op %v", real.UnaryExpr.GetOp())
		}
		return triNot(evalOracle(t, real.UnaryExpr.GetChild(), row, counter))
	case *planpb.Expr_BinaryExpr:
		l := evalOracle(t, real.BinaryExpr.GetLeft(), row, counter)
		switch real.BinaryExpr.GetOp() {
		case planpb.BinaryExpr_LogicalAnd:
			if l == triFalse {
				return l
			}
			return triAnd(l, evalOracle(t, real.BinaryExpr.GetRight(), row, counter))
		case planpb.BinaryExpr_LogicalOr:
			if l == triTrue {
				return l
			}
			return triOr(l, evalOracle(t, real.BinaryExpr.GetRight(), row, counter))
		}
		t.Fatalf("oracle: unsupported binary op %v", real.BinaryExpr.GetOp())
	case *planpb.Expr_UnaryRangeExpr:
		leaf()
		u := real.UnaryRangeExpr
		v := oracleColumnValue(row, u.GetColumnInfo())
		if v == nil {
			return triUnknown
		}
		return evalColumnCompare(t, u.GetColumnInfo(), u.GetOp(), v, u.GetValue())
	case *planpb.Expr_BinaryRangeExpr:
		leaf()
		b := real.BinaryRangeExpr
		v := oracleColumnValue(row, b.GetColumnInfo())
		if v == nil {
			return triUnknown
		}
		lo, hi := planpb.OpType_GreaterThan, planpb.OpType_LessThan
		if b.GetLowerInclusive() {
			lo = planpb.OpType_GreaterEqual
		}
		if b.GetUpperInclusive() {
			hi = planpb.OpType_LessEqual
		}
		return triAnd(evalColumnCompare(t, b.GetColumnInfo(), lo, v, b.GetLowerValue()), evalColumnCompare(t, b.GetColumnInfo(), hi, v, b.GetUpperValue()))
	case *planpb.Expr_TermExpr:
		leaf()
		te := real.TermExpr
		v := oracleColumnValue(row, te.GetColumnInfo())
		if v == nil {
			return triUnknown
		}
		result := triFalse
		for _, val := range te.GetValues() {
			result = triOr(result, evalColumnCompare(t, te.GetColumnInfo(), planpb.OpType_Equal, v, val))
		}
		return result
	case *planpb.Expr_NullExpr:
		leaf()
		isNull := row[real.NullExpr.GetColumnInfo().GetFieldId()] == nil
		if real.NullExpr.GetOp() == planpb.NullExpr_IsNull {
			return boolTri(isNull)
		}
		return boolTri(!isNull)
	}
	t.Fatalf("oracle: unsupported expression %T", e.GetExpr())
	return triUnknown
}

// evalCounting evaluates e on row like segcore with expression optimization
// enabled and counts the leaf predicates it runs. ConjunctExpr evaluates the
// operands of a flattened AND/OR chain with column predicates before nested
// conjunctions (ReorderConjunctExpr) and stops a row once AND is FALSE or OR is
// TRUE.
func evalCounting(t testing.TB, e *planpb.Expr, row oracleRow, counter *int) tri {
	be := e.GetBinaryExpr()
	if be == nil {
		if ue := e.GetUnaryExpr(); ue != nil && ue.GetOp() == planpb.UnaryExpr_Not {
			return triNot(evalCounting(t, ue.GetChild(), row, counter))
		}
		return evalOracle(t, e, row, counter)
	}
	var operands, nested []*planpb.Expr
	var collect func(*planpb.Expr)
	collect = func(x *planpb.Expr) {
		if xb := x.GetBinaryExpr(); xb != nil && xb.GetOp() == be.GetOp() {
			collect(xb.GetLeft())
			collect(xb.GetRight())
			return
		}
		if x.GetBinaryExpr() != nil || x.GetUnaryExpr() != nil {
			nested = append(nested, x)
		} else {
			operands = append(operands, x)
		}
	}
	collect(e)
	isAnd := be.GetOp() == planpb.BinaryExpr_LogicalAnd
	acc := triTrue
	if !isAnd {
		acc = triFalse
	}
	for _, x := range append(operands, nested...) {
		v := evalCounting(t, x, row, counter)
		if isAnd {
			acc = triAnd(acc, v)
			if acc == triFalse {
				return acc
			}
		} else {
			acc = triOr(acc, v)
			if acc == triTrue {
				return acc
			}
		}
	}
	return acc
}

// enumerateRows returns the cartesian product of the per-field domains.
func enumerateRows(fields []int64, domains map[int64][]any) []oracleRow {
	rows := []oracleRow{{}}
	for _, f := range fields {
		next := make([]oracleRow, 0, len(rows)*len(domains[f]))
		for _, r := range rows {
			for _, v := range domains[f] {
				nr := make(oracleRow, len(r)+1)
				for k, x := range r {
					nr[k] = x
				}
				nr[f] = v
				next = append(next, nr)
			}
		}
		rows = next
	}
	return rows
}

// requireSameThreeValued checks original and rewritten agree on every row,
// and that NOT of each agrees as well.
func requireSameThreeValued(t testing.TB, original, rewritten *planpb.Expr, rows []oracleRow, msg string) {
	for _, row := range rows {
		want := evalOracle(t, original, row, nil)
		got := evalOracle(t, rewritten, row, nil)
		if want != got {
			t.Fatalf("%s: row %v: original=%v rewritten=%v", msg, row, want, got)
		}
		if reordered := evalCounting(t, rewritten, row, nil); reordered != got {
			t.Fatalf("%s: row %v: reordered evaluation %v differs from %v", msg, row, reordered, got)
		}
	}
}

func countNodes(e *planpb.Expr) int {
	if e == nil {
		return 0
	}
	n := 1
	switch real := e.GetExpr().(type) {
	case *planpb.Expr_BinaryExpr:
		n += countNodes(real.BinaryExpr.GetLeft()) + countNodes(real.BinaryExpr.GetRight())
	case *planpb.Expr_UnaryExpr:
		n += countNodes(real.UnaryExpr.GetChild())
	}
	return n
}

// countEqual counts subtrees of e that are proto-equal to target.
func countEqual(e, target *planpb.Expr) int {
	if e == nil {
		return 0
	}
	n := 0
	if proto.Equal(e, target) {
		n++
	}
	switch real := e.GetExpr().(type) {
	case *planpb.Expr_BinaryExpr:
		n += countEqual(real.BinaryExpr.GetLeft(), target) + countEqual(real.BinaryExpr.GetRight(), target)
	case *planpb.Expr_UnaryExpr:
		n += countEqual(real.UnaryExpr.GetChild(), target)
	}
	return n
}

// Build schema metadata for the valid synthetic fixtures used by the migrated tests.
func factoringFixtureSchema(t testing.TB, source *planpb.Expr) *typeutil.SchemaHelper {
	t.Helper()
	columns := map[int64]*planpb.ColumnInfo{}
	var visit func(protoreflect.Message)
	visit = func(m protoreflect.Message) {
		if c, ok := m.Interface().(*planpb.ColumnInfo); ok {
			columns[c.FieldId] = c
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
	visit(source.ProtoReflect())
	ids := make([]int64, 0, len(columns))
	for id := range columns {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	schema := &schemapb.CollectionSchema{}
	for _, id := range ids {
		c := columns[id]
		field := &schemapb.FieldSchema{FieldID: id, Name: fmt.Sprintf("field_%d", id), DataType: c.DataType, Nullable: c.Nullable, ElementType: c.ElementType, IsPrimaryKey: c.IsPrimaryKey, AutoID: c.IsAutoID, IsPartitionKey: c.IsPartitionKey, IsClusteringKey: c.IsClusteringKey}
		if c.DataType == schemapb.DataType_VarChar {
			field.TypeParams = []*commonpb.KeyValuePair{{Key: "max_length", Value: "65535"}}
		}
		schema.Fields = append(schema.Fields, field)
	}
	helper, err := typeutil.CreateSchemaHelper(schema)
	require.NoError(t, err)
	return helper
}

// Exercise the production prefix (which no longer factors), followed by an
// explicitly accepted built-in attempt. A fallback cannot masquerade as success.
func rewriteClone(t testing.TB, e *planpb.Expr, optimize bool, refused ...bool) *planpb.Expr {
	t.Helper()
	before := proto.Clone(e)
	prefix := rewriter.RewriteExprWithConfig(proto.Clone(e).(*planpb.Expr), true)
	if !optimize {
		return prefix
	}
	snapshot := proto.Clone(prefix)
	validated := 0
	candidate, err := builtin.Optimize(prefix, factoringFixtureSchema(t, prefix), func(*planpb.Expr) error { validated++; return nil })
	if len(refused) > 0 && refused[0] {
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
		require.Nil(t, candidate)
		require.Zero(t, validated)
		require.True(t, proto.Equal(snapshot, prefix))
		require.Same(t, prefix, builtin.Apply(prefix, factoringFixtureSchema(t, prefix), func(*planpb.Expr) error { t.Fatal("refused fixture reached validation"); return nil }))
		return prefix
	}
	require.NoError(t, err)
	require.Equal(t, 1, validated)
	require.NotNil(t, candidate)
	require.True(t, proto.Equal(snapshot, prefix))
	require.True(t, proto.Equal(before, e))
	return candidate
}

// ---------------------------------------------------------------------------
// Schema and parser helpers
// ---------------------------------------------------------------------------

const (
	cfTenant int64 = 101
	cfPrice  int64 = 102
	cfRating int64 = 103
	cfName   int64 = 104
	cfFlag   int64 = 105
	cfPlain  int64 = 109
)

func buildSchemaHelperForCommonFactor(t testing.TB) *typeutil.SchemaHelper {
	fields := []*schemapb.FieldSchema{
		{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		{FieldID: cfTenant, Name: "tenant", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: cfPrice, Name: "price", DataType: schemapb.DataType_Double, Nullable: true},
		{FieldID: cfRating, Name: "rating", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: cfName, Name: "name", DataType: schemapb.DataType_VarChar, Nullable: true, TypeParams: []*commonpb.KeyValuePair{
			{Key: "max_length", Value: "64"},
			{Key: "enable_match", Value: "True"},
			{Key: "enable_analyzer", Value: "True"},
		}},
		{FieldID: cfFlag, Name: "flag", DataType: schemapb.DataType_Bool, Nullable: true},
		{FieldID: 106, Name: "JSONField", DataType: schemapb.DataType_JSON},
		{FieldID: 107, Name: "$meta", DataType: schemapb.DataType_JSON, IsDynamic: true},
		{FieldID: 108, Name: "ArrayInt", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64, TypeParams: []*commonpb.KeyValuePair{{Key: "max_capacity", Value: "8"}}},
		{FieldID: cfPlain, Name: "plain", DataType: schemapb.DataType_Int64},
	}
	schema := &schemapb.CollectionSchema{
		Name:               "common_factor_test",
		Fields:             fields,
		EnableDynamicField: true,
	}
	helper, err := typeutil.CreateSchemaHelper(schema)
	require.NoError(t, err)
	return helper
}

// parseRaw parses an expression without running the rewriter, so the result
// is the unmodified tree used as the differential baseline.
func parseRaw(t testing.TB, helper *typeutil.SchemaHelper, expr string) *planpb.Expr {
	e, err := parser.ParseExprTemplate(helper, expr, nil)
	require.NoError(t, err, expr)
	return e
}

func commonFactorRows() []oracleRow {
	fields := []int64{cfTenant, cfPrice, cfRating, cfName, cfFlag, cfPlain}
	domains := map[int64][]any{
		cfTenant: {nil, int64(7), int64(8)},
		cfPrice:  {nil, 50.0, 150.0},
		cfRating: {nil, int64(3), int64(5)},
		cfName:   {nil, "a", "b"},
		cfFlag:   {nil, true, false},
		cfPlain:  {int64(1), int64(2)},
	}
	return enumerateRows(fields, domains)
}

// ---------------------------------------------------------------------------
// Parser-based cases
// ---------------------------------------------------------------------------

// countEqualIgnoringTemplates is countEqual with template variable names and
// flags cleared on both sides.
func countEqualIgnoringTemplates(e, target *planpb.Expr) int {
	strip := func(x *planpb.Expr) *planpb.Expr {
		x = proto.Clone(x).(*planpb.Expr)
		var walk func(*planpb.Expr)
		walk = func(n *planpb.Expr) {
			if n == nil {
				return
			}
			n.IsTemplate = false
			switch real := n.GetExpr().(type) {
			case *planpb.Expr_UnaryRangeExpr:
				real.UnaryRangeExpr.TemplateVariableName = ""
			case *planpb.Expr_BinaryRangeExpr:
				real.BinaryRangeExpr.LowerTemplateVariableName = ""
				real.BinaryRangeExpr.UpperTemplateVariableName = ""
			case *planpb.Expr_TermExpr:
				real.TermExpr.TemplateVariableName = ""
			case *planpb.Expr_BinaryExpr:
				walk(real.BinaryExpr.GetLeft())
				walk(real.BinaryExpr.GetRight())
			case *planpb.Expr_UnaryExpr:
				walk(real.UnaryExpr.GetChild())
			}
		}
		walk(x)
		return x
	}
	return countEqual(strip(e), strip(target))
}

// ---------------------------------------------------------------------------
// Directly constructed trees
// ---------------------------------------------------------------------------

func i64Val(v int64) *planpb.GenericValue {
	return &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: v}}
}

func f64Val(v float64) *planpb.GenericValue {
	return &planpb.GenericValue{Val: &planpb.GenericValue_FloatVal{FloatVal: v}}
}

func strVal(v string) *planpb.GenericValue {
	return &planpb.GenericValue{Val: &planpb.GenericValue_StringVal{StringVal: v}}
}

func unaryRange(col *planpb.ColumnInfo, op planpb.OpType, v *planpb.GenericValue) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{
		ColumnInfo: col, Op: op, Value: v,
	}}}
}

func eqI64(col *planpb.ColumnInfo, v int64) *planpb.Expr {
	return unaryRange(col, planpb.OpType_Equal, i64Val(v))
}

func gtI64(col *planpb.ColumnInfo, v int64) *planpb.Expr {
	return unaryRange(col, planpb.OpType_GreaterThan, i64Val(v))
}

func termI64(col *planpb.ColumnInfo, vs ...int64) *planpb.Expr {
	values := make([]*planpb.GenericValue, 0, len(vs))
	for _, v := range vs {
		values = append(values, i64Val(v))
	}
	return &planpb.Expr{Expr: &planpb.Expr_TermExpr{TermExpr: &planpb.TermExpr{ColumnInfo: col, Values: values}}}
}

func binaryRangeI64(col *planpb.ColumnInfo, lo, hi int64, loInc, hiInc bool) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: &planpb.BinaryRangeExpr{
		ColumnInfo: col, LowerValue: i64Val(lo), UpperValue: i64Val(hi), LowerInclusive: loInc, UpperInclusive: hiInc,
	}}}
}

func logical(op planpb.BinaryExpr_BinaryOp, parts ...*planpb.Expr) *planpb.Expr {
	out := parts[0]
	for _, p := range parts[1:] {
		out = &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Left: out, Right: p, Op: op}}}
	}
	return out
}

func andExpr(parts ...*planpb.Expr) *planpb.Expr {
	return logical(planpb.BinaryExpr_LogicalAnd, parts...)
}

func orExpr(parts ...*planpb.Expr) *planpb.Expr {
	return logical(planpb.BinaryExpr_LogicalOr, parts...)
}

func notExpr(e *planpb.Expr) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: e}}}
}

func nullableInt64Col(id int64) *planpb.ColumnInfo {
	return &planpb.ColumnInfo{FieldId: id, DataType: schemapb.DataType_Int64, Nullable: true}
}

// ---------------------------------------------------------------------------
// Exhaustive three-valued differential over random trees
// ---------------------------------------------------------------------------

// The atoms are on nullable int64 fields 1..4 with the domain {NULL, 0, 1, 2},
// so every leaf takes each of TRUE/FALSE/UNKNOWN on some row. For the "> 0"
// atoms alone the 4^4 rows cover all 3^4 truth assignments.
var randomFields = []int64{1, 2, 3, 4}

func randomRows() []oracleRow {
	domains := map[int64][]any{}
	for _, f := range randomFields {
		domains[f] = []any{nil, int64(0), int64(1), int64(2)}
	}
	return enumerateRows(randomFields, domains)
}

// treeGen generates random predicates over randomFields from a pool of atom
// shapes.
type treeGen struct {
	r        *rand.Rand
	atoms    []func(col *planpb.ColumnInfo) *planpb.Expr
	allowNot bool
}

var (
	atomGt0   = func(col *planpb.ColumnInfo) *planpb.Expr { return gtI64(col, 0) }
	atomGt1   = func(col *planpb.ColumnInfo) *planpb.Expr { return gtI64(col, 1) }
	atomEq1   = func(col *planpb.ColumnInfo) *planpb.Expr { return eqI64(col, 1) }
	atomNe1   = func(col *planpb.ColumnInfo) *planpb.Expr { return unaryRange(col, planpb.OpType_NotEqual, i64Val(1)) }
	atomIn21  = func(col *planpb.ColumnInfo) *planpb.Expr { return termI64(col, 2, 1) }
	atomRange = func(col *planpb.ColumnInfo) *planpb.Expr { return binaryRangeI64(col, 0, 2, false, true) }
)

func (g *treeGen) atom() *planpb.Expr {
	col := nullableInt64Col(randomFields[g.r.Intn(len(randomFields))])
	return g.atoms[g.r.Intn(len(g.atoms))](col)
}

func (g *treeGen) tree(depth int) *planpb.Expr {
	if depth == 0 || g.r.Intn(4) == 0 {
		return g.atom()
	}
	switch g.r.Intn(5) {
	case 0:
		if g.allowNot {
			return notExpr(g.tree(depth - 1))
		}
		return g.atom()
	case 1, 2:
		parts := make([]*planpb.Expr, 2+g.r.Intn(3))
		for i := range parts {
			parts[i] = g.tree(depth - 1)
		}
		return andExpr(parts...)
	default:
		return g.factorable(depth - 1)
	}
}

// factorable builds an OR of AND branches that share a common set of atoms
// (with optional repeats, absorption branches, nested subtrees and a branch
// that blocks factoring).
func (g *treeGen) factorable(depth int) *planpb.Expr {
	r := g.r
	common := make([]*planpb.Expr, 1+r.Intn(2))
	for i := range common {
		common[i] = g.atom()
	}
	branches := make([]*planpb.Expr, 2+r.Intn(3))
	for i := range branches {
		var conj []*planpb.Expr
		for _, c := range common {
			conj = append(conj, proto.Clone(c).(*planpb.Expr))
			if r.Intn(5) == 0 {
				conj = append(conj, proto.Clone(c).(*planpb.Expr))
			}
		}
		extra := r.Intn(3)
		if r.Intn(6) == 0 {
			extra = 0
		}
		for j := 0; j < extra; j++ {
			if depth > 0 && r.Intn(3) == 0 {
				conj = append(conj, g.tree(depth-1))
			} else {
				conj = append(conj, g.atom())
			}
		}
		r.Shuffle(len(conj), func(a, b int) { conj[a], conj[b] = conj[b], conj[a] })
		branches[i] = andExpr(conj...)
	}
	if r.Intn(5) == 0 {
		branches = append(branches, g.atom())
	}
	return orExpr(branches...)
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

// commonFactorBenchExpr builds an OR of n branches. Field 1 is the tenant,
// fields 10.. are per-branch residual columns.
//   - common:    (tenant == 7 AND r_i > i) OR ...
//   - nocommon:  (tenant == i AND r_i > i) OR ...
//   - selective: (tenant IN [0..9] AND status == 1 AND r_i == i) OR ...
//   - large:     n branches of 8 conjuncts, 3 of them shared
func commonFactorBenchExpr(kind string, n int) *planpb.Expr {
	tenant := nullableInt64Col(1)
	status := nullableInt64Col(2)
	branches := make([]*planpb.Expr, n)
	for i := 0; i < n; i++ {
		residual := nullableInt64Col(int64(10 + i))
		switch kind {
		case "common":
			branches[i] = andExpr(eqI64(tenant, 7), gtI64(residual, int64(i)))
		case "nocommon":
			branches[i] = andExpr(eqI64(tenant, int64(i)), gtI64(residual, int64(i)))
		case "selective":
			branches[i] = andExpr(termI64(tenant, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9), eqI64(status, 1), eqI64(residual, int64(i)))
		case "large":
			conj := []*planpb.Expr{eqI64(tenant, 7), eqI64(status, 1), gtI64(nullableInt64Col(3), 0)}
			for j := 0; j < 5; j++ {
				conj = append(conj, gtI64(nullableInt64Col(int64(100+i*5+j)), int64(j)))
			}
			branches[i] = andExpr(conj...)
		}
	}
	return orExpr(branches...)
}

func commonFactorBenchRows(n int) []oracleRow {
	r := rand.New(rand.NewSource(1))
	rows := make([]oracleRow, n)
	for i := range rows {
		row := oracleRow{}
		for _, f := range []int64{1, 2, 3} {
			if r.Intn(10) != 0 {
				row[f] = int64(r.Intn(10))
			}
		}
		for f := int64(10); f < 500; f++ {
			if r.Intn(10) != 0 {
				row[f] = int64(r.Intn(64))
			}
		}
		rows[i] = row
	}
	return rows
}

// buildSchemaHelperForIssue54692 mirrors the collection of issue #54692.
func buildSchemaHelperForIssue54692(t testing.TB) *typeutil.SchemaHelper {
	fields := []*schemapb.FieldSchema{
		{FieldID: 100, Name: "id", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		{FieldID: 101, Name: "tenant", DataType: schemapb.DataType_Int64},
		{FieldID: 102, Name: "level", DataType: schemapb.DataType_Int64},
		{FieldID: 103, Name: "category", DataType: schemapb.DataType_Int64},
		{FieldID: 104, Name: "category5", DataType: schemapb.DataType_Int64},
		{FieldID: 105, Name: "age", DataType: schemapb.DataType_Int64},
	}
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Name: "issue_54692", Fields: fields})
	require.NoError(t, err)
	return helper
}

// cnfFactorable builds an AND of OR clauses, most of which share a common set
// of atoms (with repeats, absorbing atoms, nested subtrees and conjuncts that
// share nothing).
func (g *treeGen) cnfFactorable(depth int) *planpb.Expr {
	r := g.r
	common := make([]*planpb.Expr, 1+r.Intn(2))
	for i := range common {
		common[i] = g.atom()
	}
	clauses := make([]*planpb.Expr, 2+r.Intn(3))
	for i := range clauses {
		var disj []*planpb.Expr
		for _, c := range common {
			disj = append(disj, proto.Clone(c).(*planpb.Expr))
			if r.Intn(5) == 0 {
				disj = append(disj, proto.Clone(c).(*planpb.Expr))
			}
		}
		extra := r.Intn(3)
		if r.Intn(6) == 0 {
			extra = 0
		}
		for j := 0; j < extra; j++ {
			if depth > 0 && r.Intn(3) == 0 {
				disj = append(disj, g.tree(depth-1))
			} else {
				disj = append(disj, g.atom())
			}
		}
		r.Shuffle(len(disj), func(a, b int) { disj[a], disj[b] = disj[b], disj[a] })
		clauses[i] = orExpr(disj...)
	}
	for r.Intn(3) == 0 {
		// A conjunct that may share nothing with the group.
		clauses = append(clauses, orExpr(g.atom(), g.atom()))
	}
	if r.Intn(5) == 0 {
		clauses = append(clauses, g.atom())
	}
	r.Shuffle(len(clauses), func(a, b int) { clauses[a], clauses[b] = clauses[b], clauses[a] })
	return andExpr(clauses...)
}

// Compare Boolean structure modulo associativity and commutativity only. This
// independent canonicalization performs no factoring, domain merging or folding.
func factoringShape(t testing.TB, e *planpb.Expr) string {
	t.Helper()
	if b := e.GetBinaryExpr(); b != nil && (b.Op == planpb.BinaryExpr_LogicalAnd || b.Op == planpb.BinaryExpr_LogicalOr) {
		var keys []string
		var collect func(*planpb.Expr)
		collect = func(child *planpb.Expr) {
			if nested := child.GetBinaryExpr(); nested != nil && nested.Op == b.Op {
				collect(nested.Left)
				collect(nested.Right)
			} else {
				keys = append(keys, factoringShape(t, child))
			}
		}
		collect(b.Left)
		collect(b.Right)
		sort.Strings(keys)
		return fmt.Sprintf("%s%q", b.Op, keys)
	}
	if u := e.GetUnaryExpr(); u != nil {
		return fmt.Sprintf("%s(%s)", u.Op, factoringShape(t, u.Child))
	}
	data, err := proto.MarshalOptions{Deterministic: true}.Marshal(e)
	require.NoError(t, err)
	return string(data)
}

// Observe the real Optimize call and real parser validator, without substituting
// a candidate. Apply remains the serving boundary, so fallback is observable too.
func observeOmissionAttempt(t *testing.T) *omissionObservation {
	t.Helper()
	observation := &omissionObservation{}
	var original func(*planpb.Expr, *typeutil.SchemaHelper, func(*planpb.Expr) error) (*planpb.Expr, error)
	patch := mockey.Mock(builtin.Optimize).Origin(&original).To(func(source *planpb.Expr, schema *typeutil.SchemaHelper, validate func(*planpb.Expr) error) (*planpb.Expr, error) {
		observation.attempts++
		observation.source = source
		observation.snapshot = proto.Clone(source).(*planpb.Expr)
		observation.candidate, observation.err = original(source, schema, func(candidate *planpb.Expr) error {
			observation.validations++
			return validate(candidate)
		})
		return observation.candidate, observation.err
	}).Build()
	t.Cleanup(func() { patch.UnPatch() })
	return observation
}

func omissionConfig(t *testing.T) func(bool, bool) {
	t.Helper()
	params := paramtable.Get()
	legacy, builtIn := &params.CommonCfg.EnabledOptimizeExpr, &params.ProxyCfg.EnablePredicateOptimization
	oldLegacy, oldBuiltIn := legacy.GetValue(), builtIn.GetValue()
	t.Cleanup(func() {
		require.NoError(t, params.Save(legacy.Key, oldLegacy))
		require.NoError(t, params.Save(builtIn.Key, oldBuiltIn))
	})
	return func(legacyEnabled, builtInEnabled bool) {
		value := func(enabled bool) string {
			if enabled {
				return "true"
			}
			return "false"
		}
		require.NoError(t, params.Save(legacy.Key, value(legacyEnabled)))
		require.NoError(t, params.Save(builtIn.Key, value(builtInEnabled)))
	}
}

func omissionSchema(t *testing.T) *typeutil.SchemaHelper {
	t.Helper()
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 101, Name: "x", DataType: schemapb.DataType_Int64},
		{FieldID: 102, Name: "n", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: 103, Name: "j", DataType: schemapb.DataType_JSON},
		{FieldID: 104, Name: "a", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64},
	}})
	require.NoError(t, err)
	return helper
}

// Counts scalar tests, treating a two-sided range as two comparisons. This is a
// fixture assertion about simplification, not a runtime cost model.
func omissionAtomCount(e *planpb.Expr) int {
	if b := e.GetBinaryExpr(); b != nil {
		return omissionAtomCount(b.Left) + omissionAtomCount(b.Right)
	}
	if u := e.GetUnaryExpr(); u != nil {
		return omissionAtomCount(u.Child)
	}
	if e.GetAlwaysTrueExpr() != nil || e.GetValueExpr() != nil {
		return 0
	}
	if e.GetBinaryRangeExpr() != nil {
		return 2
	}
	return 1
}

func tailConstant(value bool) *planpb.Expr {
	e := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	if !value {
		return &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: e}}}
	}
	return e
}

func tailLogical(op planpb.BinaryExpr_BinaryOp, left, right *planpb.Expr) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: op, Left: left, Right: right}}}
}

func tailTruth(t *testing.T, e *planpb.Expr, atom int) int {
	t.Helper()
	if e.GetAlwaysTrueExpr() != nil {
		return 1
	}
	if u := e.GetUnaryExpr(); u != nil {
		v := tailTruth(t, u.Child, atom)
		if v < 0 {
			return v
		}
		return 1 - v
	}
	if u := e.GetUnaryRangeExpr(); u != nil {
		require.Equal(t, int64(102), u.ColumnInfo.FieldId)
		require.Equal(t, planpb.OpType_GreaterThan, u.Op)
		require.Equal(t, int64(5), u.Value.GetInt64Val())
		return atom
	}
	if b := e.GetBinaryExpr(); b != nil {
		l, r := tailTruth(t, b.Left, atom), tailTruth(t, b.Right, atom)
		if b.Op == planpb.BinaryExpr_LogicalAnd {
			if l == 0 || r == 0 {
				return 0
			}
			if l < 0 || r < 0 {
				return -1
			}
			return 1
		}
		require.Equal(t, planpb.BinaryExpr_LogicalOr, b.Op)
		if l == 1 || r == 1 {
			return 1
		}
		if l < 0 || r < 0 {
			return -1
		}
		return 0
	}
	t.Fatalf("unsupported tail oracle node %T", e.Expr)
	return 0
}

type omissionObservation struct {
	source, snapshot, candidate *planpb.Expr
	err                         error
	attempts, validations       int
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

// Check each layer independently against IEEE/equality-based truth, not native
// binary-search membership. The known downstream NaN bug is not this oracle.
func checkFloatingLogicalStages(t *testing.T, source *planpb.Expr, schema *typeutil.SchemaHelper, rows []oracleRow, want []tri, singleColumn bool) map[string]*planpb.Expr {
	t.Helper()
	snapshot := proto.Clone(source)
	context := runtime.SharedFunctionContext()
	root, err := translation.NewTranslator(schema, context).FromExpr(source, nil)
	require.NoError(t, err)
	require.NoError(t, expressions.CheckSanity(root))
	outputs := map[string]*planpb.Expr{"source": source}
	export := func(name string, candidate expressions.Expression) {
		require.True(t, root.Type().Equal(candidate.Type()), name)
		require.NoError(t, expressions.CheckSanity(candidate), name)
		for i, row := range rows {
			require.Equal(t, want[i], evalFloatingTyped(t, candidate, row), "%s typed row=%v", name, row)
		}
		result, err := candidate.ToExpr()
		if err != nil {
			// Existing export limitation: NaN membership literals may remain
			// after a standalone pass. Check their typed logical outcome above.
			require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
			require.ErrorContains(t, err, "NaN IN predicate literal is unsupported")
			return
		}
		outputs[name] = result
	}
	summary, exact := extraction.NewScalarExtractor(context).Extract(root).Summary().Get()
	require.Equal(t, singleColumn, exact, "single-column fixtures must have exact summaries")
	if exact {
		for i, row := range rows {
			truth := semantics.False
			if row[101] == nil {
				var present bool
				truth, present = summary.NullTruth().Get()
				require.True(t, present)
			} else {
				value := semantics.NewFloat(summary.Operand().Type().WithNullability(false), row[101].(float64))
				if summary.TrueSet().NonNullValues().Contains(value) {
					truth = semantics.True
				} else if summary.NullSet().NonNullValues().Contains(value) {
					truth = semantics.Null
				}
			}
			expected := map[tri]semantics.TruthValue{triFalse: semantics.False, triTrue: semantics.True, triUnknown: semantics.Null}[want[i]]
			require.Equal(t, expected, truth, "extraction row=%v", row)
		}
		if rebuilt, present := reconstruction.NewScalarReconstructor(context).Reconstruct(summary, reconstruction.CanonicalBehavior).Get(); present {
			export("reconstruction", rebuilt)
		}
	}
	flat, err := typedrewriter.NewExpressionTreeRewriter[struct{}](cr.NewLogicalFlatteningRewriter()).Rewrite(root, struct{}{})
	require.NoError(t, err)
	for name, rule := range map[string]typedrewriter.ExpressionRewriter[struct{}]{
		"domain_merge":      merge.NewDomainMergeRewriter(context),
		"scoped_contextual": scoped.NewScopedContextualRewriter(context),
	} {
		candidate, err := typedrewriter.NewExpressionTreeRewriter[struct{}](rule).Rewrite(flat, struct{}{})
		require.NoError(t, err, name)
		export(name, candidate)
	}
	validations := 0
	var validated *planpb.Expr
	candidate, err := builtin.Optimize(source, schema, func(e *planpb.Expr) error { validations++; validated = e; return nil })
	if err != nil {
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
		require.ErrorContains(t, err, "NaN IN predicate literal is unsupported")
		require.Zero(t, validations)
		require.Nil(t, candidate)
		require.Same(t, source, builtin.Apply(source, schema, func(*planpb.Expr) error { t.Fatal("refused export reached validation"); return nil }))
		outputs["fallback"] = source
	} else {
		require.Equal(t, 1, validations)
		require.Same(t, validated, candidate)
		outputs["pipeline"] = candidate
	}
	for name, result := range outputs {
		for i, row := range rows {
			require.Equal(t, want[i], evalOracle(t, result, row, nil), "%s row=%v result=%v", name, row, result)
		}
	}
	require.True(t, proto.Equal(snapshot, source), "attempt mutated source")
	return outputs
}

// Evaluate NaN-containing typed IN directly because its native export currently
// refuses. Other atoms use the independent plan oracle, never scalar summaries.
func evalFloatingTyped(t *testing.T, node expressions.Expression, row oracleRow) tri {
	t.Helper()
	if logical, ok := node.(*expressions.LogicalExpression); ok {
		if logical.Operator() == expressions.Not {
			return triNot(evalFloatingTyped(t, logical.ChildAt(0), row))
		}
		result := triTrue
		if logical.Operator() == expressions.Or {
			result = triFalse
		}
		for _, child := range logical.Children() {
			value := evalFloatingTyped(t, child, row)
			if logical.Operator() == expressions.And {
				result = triAnd(result, value)
			} else {
				result = triOr(result, value)
			}
		}
		return result
	}
	if in, ok := node.(*expressions.SpecialFormExpression); ok && in.Form() == expressions.In {
		ref, ok := in.ChildAt(0).(*expressions.ReferenceExpression)
		require.True(t, ok)
		value := row[ref.FieldID()]
		if value == nil {
			return triUnknown
		}
		for _, child := range in.Children()[1:] {
			literal, ok := child.(*expressions.LiteralExpression)
			require.True(t, ok)
			if value.(float64) == literal.Value().Float() {
				return triTrue
			}
		}
		return triFalse
	}
	plan, err := node.ToExpr()
	require.NoError(t, err)
	return evalOracle(t, plan, row, nil)
}
