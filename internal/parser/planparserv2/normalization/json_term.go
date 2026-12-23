package normalization

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/exprutil"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

var jsonTermKindOrder = []string{"bool", "int64", "float", "string", "array"}

// Splits JSON membership by value kind and lowers array-valued membership to equalities.
// These native execution requirements apply independently of optional optimization.
func normalizeTermExprs(expr *planpb.Expr) *planpb.Expr {
	if expr == nil {
		return nil
	}

	switch real := expr.GetExpr().(type) {
	case *planpb.Expr_BinaryExpr:
		real.BinaryExpr.Left = normalizeTermExprs(real.BinaryExpr.GetLeft())
		real.BinaryExpr.Right = normalizeTermExprs(real.BinaryExpr.GetRight())
		return expr
	case *planpb.Expr_UnaryExpr:
		real.UnaryExpr.Child = normalizeTermExprs(real.UnaryExpr.GetChild())
		return expr
	case *planpb.Expr_BinaryArithExpr:
		real.BinaryArithExpr.Left = normalizeTermExprs(real.BinaryArithExpr.GetLeft())
		real.BinaryArithExpr.Right = normalizeTermExprs(real.BinaryArithExpr.GetRight())
		return expr
	case *planpb.Expr_CallExpr:
		for i, parameter := range real.CallExpr.GetFunctionParameters() {
			real.CallExpr.FunctionParameters[i] = normalizeTermExprs(parameter)
		}
		return expr
	case *planpb.Expr_RandomSampleExpr:
		real.RandomSampleExpr.Predicate = normalizeTermExprs(real.RandomSampleExpr.GetPredicate())
		return expr
	case *planpb.Expr_ElementFilterExpr:
		real.ElementFilterExpr.ElementExpr = normalizeTermExprs(real.ElementFilterExpr.GetElementExpr())
		real.ElementFilterExpr.Predicate = normalizeTermExprs(real.ElementFilterExpr.GetPredicate())
		return expr
	case *planpb.Expr_MatchExpr:
		real.MatchExpr.Predicate = normalizeTermExprs(real.MatchExpr.GetPredicate())
		return expr
	case *planpb.Expr_TermExpr:
		return normalizeTermExpr(expr, real.TermExpr)
	default:
		return expr
	}
}

func normalizeTermExpr(original *planpb.Expr, term *planpb.TermExpr) *planpb.Expr {
	if term == nil || term.GetColumnInfo() == nil || term.GetIsInField() || len(term.GetValues()) == 0 {
		return original
	}

	columnInfo := term.GetColumnInfo()
	if columnInfo.GetDataType() == schemapb.DataType_Array &&
		len(columnInfo.GetNestedPath()) == 0 && !columnInfo.GetIsElementLevel() {
		parts := make([]*planpb.Expr, 0, len(term.GetValues()))
		for _, value := range term.GetValues() {
			if valueCaseWithNil(value) != "array" {
				return original
			}
			parts = append(parts, newUnaryRangeExpr(
				columnInfo, planpb.OpType_Equal, value))
		}
		return exprutil.BuildBalancedBinary(planpb.BinaryExpr_LogicalOr, parts)
	}

	if columnInfo.GetDataType() != schemapb.DataType_JSON {
		// Match segcore dispatch: struct elements use scalar scans, but
		// subscripts such as arr[0] use the array executor.
		kind := columnInfo.GetDataType()
		if columnInfo.GetIsElementLevel() {
			kind = columnInfo.GetElementType()
		}
		// SIMD tails and offset reads require sorted, unique numeric inputs.
		switch {
		case typeutil.IsIntegerType(kind) || kind == schemapb.DataType_Timestamptz:
			term.Values = sortAndDeduplicateNumericValues(term.Values, (*planpb.GenericValue).GetInt64Val)
		case typeutil.IsFloatingType(kind):
			term.Values = sortAndDeduplicateNumericValues(term.Values, (*planpb.GenericValue).GetFloatVal)
		case kind == schemapb.DataType_VarChar && columnInfo.GetIsPrimaryKey():
			// Simple deletes count every supplied ID, but do not require order.
			term.Values = uniqueStringKeys(term.Values)
		}
		return original
	}

	buckets := make(map[string][]*planpb.GenericValue)
	for _, value := range term.GetValues() {
		kind := valueCaseWithNil(value)
		buckets[kind] = append(buckets[kind], value)
	}

	// A homogeneous scalar JSON term is already executable. Array-valued JSON
	// membership is lowered to equality branches because TermExpr has no array
	// executor.
	if len(buckets) == 1 {
		if _, hasArrays := buckets["array"]; !hasArrays {
			return original
		}
	}

	parts := make([]*planpb.Expr, 0, len(buckets))
	for _, kind := range jsonTermKindOrder {
		values := buckets[kind]
		if len(values) == 0 {
			continue
		}
		if kind == "array" {
			for _, value := range values {
				parts = append(parts, newUnaryRangeExpr(
					term.GetColumnInfo(), planpb.OpType_Equal, value))
			}
			continue
		}
		// Scalar buckets are executable even as singletons. Only the typed
		// optimizer decides whether to replace membership with equality.
		parts = append(parts, newTermExpr(columnInfo, values))
	}

	// Preserve an unexpected kind instead of dropping user values. The final
	// planner validation/segcore guard remains responsible for rejecting kinds
	// that cannot be executed.
	for kind, values := range buckets {
		known := false
		for _, orderedKind := range jsonTermKindOrder {
			if kind == orderedKind {
				known = true
				break
			}
		}
		if !known && len(values) > 0 {
			parts = append(parts, newTermExpr(term.GetColumnInfo(), values))
		}
	}

	if len(parts) == 0 {
		return original
	}
	return exprutil.BuildBalancedBinary(planpb.BinaryExpr_LogicalOr, parts)
}
