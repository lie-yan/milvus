package rewriter

import (
	"math"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Used only by same-element MATCH comparisons; generic scalar algebra is typed.
func (v *visitor) combineOrEqualsToIn(parts []*planpb.Expr) []*planpb.Expr {
	type group struct {
		col         *planpb.ColumnInfo
		values      []*planpb.GenericValue
		origIndices []int
	}
	others := make([]*planpb.Expr, 0, len(parts))
	groups := make(map[string]*group)
	indexToExpr := parts
	for idx, e := range parts {
		u := e.GetUnaryRangeExpr()
		if u == nil || u.GetOp() != planpb.OpType_Equal || u.GetValue() == nil {
			others = append(others, e)
			continue
		}
		col := u.GetColumnInfo()
		if col == nil {
			others = append(others, e)
			continue
		}
		key, ok := valueGroupKey(col, u.GetValue())
		if !ok {
			others = append(others, e)
			continue
		}
		g, ok := groups[key]
		if !ok {
			g = &group{col: col, values: []*planpb.GenericValue{}, origIndices: []int{}}
			groups[key] = g
		}
		g.values = append(g.values, u.GetValue())
		g.origIndices = append(g.origIndices, idx)
	}
	out := make([]*planpb.Expr, 0, len(parts))
	out = append(out, others...)
	for _, g := range groups {
		if len(g.values) >= 2 {
			g.values = sortGenericValues(g.values)
			out = append(out, newTermExpr(g.col, g.values))
		} else {
			for _, i := range g.origIndices {
				out = append(out, indexToExpr[i])
			}
		}
	}
	return out
}

func notExpr(child *planpb.Expr) *planpb.Expr {
	return &planpb.Expr{
		Expr: &planpb.Expr_UnaryExpr{
			UnaryExpr: &planpb.UnaryExpr{
				Op:    planpb.UnaryExpr_Not,
				Child: child,
			},
		},
	}
}

func resolveInRangeComparisonType(col *planpb.ColumnInfo, value *planpb.GenericValue) (schemapb.DataType, bool) {
	dt := effectiveDataType(col)
	if dt != schemapb.DataType_JSON {
		if !isSupportedScalarForRange(dt) || !valueMatchesType(col, dt, value) {
			return schemapb.DataType_None, false
		}
		return dt, true
	}

	// JSON is dynamically typed. Use the literal's exact kind instead of the
	// schema-level JSON type so cmpGeneric never treats an unsupported type as
	// equal. Keep int and float separate here to avoid losing int64 precision.
	switch valueCaseWithNil(value) {
	case "int64":
		return schemapb.DataType_Int64, true
	case "float":
		if math.IsNaN(value.GetFloatVal()) {
			return schemapb.DataType_None, false
		}
		return schemapb.DataType_Double, true
	case "string":
		return schemapb.DataType_VarChar, true
	default:
		return schemapb.DataType_None, false
	}
}

// AND: (a IN S) AND (range) -> filter S by range
func (v *visitor) combineAndInWithRange(parts []*planpb.Expr) []*planpb.Expr {
	type group struct {
		col            *planpb.ColumnInfo
		comparisonType schemapb.DataType
		comparable     bool
		termIdx        int
		term           *planpb.TermExpr
		lower          *planpb.GenericValue
		lowerInc       bool
		upper          *planpb.GenericValue
		upperInc       bool
		rangeIdxs      []int
	}
	groups := map[string]*group{}
	others := []int{}
	isRange := func(op planpb.OpType) bool {
		return op == planpb.OpType_GreaterThan || op == planpb.OpType_GreaterEqual || op == planpb.OpType_LessThan || op == planpb.OpType_LessEqual
	}
	for idx, e := range parts {
		if te := e.GetTermExpr(); te != nil {
			k, ok := termGroupKey(te)
			if !ok {
				others = append(others, idx)
				continue
			}
			comparisonType, comparable := resolveInRangeComparisonType(te.GetColumnInfo(), te.GetValues()[0])
			for _, value := range te.GetValues()[1:] {
				valueType, ok := resolveInRangeComparisonType(te.GetColumnInfo(), value)
				if !ok || valueType != comparisonType {
					comparable = false
					break
				}
			}
			g := groups[k]
			if g == nil {
				g = &group{
					col:            te.GetColumnInfo(),
					comparisonType: comparisonType,
					comparable:     comparable,
				}
				groups[k] = g
			} else if !comparable || g.comparisonType != comparisonType {
				g.comparable = false
			}
			g.term = te
			g.termIdx = idx
			continue
		}
		if ue := e.GetUnaryRangeExpr(); ue != nil && isRange(ue.GetOp()) && ue.GetValue() != nil && ue.GetColumnInfo() != nil {
			k, ok := valueGroupKey(ue.GetColumnInfo(), ue.GetValue())
			if !ok {
				others = append(others, idx)
				continue
			}
			comparisonType, comparable := resolveInRangeComparisonType(ue.GetColumnInfo(), ue.GetValue())
			g := groups[k]
			if g == nil {
				g = &group{
					col:            ue.GetColumnInfo(),
					comparisonType: comparisonType,
					comparable:     comparable,
				}
				groups[k] = g
			} else if !comparable || g.comparisonType != comparisonType {
				g.comparable = false
			}
			if g.comparable && (ue.GetOp() == planpb.OpType_GreaterThan || ue.GetOp() == planpb.OpType_GreaterEqual) {
				if g.lower == nil || cmpGeneric(g.comparisonType, ue.GetValue(), g.lower) > 0 || (cmpGeneric(g.comparisonType, ue.GetValue(), g.lower) == 0 && ue.GetOp() == planpb.OpType_GreaterThan && g.lowerInc) {
					g.lower = ue.GetValue()
					g.lowerInc = ue.GetOp() == planpb.OpType_GreaterEqual
				}
			} else if g.comparable {
				if g.upper == nil || cmpGeneric(g.comparisonType, ue.GetValue(), g.upper) < 0 || (cmpGeneric(g.comparisonType, ue.GetValue(), g.upper) == 0 && ue.GetOp() == planpb.OpType_LessThan && g.upperInc) {
					g.upper = ue.GetValue()
					g.upperInc = ue.GetOp() == planpb.OpType_LessEqual
				}
			}
			g.rangeIdxs = append(g.rangeIdxs, idx)
			continue
		}
		others = append(others, idx)
	}
	used := make([]bool, len(parts))
	out := make([]*planpb.Expr, 0, len(parts))
	for _, idx := range others {
		out = append(out, parts[idx])
		used[idx] = true
	}
	for _, g := range groups {
		if !g.comparable || g.term == nil || (g.lower == nil && g.upper == nil) {
			continue
		}
		termVals := g.term.GetValues()
		filtered := filterValuesByRange(g.comparisonType, termVals, g.lower, g.lowerInc, g.upper, g.upperInc)
		if len(filtered) == 0 && !canFoldPredicateToBoolConstant(g.col) {
			continue
		}
		used[g.termIdx] = true
		for _, ri := range g.rangeIdxs {
			used[ri] = true
		}
		if len(filtered) == 0 {
			// Empty IN list after filtering → AlwaysFalse
			out = append(out, newAlwaysFalseExpr())
		} else {
			out = append(out, newTermExpr(g.col, filtered))
		}
	}
	for i := range parts {
		if !used[i] {
			out = append(out, parts[i])
		}
	}
	return out
}
