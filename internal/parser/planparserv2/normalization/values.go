package normalization

import (
	"math"
	"sort"

	"github.com/samber/lo"

	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Sorts and deduplicates scalar values using the existing native membership ordering.
func sortValues(values []*planpb.GenericValue) []*planpb.GenericValue {
	if len(values) <= 1 {
		return values
	}
	var kind string
	var firstNil *planpb.GenericValue
	hasNil := false
	for _, v := range values {
		if v == nil || v.GetVal() == nil {
			if !hasNil {
				hasNil = true
				firstNil = v
			}
			continue
		}
		if kind == "" {
			k := valueCase(v)
			if k != "" && k != "other" && k != "array" {
				kind = k
			}
		}
	}
	if kind == "" {
		return values
	}
	target := values
	if hasNil {
		target = make([]*planpb.GenericValue, 0, len(values))
		for _, v := range values {
			if v == nil || v.GetVal() == nil {
				continue
			}
			target = append(target, v)
		}
	}
	switch kind {
	case "bool":
		sort.Slice(target, func(i, j int) bool {
			return !target[i].GetBoolVal() && target[j].GetBoolVal()
		})
		target = lo.UniqBy(target, func(v *planpb.GenericValue) bool { return v.GetBoolVal() })
	case "int64":
		sort.Slice(target, func(i, j int) bool {
			return target[i].GetInt64Val() < target[j].GetInt64Val()
		})
		target = lo.UniqBy(target, func(v *planpb.GenericValue) int64 { return v.GetInt64Val() })
	case "float":
		sort.Slice(target, func(i, j int) bool {
			a, b := target[i].GetFloatVal(), target[j].GetFloatVal()
			// NaN sorts last to maintain strict weak ordering required by sort.Slice
			if math.IsNaN(a) {
				return false
			}
			if math.IsNaN(b) {
				return true
			}
			return a < b
		})
		target = lo.UniqBy(target, func(v *planpb.GenericValue) float64 { return v.GetFloatVal() })
	case "string":
		sort.Slice(target, func(i, j int) bool {
			return target[i].GetStringVal() < target[j].GetStringVal()
		})
		target = lo.UniqBy(target, func(v *planpb.GenericValue) string { return v.GetStringVal() })
	}
	if hasNil {
		target = append(target, firstNil)
	}
	return target
}

func valueCase(v *planpb.GenericValue) string {
	switch v.GetVal().(type) {
	case *planpb.GenericValue_BoolVal:
		return "bool"
	case *planpb.GenericValue_Int64Val:
		return "int64"
	case *planpb.GenericValue_FloatVal:
		return "float"
	case *planpb.GenericValue_StringVal:
		return "string"
	case *planpb.GenericValue_ArrayVal:
		return "array"
	default:
		return "other"
	}
}

func valueCaseWithNil(v *planpb.GenericValue) string {
	if v == nil || v.GetVal() == nil {
		return "nil"
	}
	return valueCase(v)
}
