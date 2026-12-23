package normalization

import (
	"math"
	"slices"
	"sort"

	"github.com/samber/lo"

	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Keep a missing entry distinct from zero. Parser inputs have already
// rejected NaN, but keep it last for directly constructed plans.
func sortAndDeduplicateNumericValues[K int64 | float64](values []*planpb.GenericValue, key func(*planpb.GenericValue) K) []*planpb.GenericValue {
	if len(values) < 2 {
		return values
	}
	var missing *planpb.GenericValue
	numbers := values[:0]
	hasMissing := false
	for _, v := range values {
		if v.GetVal() != nil {
			numbers = append(numbers, v)
		} else if !hasMissing {
			missing, hasMissing = v, true
		}
	}
	sort.Slice(numbers, func(i, j int) bool {
		x, y := key(numbers[i]), key(numbers[j])
		return x < y || (math.IsNaN(float64(y)) && !math.IsNaN(float64(x)))
	})
	numbers = slices.CompactFunc(numbers, func(a, b *planpb.GenericValue) bool {
		return key(a) == key(b)
	})
	if hasMissing {
		numbers = append(numbers, missing)
	}
	return numbers
}

// Preserve first occurrence order and distinguish missing keys from "".
func uniqueStringKeys(values []*planpb.GenericValue) []*planpb.GenericValue {
	type key struct {
		value   string
		missing bool
	}
	return lo.UniqBy(values, func(v *planpb.GenericValue) key {
		return key{v.GetStringVal(), v.GetVal() == nil}
	})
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
