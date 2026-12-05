package ranges

import (
	"math"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Converts open integer cuts to closed neighbors without overflowing at domain extrema.
func newIntegerRange(typ *semantics.Type, lower, upper RangeEndpoint) utils.Optional[*Range] {
	width, _ := typ.IntegerWidth()
	minimum, maximum := integerExtrema(width)
	lower, lowerEmpty := normalizeIntegerEndpoint(typ, lower, true, minimum, maximum)
	upper, upperEmpty := normalizeIntegerEndpoint(typ, upper, false, minimum, maximum)
	if lowerEmpty || upperEmpty {
		return utils.Optional[*Range]{}
	}
	low, hasLow := lower.Value().Get()
	high, hasHigh := upper.Value().Get()
	if hasLow && hasHigh && low.Integer() > high.Integer() {
		return utils.Optional[*Range]{}
	}
	return utils.Some(&Range{typ: typ, lower: lower, upper: upper})
}

func integerExtrema(width int) (int64, int64) {
	if width == 64 {
		return math.MinInt64, math.MaxInt64
	}
	maximum := int64(1)<<(width-1) - 1
	return -maximum - 1, maximum
}

// The Boolean result means this cut excludes the entire domain.
func normalizeIntegerEndpoint(typ *semantics.Type, endpoint RangeEndpoint, lower bool, minimum, maximum int64) (RangeEndpoint, bool) {
	value, bounded := endpoint.Value().Get()
	if !bounded {
		return endpoint, false
	}
	number := value.Integer()
	if !endpoint.inclusive {
		if lower {
			if number == maximum {
				return RangeEndpoint{}, true
			}
			number++
		} else {
			if number == minimum {
				return RangeEndpoint{}, true
			}
			number--
		}
	}
	if (lower && number == minimum) || (!lower && number == maximum) {
		return RangeEndpoint{}, false
	}
	if endpoint.inclusive {
		return endpoint, false
	}
	return RangeEndpoint{value: utils.Some(semantics.NewInteger(typ, number)), inclusive: true}, false
}
