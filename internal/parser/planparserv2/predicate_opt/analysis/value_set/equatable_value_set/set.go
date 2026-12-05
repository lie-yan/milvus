package equatable_value_set

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/internal/scalar"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"slices"
	"strings"
)

// Stores immutable finite inclusions or exclusions from one non-null scalar universe.
// Construct through New; binary algorithms require matching Types established by the caller.
type Set struct {
	// Complete non-null scalar domain.
	typ *semantics.Type
	// Immutable normalized entries.
	elements valueArray
	// Whether stored entries are members rather than exclusions.
	inclusion bool
}

// Copies and normalizes non-null scalar entries, accepting nullable declarations with non-null payloads.
// Ordered domains sort and deduplicate; Boolean entries retain first-occurrence order.
func New(typ *semantics.Type, elements []*semantics.Value, inclusion bool) (*Set, error) {
	assertions.True(typ != nil, "expected a constructed Type")
	switch typ.Kind() {
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64,
		schemapb.DataType_Float, schemapb.DataType_Double, schemapb.DataType_VarChar:
	default:
		return nil, analysis.NewError(analysis.Unsupported, "value set: unsupported scalar domain", nil)
	}
	normalized := typ.WithNullability(false)
	entries, err := newValueArray(normalized, elements)
	if err != nil {
		return nil, err
	}
	return newSet(normalized, entries, inclusion), nil
}

// Shares normalized immutable storage.
func newSet(typ *semantics.Type, elements valueArray, inclusion bool) *Set {
	return &Set{typ: typ, elements: elements, inclusion: inclusion}
}

// Returns the shared non-null domain.
func (s *Set) Type() *semantics.Type { return s.typ }

// Returns an owned slice sharing immutable entries.
func (s *Set) Values() []*semantics.Value { return slices.Clone(s.elements.values) }

// Reports whether entries are inclusions rather than exclusions.
func (s *Set) IsInclusion() bool { return s.inclusion }

// Checks a normalized, non-null member of the matching domain.
func (s *Set) Contains(value *semantics.Value) bool { return s.elements.contains(value) == s.inclusion }

// Flips polarity while sharing immutable entries.
func (s *Set) Complement() *Set { return newSet(s.typ, s.elements, !s.inclusion) }

// Renders stored inclusions or exclusions without their Type; diagnostic text is not set identity.
// Display order is ascending, including Boolean entries, without changing storage.
func (s *Set) String() string {
	entries := s.elements.values
	if !s.inclusion && len(entries) == 0 {
		return "ALL"
	}
	var out strings.Builder
	if !s.inclusion {
		out.WriteString("ALL \\ ")
	}
	out.WriteByte('{')
	if s.typ.Kind() == schemapb.DataType_Bool && len(entries) == 2 {
		out.WriteString("false, true")
	} else {
		for i, value := range entries {
			if i > 0 {
				out.WriteString(", ")
			}
			out.WriteString(scalar.Format(value))
		}
	}
	out.WriteByte('}')
	return out.String()
}

// Includes finite-universe coverage when checking exclusions for emptiness.
func (s *Set) IsEmpty() bool {
	if s.inclusion {
		return len(s.elements.values) == 0
	}
	return coversUniverse(s.typ, uint64(len(s.elements.values)))
}

// Includes finite-universe coverage when checking inclusions for universality.
func (s *Set) IsUniversal() bool {
	if !s.inclusion {
		return len(s.elements.values) == 0
	}
	return coversUniverse(s.typ, uint64(len(s.elements.values)))
}
