package equatable_value_set

// These algorithms require constructed finite sets with matching non-null domains.

// Combines regions while retaining normalized immutable storage.
func (s *EquatableValueSet) union(other *EquatableValueSet) *EquatableValueSet {
	a, b := s, other
	switch {
	case a.inclusion && b.inclusion:
		return newSet(s.typ, a.elements.union(b.elements), true)
	case a.inclusion:
		return newSet(s.typ, b.elements.difference(a.elements), false)
	case b.inclusion:
		return newSet(s.typ, a.elements.difference(b.elements), false)
	default:
		return newSet(s.typ, a.elements.intersect(b.elements), false)
	}
}

// Retains members common to both regions.
func (s *EquatableValueSet) intersect(other *EquatableValueSet) *EquatableValueSet {
	a, b := s, other
	switch {
	case a.inclusion && b.inclusion:
		return newSet(s.typ, a.elements.intersect(b.elements), true)
	case a.inclusion:
		return newSet(s.typ, a.elements.difference(b.elements), true)
	case b.inclusion:
		return newSet(s.typ, b.elements.difference(a.elements), true)
	default:
		return newSet(s.typ, a.elements.union(b.elements), false)
	}
}

// Subtracts through an immutable complement view without re-entering the checked public API.
func (s *EquatableValueSet) difference(other *EquatableValueSet) *EquatableValueSet {
	complement := newSet(other.typ, other.elements, !other.inclusion)
	return s.intersect(complement)
}

// Tests containment, accounting for finite-universe coverage across opposite polarities.
func (s *EquatableValueSet) isSubsetOf(other *EquatableValueSet) bool {
	a, b := s, other
	shared := a.elements.intersectionSize(b.elements)
	switch {
	case a.inclusion && b.inclusion:
		return shared == len(a.elements.values)
	case a.inclusion:
		return shared == 0
	case !b.inclusion:
		return shared == len(b.elements.values)
	default:
		return coversUniverse(s.typ, uint64(len(a.elements.values))+uint64(len(b.elements.values))-uint64(shared))
	}
}

// Reports whether the regions share no members, including opposite storage polarities.
func (s *EquatableValueSet) isDisjointFrom(other *EquatableValueSet) bool {
	a, b := s, other
	shared := a.elements.intersectionSize(b.elements)
	switch {
	case a.inclusion && b.inclusion:
		return shared == 0
	case a.inclusion:
		return shared == len(a.elements.values)
	case b.inclusion:
		return shared == len(b.elements.values)
	default:
		return coversUniverse(s.typ, uint64(len(a.elements.values))+uint64(len(b.elements.values))-uint64(shared))
	}
}

// Compares mathematical membership independently of entry order and inclusion polarity.
func (s *EquatableValueSet) equalsTo(other *EquatableValueSet) bool {
	a, b := s, other
	shared := a.elements.intersectionSize(b.elements)
	if a.inclusion == b.inclusion {
		return len(a.elements.values) == len(b.elements.values) && shared == len(a.elements.values)
	}
	return shared == 0 && coversUniverse(s.typ, uint64(len(a.elements.values))+uint64(len(b.elements.values)))
}
