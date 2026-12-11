# Expression fingerprint

`ExpressionHasher` computes fingerprints of constructed immutable expressions and memoizes
completed results by expression pointer. Its zero value is ready to use:

```go
var hasher expression_fingerprint.ExpressionHasher
fingerprint := hasher.Hash(expr)
```

One process-wide seed makes fingerprints comparable across hasher instances.
The hasher retains its memo until discarded and is not safe for concurrent use.
Inputs must remain immutable and acyclic. Fingerprints are runtime-only and must
not be persisted. `Fingerprint.Compare` orders digests numerically for sorting;
a zero comparison result identifies a candidate match, not expression equivalence.

AND/OR hash sorted unique child digests, ignoring order and duplicate occurrences.
Other children retain order and multiplicity. Grouping stays significant, and
source expressions are never reordered or deduplicated.

Type and literal-value encoding are private helpers. Complete types distinguish
widths, nullability and VARCHAR bounds. Floats use the stored float64 bits, as
Value.Equal does for both widths; signed zero remains distinct.

Equal fingerprints only identify candidates. Call contexts/catalog identities,
opaque occurrence identity and derived column metadata deliberately do not enter
the hash; consumers must check them when confirming a match. Opaque payloads are
never traversed. The utility does not provide an equality framework or authorize
rewrites. There are no sessions, budgets, semantic-node models or public type/value
analysis APIs.
