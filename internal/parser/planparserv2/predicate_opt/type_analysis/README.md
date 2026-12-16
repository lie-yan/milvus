# Native expression type analysis

This package collects contextual constraints from native Milvus `planpb.Expr`
trees before translation into optimizer expressions and derives known types
bottom up. `Translator.FromExpr` runs inference internally before recursive
translation, which reuses the completed results for that invocation. JSON-path comparisons, ranges and scalar membership now consume contextual
types and round-trip through native export.

`type_inference.go` defines `TypeInference` with constraint buckets and a known-type cache,
the context-only `TypeConstraint`, and owned resolved-type storage. Each column
maps to a slice of context/type pairs; `ResolvedType` scans that slice using
context pointer identity. `Infer` collects and resolves in one attempt;
`Collect` followed by `Resolve` exposes the two phases separately.

See [legacy typing rules](LEGACY_RULES.md) for the parser and rewriter inventory,
reuse boundaries and known limitations of pointer-keyed constraint buckets.

`TypeInference.Collect` traverses all native expression variants in postorder,
including function arguments, MATCH, element-filter and sampling bodies. It
records JSON paths in inline column fields and direct column-expression operands,
retaining each consuming expression as its context. Traversal does not authorize
optimization inside a scope or imply that a recorded context has supported
typing semantics. Bare JSON-path references receive empty buckets.

Each collection resets all maps, and failure discards partial results.
`known_types.go` populates complete types after child visits: scalar literals,
plain parameterless scalar columns, legacy String and whole JSON columns,
numeric arithmetic, array length, logical operations and predicate results.
JSON-path values, array element values, array literals, schema-dependent VARCHAR
columns and calls without resolved signatures remain absent from the cache.
Opaque predicates use the translator's conservative nullable Boolean type.
Knowing a result type does not establish an operator handle or export support.

## Contextual resolution

`Resolve` computes one type per distinct column/context pair and publishes the
results only after all contexts succeed. It clears old results before starting;
`Infer` also discards collected state on failure. All resolved JSON-path uses
are nullable, regardless of the base field's nullability.

| Context | Resolved domain |
| --- | --- |
| Numeric equality or ordered comparison | `Union{Int64, Double}`; no literal conversion |
| String equality, ordering or supported pattern operation | Unbounded VARCHAR |
| Boolean equality/inequality | Bool; Boolean ordering is refused |
| Binary range | Both bounds must select the same numeric or string domain; NaN bounds are refused |
| Nonempty forward membership | Union of contextual scalar domains; any numeric literal contributes `Union{Int64, Double}` |
| Arithmetic with a known numeric peer | Int64 or Double following legacy arithmetic selection; integer-only operations require an integer peer |
| Array length, EXISTS, NULL test, JSON containment | Preserve JSON; these uses do not establish a scalar leaf domain |

Numeric and string uses sharing a column pointer remain independent contexts.
Conflicting range categories, empty membership, unbound/unsupported values,
JSON field-to-field comparisons, unknown function signatures and other unhandled
contexts refuse inference. An empty bucket also refuses inference. Collection
still visits every native variant, including contexts without resolution rules.

These results describe contextual types, not proof of native operator support or
permission to rewrite. Union-aware comparison binding preserves concrete literals; exact mixed-domain
value/set semantics remain separate work. Resolution does not revalidate
query values, evaluate expressions or update source literals.

## Responsibilities

1. Traverse the native input bottom up, caching complete expression types that
   can be established from metadata, child types and existing typing rules.
2. Collect contextual constraints for JSON-path operands. Each bucket is keyed
   by its native `ColumnInfo` pointer; each constraint retains only the containing
   `Expr` pointer. Operand roles and contextual types are recovered during
   resolution, consulting the known-type cache for computed operands.
3. Resolve effective types per consuming context within each bucket. Conflicts
   within a use or unresolved required types refuse the optimization attempt.
4. Supply the resolved types internally during translation. JSON-path admission
   constructs `ReferenceExpression` directly with its contextual type and original
   native descriptor, then binds supported operators using those types.

The analysis component owns both the constraint map and the known-type cache.
Each public import creates fresh state on a private translator copy; external
callers do not manage inference. Collection and translation use the
same immutable native input so pointer-keyed associations remain valid.

This package does not construct optimizer calls, rewrite predicates, or perform
runtime casts. It precedes `translation/`; the existing `analysis/` packages
analyze already typed optimizer expressions.

Numeric precision, JSON missing/null/type-mismatch semantics and operator
admission must be established before accepting a contextual type. Reuse existing
typing helpers where applicable without treating the legacy numeric comparison
category as permission for lossy Float64 conversion.

Tests derive traversal fixtures from the protobuf schema so additions to native
variants or child fields require collector support. Other cases cover postorder,
pointer identity, heterogeneous membership contexts, optional children, source
immutability, state reset and failure cleanup. Known-type tests cover nested
arithmetic promotion, nullability propagation and unresolved contextual operands.

Inference visits opaque bodies too: an unresolved JSON context inside a call,
MATCH or sampling predicate now refuses the whole orchestration attempt. The
existing fallback retains the original normalized input; no new parser error is
introduced. Resolved opaque contexts, such as JSON-path EXISTS, remain preserved.

Numeric comparisons bind `Union{Int64, Double}` against a concrete Int64 or Double
literal in either operand order. No literal is widened to represent the union.
Heterogeneous scalar membership retains concrete candidates and exports an OR of
homogeneous native terms. JSON fact extraction supports numeric, string and Boolean contexts. Numeric
comparisons and membership share an exact mixed domain, with concrete literal
payloads, independent NaN membership and nullable exceptional inputs.
Heterogeneous numeric/string/Boolean unions remain outside domain algebra;
separately typed uses of the same path never share facts. Root JSON references, element-level
scope, array-valued literals, JSON field-to-field comparisons and unsupported
parent/export shapes retain refusal behavior.
