# Predicate rewrite schedule

`Optimize` infers contextual types, imports the source, checks the typed tree, runs the following schedule, exports, and validates
the complete candidate. `Apply` retains the validated, normalized source on error.
Common factoring runs only in the typed attempt.

`RoundTrip` and `Optimize` import through `Translator.FromExpr`, which internally
runs inference once on the normalized bound native tree. Recursive translation
reuses the private per-invocation results and preserves containing-expression
pointers for contextual lookup. Orchestration does not manage inference state. JSON-path
comparisons, ranges and scalar membership now use inferred reference types and
compatible native export. JSON domain extraction supports numeric, string and Boolean contexts. Numeric
ranges compare Int64 and Double bounds exactly and preserve fractional inputs;
nullable missing/null/type-mismatch outcomes prevent unconditional constant
folding. Heterogeneous unions remain outside domain algebra.
Inference also visits opaque bodies: unresolved JSON uses refuse the whole
attempt, and `Apply` retains the unchanged source. Resolved opaque contexts such
as JSON-path EXISTS still round-trip.

## Boundary with native normalization

The [parser](../../plan_parser_v2.go#L261) runs the [native contract](../../normalization/README.md) before this schedule. JSON splitting, array membership expansion, numeric scan preparation and primary-key uniqueness must work even when the typed attempt is disabled or refused. The schedule does not repeat the native walk.

| Responsibility | Owner | Regression coverage |
| --- | --- | --- |
| Select the attempt per predicate, even for a cached parse tree; retain the normalized source on refusal or failed validation. | [Parser](../../plan_parser_v2.go) and [fallback](integration.go) | [TestBuiltinServingCachedMembership and TestBuiltinServingParserOutcomes](../../predicate_builtin_rewrite_comparison_test.go#L455) |
| Deduplicate after conversion, lower scalar singletons, fold safe Boolean domains and simplify safe negated equalities. | [Typed term rewriter](../concrete_rewriter/term_normalization_rewriter.go) | [TestParsedTermNormalization and TestRawDuplicateTerms](../tests/term_lowering_parsed_test.go), [TestNegatedEqualityServing](../../predicate_domain_parser_test.go#L23) |
| Preserve ordinary empty-array comparisons without blocking sibling rewrites. | [Comparison import](../translation/comparisons.go) | [TestOpaqueEmptyArrayComparison](../translation/opaque_test.go) |

Direct whole-array `== []` and `!= []` with `same_type=true` pass through as opaque Boolean leaves with the field's nullability. This preserves the native comparison while allowing rewrites of sibling predicates. Nonempty whole-array literals still cause import refusal. The [native compatibility check](../../normalization/normalization.go#L221) handles empty literals marked `same_type=false` before import.

## Rewrite order

1. Term normalization removes duplicates from homogeneous scalar lists after field conversion (including FLOAT narrowing), before singleton lowering and Boolean-domain checks. It keeps first occurrences; export orders the values. Only plain non-nullable Boolean columns can fold to constants. Safe `NOT(x == v)` → `x != v` rewrites also run here. Native normalization leaves negated equalities and scalar singleton terms intact, including those produced by splitting mixed JSON membership.
2. Logical flattening.
3. Scoped contextual rewriting.
4. Boolean cleanup.
5. Common factoring (absorption and extraction).
6. Scalar domain merge, including generated residuals.
7. Boolean cleanup of generated constants.
8. Array containment normalization.
9. Array exclusion grouping.

Each pass runs once. `CommonFactoringRewriter` is wired directly into the schedule;
there is no composition adapter, residual-normalization loop or progress counter.
Its own traversal flattens regions, rewrites children, absorbs redundant groups
and extracts common factors. The follow-up domain merge turns residuals such as
`x = 1 OR x = 2` into `x IN [1, 2]`; cleanup removes safely generated constants.
Factoring already flattens rebuilt chains, so no additional flattening pass is
scheduled. The array passes retain their order and run once afterward.

This finite sequence is not a fixed point. For example, merging the residual in
`(F AND x = 1) OR (F AND x = 2) OR (G AND x IN [1, 2])` exposes the shared IN
factor only after factoring has run. A subsequent optimization can extract it;
this schedule deliberately does not repeat factoring. Nullable contradictions and unsupported scalar domains retain their existing
conservative handling. Bound template literals participate in optimization just
like inline constants.

The tree service validates complete replacement types. Factoring, export and
validation errors fail the whole attempt, preserving their causes; `Apply` retains
the original source. Local misses retain accepted child changes within the rule.
No fixed-point or universal repeat-optimization guarantee is made. Native parity,
latency and legacy retirement require separate verification.

Public-API tests live in [tests/](tests/), including residual simplification,
factoring semantics, native round trips, opaque payloads, templates and unknown
fields. Package-local tests cover private scheduling, rewrite/export failure
injection and the logging limiter. Both suites share native fixtures from
[internal/testutil](internal/testutil/fixtures.go), without exporting production
internals.

Run both suites with:

```sh
go test -tags dynamic,test -gcflags="all=-N -l" -count=1 ./internal/parser/planparserv2/predicate_opt/orchestration/...
```

See [residual tests](tests/residuals_test.go) and
[schedule and failure-path tests](rewrite_test.go).

## Parser fallback and factoring cutover

The [parser](../../plan_parser_v2.go) captures `proxy.enablePredicateOptimization`
once per predicate. After binding, membership checks, NaN validation and the
parsed-expression observer, it always runs [normalization](../../normalization/)
and validates element-filter placement. This validated tree is the fallback,
not the raw parser output.

For nonblank input the proxy switch selects whether to attempt typed optimization.
`common.enabledOptimizeExpr` still controls native compiled-expression optimization
but does not select a Go rewrite path.

Import refusal, sanity failure, rewrite failure, export failure (including a
missing export), or candidate validation failure discards the whole attempt.
`Apply` returns the exact input pointer without mutating it. It also rejects a
nil candidate or a candidate accompanied by an error. It does not recover panics.
Earlier parse, binding, membership-budget, and source-placement errors remain
parser errors; they are not optimization fallback. Blank predicates bypass the
built-in attempt, and `ParseExprTemplate` bypasses the bound rewrite pipeline.

The [parser matrix](../../predicate_factoring_parser_test.go) checks both Boolean
directions, both switch settings, bypass, accepted attempts and injected failures.
[Scoped tests](../../predicate_scoped_parser_test.go) check source identity and
validation counts for MATCH and ELEMENT_FILTER. [Domain tests](../../predicate_domain_parser_test.go)
cover scalar merging and Boolean cleanup.

### Factoring coverage

Sampling bodies remain opaque. Unwrapped controls still factor. Unsupported
domains, opaque scopes and fallback can leave predicates unfactored.
[Factoring cases](tests/factoring_cases_test.go) cover both directions, issue
54692, seeded three-valued comparisons and former budget boundaries. The
[benchmark](tests/factoring_benchmark_test.go) measures cloning, normalization
and typed optimization. [Logical tree utilities](../../exprutil/logical.go)
handle balancing independently of the typed rewrite schedule.

## Input and rewrite checks

Legacy `String` references use unbounded VARCHAR as their optimizer type, while
retaining `DataType_String` and all column metadata for native export. This
admits scalar comparisons, factoring and domain analysis without inventing a
VARCHAR length bound or changing the schema. The reference constructor permits
only this specific type alias, with unchanged nullability. This is parser and
optimizer compatibility, not support for creating String collections: DDL still
rejects that field type, and native String execution support is not established
by the optimizer's acceptance tests.

`expressions.CheckSanity` checks arity and operand compatibility before any pass.
It assumes an immutable, acyclic tree of non-nil, constructor-created nodes with
valid types, literal payloads and reference bindings. Checked constructors bind calls
eagerly and never publish a call whose imported operands mismatch the resolved
handle; translation refuses such candidates with an import error, and sanity
does not re-bind call operands. Translation still establishes schema bindings
and literal representability before constructing typed values. Scalar FLOAT
comparisons and IN lists use float32 precision, including scoped elements.
Term normalization removes equal FLOAT candidates in first-seen order,
including signed zeros. Bound lists simplify like inline literals.
For indexed ARRAY<FLOAT> elements, segcore uses float32 for IN, unary
comparisons and chained ranges. Translation checks the original endpoint
order before narrowing both bounds to float32, preserving inclusivity and
template names. Distinct bounds can round to the same value: for example,
`0.99999999 < floats[0] < 1.00000001` becomes `1 < floats[0] < 1`.
Translation does not mutate the fallback or change generic literal and
arithmetic conversion.

FLOAT needs no extra rewrite pass. The existing [range analysis](../analysis/value_set/ranges/float_range.go)
uses the declared width to find neighbors: no FLOAT lies strictly between
1 and 1 + 2⁻²³, although many DOUBLE values do. [Domain merge](../concrete_rewriter/domain_merge_rewriter/merge.go)
requires an exact summary and a strictly smaller replacement of the same type.
It uses canonical three-valued semantics, not TRUE-only filtering. An empty
interval can become FALSE for a non-nullable field, but a nullable field or
missing array element must still yield UNKNOWN, including under NOT.

DOUBLE literals are unchanged except that NaNs are canonicalized by the typed value constructor.
NaN literals are accepted at import and comparison export in both floating widths,
including comparisons against arithmetic results. IN export and arithmetic operands
retain their separate NaN restrictions. Binary ranges
with native-only bounds retain their existing opaque-preservation behavior. Direct
rewriter callers must supply a valid immutable tree under the same contract.
Opaque native bodies remain trusted boundaries rather than being interpreted by
the sanity check.

The rewrite audit keeps semantic requirements separate from those invariants:

| Rule | Checks retained after sanity |
| --- | --- |
| Term normalization | Typed FLOAT equality, singleton comparison availability, nested negation safety and result type |
| Logical flattening | Operator identity and replacement type |
| Boolean cleanup | Omission policy and result nullability |
| Common factoring | Supported factor shapes, source omission safety, replacement type |
| Scoped contextual | Guard scope, proof associations, changed-child semantics and replacement type |
| Domain merge | Exact summaries, Float32/native semantics, templates and beneficial reconstruction |
| Array normalization/grouping | Built-in identity, literal shape, compatible inputs and replacement lookup |
| Folding | Evaluation failures, environment bindings and native literal encoding |

Factor selection and scalar analysis use the shared comparison contract. Array rules
trust catalog registrations to implement their declared built-ins; they do not
recheck signatures or NULL policies after lookup.

Boolean omission only checks opaque leaves. Ordinary calls, arithmetic, IN,
NULL tests, and wrappers are omittable when all descendants are omittable.
Omission performs no catalog lookup or evaluation and may discard evaluation
failures of eliminated computations. The analyzer needs no function context and
returns a Boolean decision, optionally memoized by expression identity.
Factoring checks omission on the source only: its candidate rearranges existing
computations and introduces logical operators, not new function invocations.
Checks on generated replacements and contextual proofs cannot be moved to input
sanity because those objects do not exist at that point.

Random sampling is the only opaque operation that blocks omission. Other opaque
variants, including EXISTS and untranslated calls, may be omitted under the
accepted valid-input execution assumption. Classification examines the opaque
root's native variant without traversing its sealed payload. Ordinary expression
parents remain protected when an exposed descendant is random sampling.

## Timestamp comparisons

Top-level Timestamptz comparisons and membership use a distinct timestamp domain
with signed Unix-microsecond values. The catalog registers all six same-domain
comparisons with NULL propagation. Discrete set algebra and range analysis can
produce IN/NOT IN and simplified bounds while export preserves Timestamptz column
metadata. Timestamp values are not implicitly coerced to Int64; calendar
arithmetic retains its existing opaque native representation.

## Bound templates

Template binding completes before optimization. Bound literals use their typed
values for semantic equivalence and fingerprinting; template names do not block
factoring, deduplication or domain merging. Domain reconstruction can consume
names, for example `x IN [1,2,3] AND x NOT IN {excluded}` with `{excluded}=[2,5]`
becomes `x IN [1,3]`.

Unchanged nodes can retain template names for diagnostics and round trips.
Structural `Equal` continues to compare metadata, while
`EquivalentConservatively` ignores names on bound literals. Optimized plans are
bound results, not reusable unbound templates. Failed attempts still return the
unmodified bound input. Opaque payloads retain their existing treatment.
