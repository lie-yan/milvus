# Predicate rewrite schedule

`Optimize` infers contextual types, imports the source, checks the typed tree, runs the following schedule, exports, and validates
the complete candidate. `Apply` retains the post-legacy source on any error.
The parser invokes it behind the existing predicate-optimization switch; no
other legacy rewrite is removed and the switch's default is unchanged. The two
legacy common-factoring calls are disconnected; factoring runs only in the
built-in attempt.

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

1. Term normalization, including FLOAT deduplication before singleton lowering.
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

The shared parser captures `proxy.enablePredicateOptimization` once per predicate,
then parses, binds templates, accounts for membership filters, and invokes the
parsed-expression observer. `rewriter.RewriteExpr` subsequently reads
`common.enabledOptimizeExpr`. These are independent reads, not a joint snapshot.
Both default to true. The common switch also controls native compiled-expression
optimization; it is not an obsolete parser-only switch.

Legacy term lowering, empty-array lowering, and term sorting/deduplication still
run with legacy optimization disabled. The parser validates element-filter
placement before attempting the built-in optimizer. That validated post-legacy
expression is the fallback; raw parser output is not an interchangeable substitute.

| Legacy switch | Built-in switch | Nonblank predicate |
| --- | --- | --- |
| off | off | Required normalization and disabled legacy traversal |
| on | off | Remaining legacy rewriting, without common factoring |
| off | on | Normalized source, followed by a built-in attempt |
| on | on | Remaining legacy rewriting, followed by a built-in attempt |

Import refusal, sanity failure, rewrite failure, export failure (including a
missing export), or candidate validation failure discards the whole attempt.
`Apply` returns the exact input pointer without mutating it. It also rejects a
nil candidate or a candidate accompanied by an error. It does not recover panics.
Earlier parse, binding, membership-budget, and source-placement errors remain
parser errors; they are not optimization fallback. Blank predicates bypass the
built-in attempt, and `ParseExprTemplate` bypasses the bound rewrite pipeline.

Legacy `mergeOrParts` and `mergeAndParts` no longer invoke common factoring.
Only an accepted built-in attempt provides common factoring. Disabled, refused,
or failed attempts return the normalized post-legacy input, which may remain
unfactored. These optimization-coverage changes are accepted; executable
normalization, NULL semantics, source immutability and validation fallback remain
required. The built-in switch is not forced on.

The parser matrix in
[legacy_omission_factoring_integration_test.go](../../rewriter/legacy_omission_factoring_integration_test.go)
checks both Boolean directions, both legacy-switch settings, built-in bypass,
accepted attempts, and import/sanity/rewrite/export/validation failures. Counters
assert that neither legacy factoring method is called. Normalization is tested
under all four switch combinations. The same file covers template provenance,
String semantics, and domain/scope boundaries. Scalar omission and cleanup checks
live in `legacy_omission_test.go`; shared fixtures and the independent row oracle
live in `legacy_omission_helpers_test.go`. Package-internal hooks and structural
contracts live in `legacy_omission_export_test.go`.

### Preserved helpers and accepted coverage differences

Sampling bodies, unsupported domains and opaque scopes may receive less factoring.
After successful inference, sampling remains an accepted opaque expression,
preserving its wrapper and body; unwrapped controls still factor. ELEMENT_FILTER and MATCH retain their existing
scope rules. These differences do not require restoring legacy factoring.

Legacy common-factor tests and their restoration harness have been removed.
The OR/AND fixture tables, issue regression, three-valued oracle, randomized inputs,
benchmarks and former budget-boundary shapes now exercise the built-in optimizer
in [legacy_omission_factoring_test.go](../../rewriter/legacy_omission_factoring_test.go).
Expected refusals are explicit; accepted cases must reach candidate validation.
Legacy key-encoding and budget limits are not contracts of the new implementation.
The retained factoring code has no production callers; shared helpers remain
available to other legacy rules:

| Legacy helper | Remaining responsibility |
| --- | --- |
| `foldBinary` (C17) | Rebuilds balanced AND/OR merge results |
| `flattenLogicalExpr` (C18) | Legacy traversal, element/MATCH processing, pre-binding balancing and `appendFlattened` |
| `spliceLogicalParts` (C19) | Splices newly exposed chains during legacy binary traversal |
| `appendFlattened` (C20) | Supports C19 independently of factoring |
| `buildBalancedBinary` (C21) | Builds normalized fallback and pre-binding trees |

`dropLogicalConstants` (C16) and Boolean constant folding in `foldBinary` are
retired; the built-in `BooleanCleanupRewriter` owns neutral/absorbing constant
handling.

Parser callers of `BalanceLogicalExpr` and `CompareRangeValues` also remain.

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
Indexed ARRAY<FLOAT> IN also narrows candidates before deduplication.
This can differ from native indexed IN, which compares against a DOUBLE set.
Chained ranges check the original endpoint order before
narrowing and retain each comparison's inclusivity and template name.
For indexed ARRAY<FLOAT>, segcore evaluates chained ranges in DOUBLE but
unary predicates in FLOAT. Lowering rounds bounds down for `>` and `<=`,
up for `>=` and `<`, so the same stored elements match. Translation does
not mutate the fallback or change generic literal and arithmetic conversion.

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
