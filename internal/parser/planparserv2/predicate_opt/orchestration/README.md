# Predicate rewrite schedule

`Optimize` imports the source, checks the typed tree, runs the following schedule, exports, and validates
the complete candidate. `Apply` retains the post-legacy source on any error.
The parser invokes it behind the existing predicate-optimization switch; no
legacy rewrite is removed and the switch's default is unchanged.

1. Logical flattening.
2. Scoped contextual rewriting.
3. Boolean cleanup.
4. Common factoring (absorption and extraction).
5. Scalar domain merge, including generated residuals.
6. Boolean cleanup of generated constants.
7. Array containment normalization.
8. Array exclusion grouping.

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
this schedule deliberately does not repeat factoring. Nullable contradictions,
template-derived atoms and unsupported scalar domains retain their existing
conservative handling.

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

## Input and rewrite checks

`expressions.CheckSanity` checks arity and operand compatibility before any pass.
It assumes an immutable, acyclic tree of non-nil, constructor-created nodes with
valid types, literal payloads and bindings. Constructors derive result types and
bind calls, so sanity does not repeat that work. Translation still establishes schema bindings
and exact literal representability before constructing typed values. Direct
rewriter callers must supply a valid immutable tree under the same contract.
Opaque native bodies remain trusted boundaries rather than being interpreted by
the sanity check.

The rewrite audit keeps semantic requirements separate from those invariants:

| Rule | Checks retained after sanity |
| --- | --- |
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
