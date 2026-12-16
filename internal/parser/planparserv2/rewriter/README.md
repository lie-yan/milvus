## Expression Rewriter (planparserv2/rewriter)

This module performs rule-based logical rewrites on parsed `planpb.Expr` trees right after template value filling and before planning/execution.

### Entry
- `RewriteExpr(*planpb.Expr) *planpb.Expr` (in `entry.go`)
  - Recursively visits the expression tree and applies a set of composable, side-effect-free rewrite rules.
  - Uses global configuration from `paramtable.Get().CommonCfg.EnabledOptimizeExpr`
- `RewriteExprWithConfig(*planpb.Expr, bool) *planpb.Expr` (in `entry.go`)
  - Same as `RewriteExpr` but allows custom configuration for testing or special cases.

### Configuration

The rewriter can be configured via the following parameter (refreshable at runtime):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `common.enabledOptimizeExpr` | `true` | Enable remaining legacy ARRAY contains, TEXT_MATCH and visitor simplifications |

The independent `proxy.enablePredicateOptimization` switch controls the subsequent typed `predicate_opt` pipeline. Scalar algebra, common factoring and scoped MATCH/ELEMENT_FILTER body optimization belong to that pipeline. Disabled or refused attempts retain the normalized source without those reductions.

Required membership lowering, empty-array lowering and IN/NOT IN value ordering now belong to [normalization](../normalization/README.md). The entry invokes that package regardless of this configuration setting, before the optional visitor, preserving the existing traversal boundaries.

### Implemented Rules

1) IN / NOT IN handling (`entry.go`, `util.go`)
- Consume membership lists already ordered by unconditional normalization.
- Retain unary/singleton normalization and Boolean handling in the visitor.
- C01–C08 implementations are deleted, including the former scoped C01 caller.
  Supported scalar union, intersection and exclusion reductions run in `predicate_opt`.
  Unsupported paths may keep separate comparisons or membership nodes.

2) TEXT_MATCH OR merge (`text_match.go`)
- Merge ORs of `TEXT_MATCH(field, "literal")` on the same column (no options):
  - Concatenate literals with a single space in the order they appear; no tokenization, deduplication, or sorting is performed.
  - Example: `TEXT_MATCH(f, "A C") OR TEXT_MATCH(f, "B D")` → `TEXT_MATCH(f, "A C B D")`
- If any `TEXT_MATCH` in the group has options (e.g., `minimum_should_match`), this optimization is skipped for that group.

3) ARRAY contains merge (`array_contains.go`)
- OR on the same physical ARRAY column:
  - `array_contains(a, x) OR array_contains(a, y)` → `array_contains_any(a, [x, y])`
  - Existing `array_contains_any` nodes are absorbed, so arbitrarily long and nested OR chains close into one node.
- AND on the same physical ARRAY column:
  - `array_contains(a, x) AND array_contains(a, y)` → `array_contains_all(a, [x, y])`
  - Existing `array_contains_all` nodes are absorbed, so arbitrarily long and nested AND chains close into one node.
- At least two compatible source nodes are required. Values retain first-encounter order, duplicates are removed without sorting, and the merged node is emitted at the group's first position.
- The rule is keyed by `ColumnInfo`, including nested path and element-level identity. Different fields and the opposite Any/All operator remain separate.
- Only `ColumnInfo.DataType == Array` participates. JSON columns remain unchanged even though ARRAY and JSON predicates share `JSONContainsExpr` and either function spelling may be used on an ARRAY column.
- Nil, array-valued, unknown, and NaN elements are excluded from merging. `ElementsSameType` is recomputed and consumed template metadata is cleared on the merged node.

4) Range predicates (`range.go`)
- Generic C09–C13 calls are removed. `predicate_opt` owns supported scalar
  IN/range filtering, bound tightening/weakening, and interval intersection/union.
- C09–C13 implementations and their private helpers are deleted, including scoped C10.
- Parser `CompareRangeValues` and its exact mixed-number comparison helpers
  remain for validating native binary-range bounds.
- Unsupported JSON paths and indexed-array regions retain separate predicates.
  Disabled or failed typed attempts likewise retain the normalized source.
- Typed integer reconstruction can use inclusive neighboring bounds, and a union
  of singleton ranges can become IN. Equivalent plan shapes need not match legacy
  output; no execution-speed claim follows from a smaller predicate tree.

5) Common factoring
- Legacy factoring calls are disconnected. The typed `predicate_opt` pipeline
  owns common factoring, subject to its admission, provenance and validation rules.

### General Notes
- All merges require operands to target the same column (same `ColumnInfo`, including nested path/element type).
- Rewrite runs after template value filling; template placeholders do not appear here.
- Same-operator chains are flattened once, their operand subtrees are rewritten, and the result is rebuilt as a balanced binary tree. Parser balancing also runs before template filling.
- The typed pipeline rewrites same-element OR equalities to IN and tightens AND bounds inside MATCH/ELEMENT_FILTER. Both MATCH and ELEMENT_FILTER can fold conflicting equalities or empty intervals at the element predicate root to FALSE because only TRUE contributes a hit. ELEMENT_FILTER keeps its document predicate and returns the positions of matching elements. The quantifier retains parent validity and empty-array semantics. Both operators accept explicit TRUE and FALSE predicates. Queries using those literals require QueryNodes that support element-sized constant predicates.
- Sorting/dedup for IN/NOT IN is deterministic; duplicates are removed post-sort.
- Outside complete filtering-body boundaries, nullable fields keep contradiction/tautology predicates instead of folding to valid `true`/`false`, because NULL must remain unknown under outer logical operators such as `NOT`. Fixed JSON/array paths also avoid domain-wide folds that assume every path/index exists.

### Pass Ordering (current)

After flattening and visiting operands, the generic legacy schedule runs:

- OR: ARRAY Contains/ContainsAny merge, TEXT_MATCH merge, constant cleanup
  and balanced rebuilding.
- AND: ARRAY Contains/ContainsAll merge, constant cleanup and balanced rebuilding.

There is no generic C01–C13 path, including for floating or mixed-column
expressions, and no scoped C01/C10 callbacks. Required normalization
remains independent of optional optimization. The parser then attempts the typed
pipeline when enabled; import, rewrite, export or validation failure retains its input.

### File Structure
- `entry.go`      — rewrite entry, visitor orchestration and logical shape helpers
- `util.go`       — shared helpers (column keying, value classification, sorting/dedup, constructors)
- `array_contains.go` — physical ARRAY contains Any/All merges
- `text_match.go` — TEXT_MATCH OR merge (no options)
- `range.go`      — parser comparison utilities for native range validation

### Remaining migration work
- Retire ARRAY/TEXT rules and remaining visitor responsibilities separately.
- Required normalization is owned by `normalization`; moving parser validation and balancing utilities is next.
