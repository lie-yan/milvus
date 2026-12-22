## Legacy expression rewriter

The parser no longer calls this visitor. After binding templates and rejecting NaN inputs, it runs [native normalization](../normalization/README.md), validates element-filter placement and optionally invokes the [typed optimizer](../predicate_opt/). Disabled optimization and refused or failed attempts retain the normalized source.

### Direct callers

- `RewriteExpr` reads `common.enabledOptimizeExpr`; `RewriteExprWithConfig` takes that flag explicitly. Neither entry invokes the typed optimizer.
- Both entries normalize the bound tree first. Normalization may mutate the input or replace its root. Callers that need an unchanged input must clone it first.
- With the flag enabled, the remaining visitor balances same-operator logical chains and swaps negated null checks. It does not merge scalar comparisons or concatenate TEXT_MATCH strings. With the flag disabled, it preserves logical structure.

### Parser regression tests

Parser tests in this package exercise `proxy.enablePredicateOptimization` independently of the legacy flag. To observe the fallback tree, capture the result of `normalization.Normalize`, not a call to `RewriteExpr`. Check that rejected attempts return the same unmodified tree and that successful attempts preserve three-valued semantics.

For example, a literal that cannot round-trip through FLOAT may cause the typed optimizer to decline a rewrite. The original comparison must then execute with native float32 narrowing. The [native parity tests](../predicate_opt/native/parity_test.go) check both the predicate and its negation against stored rows, including NULL.
