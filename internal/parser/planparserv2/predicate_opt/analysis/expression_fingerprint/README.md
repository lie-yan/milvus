# Expression fingerprint

Infrastructure for reusable structural analysis of immutable predicate expressions.
Process-seeded encoding and comparable fingerprints are implemented. Expression
traversal and exact comparison are pending. There is no budget API or accounting.

The package will compute Merkle-style fingerprints to select candidate matches and
verify them with an exact structural comparator. Equal fingerprints alone never
prove a match. One seed is initialized for the process lifetime. Independent calls produce
comparable fingerprints within that process; fingerprints are not persisted.

AND/OR children are unordered sets: both permutation and duplicate occurrences
are ignored. Other children remain ordered. Grouping remains significant:
`AND(a, AND(b,c))` differs from `AND(a,b,c)`, and `AND(a,a)` differs from `a`.
Source expressions retain their original children, order and multiplicity.

The package will depend on expression, type, value and function-handle contracts.
It must not depend on concrete rewriters or decide whether a rewrite is safe.
It will leave existing `Expression.Equal` behavior unchanged and never evaluate
functions or traverse opaque native payloads.

Implementation proceeds through process-seed and encoding infrastructure, type/value support,
ordered expression support, AND/OR set matching and verification before
any factoring consumer is introduced. Each stage includes its own tests, including hash collisions.

The detailed design and numbered review steps are maintained in
`private-docs/Working/predicate-opt-legacy-rewriter-migration/02_2_1_expression_fingerprint.md`
and `02_2_1_expression_fingerprint_rollout.md` in the same working folder.

Traversal caches belong to individual operations. There is no session identity or
process-wide object registry. Exact verification checks function/context and opaque
occurrence identity even where the hash deliberately uses a coarser projection.
