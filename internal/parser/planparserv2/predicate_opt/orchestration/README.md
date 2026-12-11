# Predicate rewrite schedule

`Optimize` imports the source, runs the following schedule, exports, and validates
the complete candidate. `Apply` retains the post-legacy source on any error.
The parser invokes it behind the existing predicate-optimization switch; no
legacy rewrite is removed and the switch's default is unchanged.

1. Scoped contextual rewriting.
2. Boolean cleanup.
3. Logical flattening.
4. Scalar domain merge.
5. Boolean cleanup.
6. Common factoring (absorption and extraction).
7. Array membership normalization.
8. Array exclusion grouping.

Each pass runs once. `CommonFactoringRewriter` is wired directly into the schedule;
there is no composition adapter, residual-normalization loop or progress counter.
Its own traversal flattens regions, rewrites children, absorbs redundant groups
and attempts common-factor extraction. Generated residuals are not sent through
another scalar normalization sequence, and disjoint opportunities can remain.
The array passes retain their order and run once afterward.

The tree service validates complete replacement types. Factoring, export and
validation errors fail the whole attempt, preserving their causes; `Apply` retains
the original source. Local misses retain accepted child changes within the rule.
No fixed-point or universal repeat-optimization guarantee is made. Native parity,
latency and legacy retirement require separate verification.

See [factoring tests](factoring_test.go), [schedule tests](rewrite_test.go) and
[pipeline failure tests](pipeline_failures_test.go).
