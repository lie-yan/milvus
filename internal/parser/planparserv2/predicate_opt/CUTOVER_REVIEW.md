# Predicate optimizer cutover review

Review date: 2026-12-07. Milvus revision: `9afcc1ded3`; framework revision: `e88a9363bff4`.

**Historical record only.** The default-off and framework rollback instructions below applied to earlier revisions. The built-in attempt now defaults to on, and disabling it retains mandatory normalization, not the legacy rewriter. Use the [current design and rollback procedure](../../../../docs/design-docs/design_docs/predicate-optimization-integration.md).

At cutover, T12.17 replaced shadow and framework serving with the built-in attempt behind a then-default-off switch.

## Decision

**Target:** adopt the built-in optimizer for serving and retire the framework adapter from the serving path. The framework is transitional, not the intended permanent fallback.

**Review decision at the time: no-go for serving cutover yet.** This was a readiness assessment, not a change to the migration goal; T12.17 supersedes its proposed serving path.

The scoped tests and benchmarks below provide useful evidence, but do not establish production readiness. No live shadow observation or agreed acceptance limits are recorded here. Reassess after the gaps and rollout policy are addressed; an explicit approval is required before switching the serving path.

## Evidence and limits at review

- At review, the parser ran shadow on the same post-native source before the framework attempt and discarded the shadow candidate. The former shadow tests covered flag combinations, configuration capture, bypasses, refusal and an injected error; they did not establish behavior under production load. Shadow and those tests were removed in T12.17.
- Independent three-valued expectations cover selected NULL, array, opaque, integer and floating-point cases. Native growing-segment execution checks source and accepted candidates against explicit true and false row sets. A sealed nullable Int64 INVERTED-index fixture checks IN predicate, NULL guards and large integers; it is not evidence for other index families or deployments. See [`native/`](native/).
- Valid parser-origin element filters execute in the native fixture, but both optimizers refuse the tested forms. No optimized element-filter candidate was executed. Other observed refusals include a tested bound scalar template in the built-in path and the tested nullable-array NULL guard in both paths. These observations are not an exhaustive admission matrix.
- The built-in attempt returns errors with their causes and no candidate on failure. The then-current framework integration retains the original for unsuccessful attempts, including errors. Shadow failures do not replace the serving result, but the shadow code runs synchronously before serving; the reporting and tests do not establish protection from panics, resource exhaustion or latency regressions.
- Shadow reporting emits rate-limited, redacted success/failure messages. It provides neither exact attempt rates nor a distinction between expected refusal and unexpected failure, and it does not compare execution results. No conclusion about real workload coverage, error rates or semantic parity can be drawn from those messages alone.
- The historical integration benchmark measured warmed sequential parser calls on one macOS arm64 host. With framework serving enabled, shadow increased median parser time by approximately 67–98% across its five fixtures. This is incremental shadow cost, not predicted built-in-only serving cost. The separate complete optimizer attempts show workload-dependent costs and allocations; the framework's opaque-heavy measurement is early refusal, not successful optimization. The [current benchmark](tests/integration_benchmark_test.go) measures the built-in attempts and parser path. Cold parsing, concurrency, representative deployment hardware and end-to-end query latency remain unmeasured.

## Remaining evidence

The T12.17 request chose built-in serving, removal of shadow and retain-and-report on failure. Before production rollout:

1. Establish a privacy-preserving way to assess representative workload coverage and investigate failures. The sampled fallback warnings cannot provide rates or distinguish expected refusals from unexpected failures; do not infer rates from log counts.
2. Verify retain-and-report behavior, placement validation, unchanged input and no partial candidate through the actual parser entry point and the intended deployment.
3. Decide which observed coverage gaps can safely retain the original and which require further support or native execution evidence. Assess index families and production query shapes relevant to the intended rollout, rather than treating the scoped fixtures as exhaustive.
4. Agree on performance limits and measure representative hardware, concurrency, input sizes and cache conditions. Investigate the observed allocation and shadow overhead against those limits; a shadow comparison alone does not measure built-in-only serving cost.
5. Agree on rollout ownership, health signals, exposure and stop criteria, and validate the rollback mechanism on the target deployment.

## Rollout and rollback

The following describes the earlier cutover, not the current release:

1. Record the deployed version and configuration. In an approved limited environment, enable `proxy.enablePredicateOptimization` to run the built-in serving attempt. The switch is refreshable and captured once per parse; native normalization and placement validation remain in place.
2. Monitor application health, parser/query latency and redacted fallback warnings. Sampled warnings are indicators only, not a denominator, failure rate or semantic comparison. Expand exposure only under agreed criteria.
3. Set `proxy.enablePredicateOptimization=false` to stop the built-in attempt and serve the post-native original. Verify the setting and health across affected processes. In-flight parses may still use the previously captured setting. This does **not** disable native normalization or restore framework serving.

To restore framework serving, deploy a previously validated version that still contains that path and restore its known-good configuration. Verify the actual deployed version, process configuration and query health; do not assume configuration refresh affects in-flight parses or restores old code.
