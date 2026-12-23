# Built-in optimizer execution verification

Run through Milvus Dev CLI:

```sh
milvus-dev-cli go-integration local . -b master --allow-dirty \
  -t tests/integration/predicateoptimization -k '^TestEmptyPipeline$'
```

The suite compares switch-off/on query/count, search, hybrid and scorer results. It checks actual scalar-index/scan execution and segment pruning through existing execution-feature counters. Clustering compaction supplies disjoint segment statistics for the pruning fixture.

## Observed server fixture

`TestMain` builds a temporary server using a Go compiler overlay. The call from the built-in `orchestration.Apply` to `Optimize` is wrapped; normal source files and the normal binary remain unchanged. The wrapper publishes receipts containing the proxy PID, outcome and error code. The build fails if that source seam changes. `probe.go.txt` is fixture input, not a production Go source file.

Each test arms exact deterministic protobuf hashes computed from the same collection schema and normalized parser output. A per-attempt exclusive claim makes observations one-shot; unrelated expressions cannot consume them. Control files and atomic JSON receipts live under the suite's temporary directory until its processes stop. Only proxy processes receive the control path. There is no production configuration key, global runtime override or public diagnostic API.

The observation action runs the built-in no-op round trip. The pause action holds a selected attempt until the client observes cancellation. After release, the server finishes the attempt and the next request must succeed. This tests RPC cancellation, not interruption of optimizer work.

The `unsafe` action rejects the exported candidate at validation. For query, search and scorer filters, the test checks that the source is unchanged, no candidate is returned and results match the disabled baseline. The injected error is not evidence that an ordinary request can trigger it.

The uninstrumented binary's historical parity result is recorded separately in W08. The observed fixture adds evidence that enabled requests translate instead of merely retaining their inputs. Empty-pipeline cases select zero passes through the overlay. Separate optimized cases use the same independent semantic expectations.

## Complete touchstone gate

`TestEmptyPipeline/TestTouchstoneExecutionParity` uses the shared fixture under
`internal/parser/planparserv2/predicate_opt/tests/touchstone`. It checks the
primary and nullable-article schemas with the switch off/on, before and after
INVERTED scalar indexes. Queries for P and NOT P establish TRUE/FALSE/UNKNOWN
against the recorded independent expectations. Enabled requests require an
translated receipt and unchanged source; an array probe confirms the
native scan/index path. This test uses zero optimizer passes.

The corresponding local built-in test, `TestTouchstoneBuiltinSemanticParity`,
checks both native rewrite settings against independent three-valued expectations.

## Optimized touchstone gate

`TestTouchstoneOptimizedExecutionParity` repeats the touchstone matrix after each cumulative prefix of the nine passes. The orchestration overlay selects the prefix from the exact source control and records `rewritten.json`; count 9 calls the production rewrite function. P/NOT P and UNKNOWN expectations remain independent of graph shape. `TestOptimizedExecutionParity` also runs the query/count/search/hybrid/scorer regression with all nine passes. Unmatched requests use the production optimizer; explicit observation actions select the zero-pass baseline only in this test server.

```sh
milvus-dev-cli go-integration local . -b master --allow-dirty \
  -t tests/integration/predicateoptimization \
  -k '^TestEmptyPipeline$/^(TestTouchstoneOptimizedExecutionParity|TestTouchstoneExecutionParity|TestOptimizedExecutionParity|TestExecutionParity)$'
```

## Optimized delete parity

`TestOptimizedDeleteParity` compares native Delete effects on fresh identical
24-row collections with the switch off/on. It covers primary-key deletion,
nullable filtering, the full simplifying touchstone and opaque arithmetic.
Independent expectations check mutation counts and Strong-consistency survivor
IDs. Blank/true/Bloom rejection must leave rows intact; the enabled compound
tautology must translate before always-true rejection. Receipts establish actual
translation/retention and touchstone simplification. Scope is flushed/loaded data
without explicit scalar indexes, not concurrent or growing-segment parity.

```sh
milvus-dev-cli go-integration local . -b master --allow-dirty \
  -t tests/integration/predicateoptimization \
  -k '^TestEmptyPipeline$/^TestOptimizedDeleteParity$'
```
