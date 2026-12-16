# Legacy typing rules for native type analysis

Source audit: 2026-12-15, working tree based on `6b8d18d032`, including pending
C09–C13 retirement. This inventory records Go parser and rewriter behavior;
it does not verify native execution or implement inference.

## Three different kinds of information

The parser carries a `schemapb.DataType` in `ExprWithType`. It establishes schema
types and expression result kinds, but does not assign a permanent scalar type
to a JSON path. Legacy rewriters separately choose local comparison categories.
Neither facility produces a complete optimizer `semantics.Type` or a resolved
function handle.

Keep these distinctions when reusing rules: arithmetic result promotion,
comparison compatibility and range grouping are different operations.

## Rules to gather

Paths below are relative to this directory.

| Source and helper | Existing rule | Use in inference |
| --- | --- | --- |
| [utils.go](../../utils.go), `toValueExpr` | Bool payload → Bool; integer → Int64; floating → Double; string → VarChar; array → Array | Establish literal kinds; derive complete parameters separately |
| [parser_visitor.go](../../parser_visitor.go), identifier visitors and `getColumnInfoFromJSONIdentifier` | Schema supplies field type; JSON access preserves JSON and records `NestedPath` | Establish declared source information without inventing a JSON leaf type |
| `utils.go`, `handleCompareRightValue`; `parser_visitor.go`, `VisitTerm` | Array path or element-scoped operand uses its schema `ElementType` for literal casting | Recover element type only in an appropriate access context |
| `utils.go`, `castValue` | JSON retains literal payload after raw-byte rejection; scalar numeric/string/Boolean casting follows declared field type | Inspect already-bound native literals; do not recast JSON values during collection |
| `utils.go`, `canBeComparedDataType`, `canBeCompared` | Numeric kinds compare with numeric/JSON; strings with string/JSON; Bool with Bool/JSON; JSON is broadly compatible; timestamp requires timestamp | Compatibility evidence, not final JSON type inference or overload availability |
| `utils.go`, `relationalCompatible` | String/JSON pairings are compatible; a string paired with an unrelated non-JSON kind is not | Preserve the separate ordered-comparison compatibility check |
| `utils.go`, `handleCompare` | Field-to-field ARRAY and JSON comparisons are rejected | Do not infer new supported query shapes merely because comparison compatibility is broad |
| [rewriter/range.go](../../rewriter/range.go), `resolveEffectiveType` | Supported scalar → declared type; Array → supported element type; JSON with nonempty path → JSON placeholder | Reuse range eligibility; do not interpret the placeholder as a resolved scalar domain |
| `range.go`, `resolveJSONEffectiveType` | Int64 and non-NaN Float64 bounds → Double comparison group; string → VarChar; Bool/other → refusal | Select range categories from contextual values; Boolean refusal is range-specific |
| `range.go`, `CompareRangeValues`, `cmpGeneric`, `compareInt64ToFloat64` | Numeric bounds compare using their original payload kinds, including exact mixed integer/floating comparison | Preserve precision; the Double group does not authorize converting all Int64 values to Float64 |
| `utils.go`, `castRangeValue`, `validateBinaryRangeBounds` | Typed bounds are checked/cast; JSON payloads remain unchanged; bounds must be comparable and ordered, respecting inclusivity | Reuse bound validation separately from target-type resolution |
| [rewriter/json_term.go](../../rewriter/json_term.go), `normalizeTermExpr`, `valueGroupKey` | JSON membership partitions by concrete literal kind; scoped grouping also includes concrete kind | Keep membership dispatch distinct from the shared numeric range category |
| [rewriter/match.go](../../rewriter/match.go), `elementLiteralIsExact` | Scoped integer narrowing must round-trip; Float32 must be exact; NaN is refused | Retain scoped representability checks; a type kind alone is insufficient |

### Arithmetic result kinds

`getTargetType`, `getSameType` and `calcDataType` in `utils.go` determine result
kinds. Array operands are replaced by their element kinds before promotion.

| Operand kinds | Result selected by `getTargetType` |
| --- | --- |
| Integer + integer | Int64 |
| Numeric pair with a floating operand | Double |
| JSON + integer, either order | Int64 |
| JSON + floating, either order | Double |
| JSON + JSON | JSON |
| Timestamp + timestamp | Timestamptz |
| Geometry + geometry | Geometry |

This table describes the helper, not query admission. `canArithmeticDataType`
and `canArithmetic` run separately and restrict which pairs can reach arithmetic
construction; for example JSON/JSON is not admitted by that compatibility check.
Its integer-left rule is also narrower than the promotion table. Preserve call
order and operand normalization instead of calling the promotion helper alone.

`VisitAddSub` and `VisitMulDivMod` use these helpers for nonconstant operations;
constant pairs are folded earlier. `checkValidModArith` requires integer-convertible
operands for modulo and bitwise operations. Its helper admits JSON as potentially
integer-convertible, which is an operation requirement, not proof that every value
at the JSON path is an integer. Unary bitwise NOT is lowered to XOR with `-1`.

`VisitArrayLength` produces Int64 and encodes a `BinaryArithExpr` with no right
operand. Recognize this special shape before treating every arithmetic node as
binary. Lowered `BinaryArithOpEvalRangeExpr` carries a column, an arithmetic
operand and a comparison value inline: its predicate result is Boolean, while
the arithmetic computation has its own result kind.

## Bottom-up known types

| Native shape | Evidence available | Limitation |
| --- | --- | --- |
| Literal / ordinary column | Payload / schema and column metadata | Complete types need nullability and parameters, not just the legacy kind |
| Arithmetic | Child types plus the applicable promotion and admission rules | JSON-dependent arithmetic may remain unresolved |
| Array length | Explicit operator, legacy Int64 result | Missing/null behavior still determines complete result typing |
| Comparison, IN, logical predicates | Legacy Boolean result kind | Boolean kind alone does not prove nonnullability or a bound operator |
| Named `CallExpr` | Parser `VisitCall` assigns Bool to generic calls | Not a general scalar return-type inference facility; use known signatures for complete typing |

Existing typed facilities worth sharing are
[translation/arithmetic.go](../translation/arithmetic.go), `arithmeticResultType`,
and [translation/calls.go](../translation/calls.go), signature lookup and binding.
The arithmetic helper already derives scalar result nullability from operands,
but assumes admitted numeric scalar types; it cannot simply be called on JSON.
Named-call translation can preserve a Boolean-context call without resolving a
signature, which is not evidence for an arbitrary computed operand's type.

The known-type cache should store only complete established types. Legacy
`ExprWithType.dataType` does not carry optimizer nullability. Reuse existing
complete typing logic where valid, and leave the cache entry absent otherwise.

## Historical C09 differs from range inference

At `bf4ab87322`, `rewriter/term_in.go:resolveInRangeComparisonType` maps JSON
integer literals to Int64, floating literals to Double (except NaN), and strings
to VarChar. C09 membership/range filtering requires compatible concrete-kind
groups. In contrast, C10–C13 range grouping puts both numeric kinds in Double.

Consequently, there is no universal legacy rule “JSON plus an integer literal
means Int64.” Which helper applies depends on the contextual operation. The C09
helper is deleted by the pending retirement; recover its source with
`git show bf4ab87322:internal/parser/planparserv2/rewriter/term_in.go`.

## Shared native pointers and conflict handling

`normalizeTermExpr` reuses the original `ColumnInfo` pointer when it partitions
heterogeneous JSON membership into scalar terms/equalities. For example,
`j["p"] IN [1, "a"]` can produce numeric and string equality branches that share
one column pointer.

Those branches contribute to the same bucket, but each constraint retains its
consuming expression. Resolve types per context and use both the column and
context pointers for translator lookup. Numeric and string branches can therefore
receive distinct types without cloning native columns or merging their domains.
Conflicts within one use still refuse inference. Per-context resolution now
implements this distinction; translator integration remains pending.

## Reuse boundary

Extract pure classification/promotion/comparison logic into a dependency-safe
shared location when implementing collection and resolution. Most parser helpers
are unexported and depend on `ExprWithType`; importing the parent parser into
`type_analysis` would create a dependency cycle through orchestration. Avoid
making the new package depend permanently on the retiring rewriter package.

Reuse the established decisions, but keep parser validation and literal mutation
in their existing phase. Inference consumes an already normalized, bound native
tree and must not change it. It does not register missing function overloads.

The legacy constant-folding guard in
[rewriter/util.go](../../rewriter/util.go), `canFoldPredicateToBoolConstant`, refuses
JSON, nullable fields and missing-path semantics. Preserve the distinction
between type resolution and permission to fold truth values. Native execution,
index paths and complete JSON truth tables remain separate verification work.
