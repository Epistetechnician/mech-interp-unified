# R6X protocol: does R6 unit selection, and its causal effect, survive a change of device and dtype? (V60 resolution)

Status: **FROZEN 2026-12-03 before any model forward pass or corpus item read.** Agent W1-P5B (fleet Bottleneck 5). Claim ceiling `LocalDevelopmentUnreviewed` (owner self-attested, NOT independent; the fleet maximum `CrossAgentReproduction` is not claimed). Spend cap **USD 0.00** (`docs/AUTHORIZATION.md` Addendum 11). Nothing in R6 (`docs/protocols/R6-*.md`, `experiments/r6/`, `imports/`) is changed; R6X is a new experiment in new files (`experiments/r6x/`, `tests/r6x/`, `results/r6x/`).

Already done before this commit (no model forward, no item read): model files downloaded and SHA-256 recorded; Gutenberg books fetched from the official `gutenberg.pglaf.org` host (the `www.gutenberg.org` host returned HTTP 503) and each book's SHA-256 checked against `imports/astral-neuron/runs/v54-run/corpus-public.json`; the unchanged `build_corpus_v54.py` was started. Its manifest digest must equal `59c514f0c5a89a1cf046f94a64e4abbe1254158bf3e992f37fbcf5e754a33221` or R6X aborts.

## 0. Hardware substitution (binding, prominent)
The fleet plan specified H100 bf16 vs fp32 arms. This run has one Tesla T4 (Turing sm_75, **no native bf16**) and zero cloud spend, so the arms are:

| Arm | Device | Weights/compute dtype | Notes |
|---|---|---|---|
| `cpu32` | x86 Intel Xeon Platinum 8259CL (torch CPU) | float32 | 6 intra-op threads |
| `t4_16` | CUDA Tesla T4 | float16 (bf16 checkpoint cast to fp16) | readouts accumulated in fp32 |
| `t4_32` | CUDA Tesla T4 | float32 | TF32 disabled (Turing has none) |
| `r6_ref` | A10G select / H100 rank, CUDA fp32 (committed R6) | float32 | no new compute: candidates digest `b4e00aa1...`, swap units from `R6-result.json` |

**bf16 unit-selection characterization is out of scope on this hardware** and is a listed limitation; R6X cannot say whether the V60 MPS-bf16 vs H100-bf16 mismatch is reproduced. R6X can say whether fp32 selection is device-stable (`cpu32` vs `t4_32`), whether a reduced-precision dtype (`t4_16` vs `t4_32`) changes selection, and whether the causal effect of units selected on one arm holds when measured on another.

## 1. Question
V60-local closed with a selection mismatch: the fit-split top-32 reselection on Apple MPS bf16 differed from the H100 selection, so no local result was read. R6 ran on a single device class (CUDA fp32) and claims no cross-device stability. R6X asks: (Q1) how much does the exact R6 unit selection change across `cpu32`, `t4_16`, `t4_32`; (Q2) does the causal T0 effect persist when the 8 swap units selected on arm A are measured on arm B?

## 2. Selection stage (per arm, exactly R6 stages 1 and 3, gate stage skipped, see section 4)
Same model (`Qwen/Qwen3-1.7B-Base`, file SHA-256 recorded), V54 corpus (digest above), `FROZEN6` (layers 8/15/22, k=32 per layer, swap size 8), seed 71, the R6 backend logic (`experiments/r6/qwen3_backend.py`) with only the dtype/device changed:
1. Fit-split gradient-attribution scores for all 3 x 6144 = 18,432 units; top-32 per layer -> 96 candidates; run twice (determinism repeat, Jaccard reported).
2. Rank: single-unit zero-ablation margin effect on the tune split for each own candidate; swap set = top 8 (R6 tie-break).

## 3. Pre-registered selection metrics (descriptive, every pair of arms incl. `r6_ref` where its data exist)
- Jaccard of the 96-candidate sets; Jaccard of the 8-unit swap sets; exact digest match with R6 (`b4e00aa1...`) and with the R6 swap units.
- Spearman rank correlation of the fit scores over all 18,432 units, and over the union of the two arms' candidate sets; Spearman of tune single-unit effects over the intersection of the two arms' candidate sets.
- Boundary gap: the |score| difference between rank 32 and 33 per layer, relative to the median |score difference| between arms over the candidate union (a near-tie diagnostic for V60).

## 4. Transfer stage (causal; Q2)
For each target arm B in {`cpu32`, `t4_16`, `t4_32`} and each distinct swap set S_A (A in {`cpu32`, `t4_16`, `t4_32`, `r6_ref`}):
- Measurement: R6 task **T0** (all-position class swap of S_A to the opposite-class fit mean, means computed on B from B's fit-split `unit_stats`) on the assess split; result = mean margin drop (sing, plur, all). T0 is the primary R6 test (the decision rule's DoesNotReplicate branch). L and P are not run (cost; limitation).
- Matched-random control (AGENTS rule 6): **1000** draws on B, matched to B's own swap set S_B with B's magnitude and the R6 pool rule (layer + magnitude bin, candidates excluded), seed 72 (= R6 seed 71 + 1). Every S_A on B is compared with the same B control distribution.
- Null-calibrated known-bad control on B before any T0 row is read: V51 null gate (`v51.null_gate`, imported frozen z_null 4.0, z_signal 10.0, min_effect 0.5) on B's own 96 candidates over the tune split (20 sign-flip draws + analytic flip scale, zero ablation). If it fails, B is `InstrumentNotValid` and none of its T0 rows are read as evidence. The full gate v3 (2 x 1000 matched draws on tune) is not rerun (cost); R6's gate v3 (InstrumentValid, A10G) is cited, not reproduced.
- Support rule (doc 201 / `v60._supported`, unchanged): selected sing drop > control max sing AND plur drop > control max plur AND combined drop >= 0.1. One-sided rank p reported (floor 1/1001). Multiplicity: at most 12 (S_A, B) rows; a row is additionally flagged Bonferroni-significant iff p <= 0.05/12. The control-max rule is the gate.
- Retention (descriptive): T0(S_A on B) / T0(S_B on B).

## 5. Compute-budget rule (data-blind, fixed now)
Before a stage over a split runs on an arm, one unhooked forward pass over that split is timed (no readout stored or looked at). If the projected stage time exceeds **4.5 h**, the stage runs on the first N items of that split in `v50.digest(id)` order, N = the largest of {800, 400, 200, 100, 50} that fits; the N used is reported per arm and stage. This applies to `rank` (97 tune passes) and `T0` (1000 + n_sets assess passes). Fit-split scores and `unit_stats` always use the full fit split. A stage that still exceeds 8 h is `NotCompleted`, not retried.

## 6. Pre-registered classification (V60 resolution), all outcomes reported with equal prominence
- `SelectionStable`: candidate and swap sets identical across `cpu32`, `t4_16`, `t4_32`.
- `SelectionVariesEffectTransfers`: not stable, and every (S_A, B) row on every instrument-valid B is supported.
- `SelectionVariesEffectDoesNotTransfer`: some (S_A, B) row on an instrument-valid B is not supported (named).
- `InstrumentNotValid` / `NotCompleted` per target, named.
Sub-labels (descriptive): instability attributed to *dtype* if `t4_16` differs from `t4_32` while `cpu32` = `t4_32`; to *device* if `cpu32` differs from `t4_32`.

## 7. Abort rules
Model or corpus digest mismatch; NaN/inf in any arm's scores (that arm is `NumericallyInvalid`, reported, others continue); a frozen value or `FROZEN6_DIGEST` changed; any download not covered by Addendum 11; any paid action.

## 8. Limits
One model, one task family, one corpus, one T4 and one CPU host, three arms; no bf16 arm; T0 only; gate v3 not rerun; control matched to B's native swap set, not to each transferred set; torch 2.9.1 / transformers 4.57.3 here vs torch 2.12-2.13 / transformers 5.8.1 in R6 (a further numerics difference that is confounded with device for the `r6_ref` comparisons). No circuit, mechanism, general, independent or SOTA claim.

## 9. Evidence
Committed: this protocol (before any run), `experiments/r6x/` code and hermetic tests, `results/r6x/` aggregates (per-arm selection digests, metrics, transfer table), a manifest with SHA-256 of every committed artifact, an OpenSSH ed25519 signature of the manifest, and spend rows `{timestamp, agent_id: W1-P5B, provider: devin-t4, node_id, gpu: T4, duration_s, usd: 0, artifact_sha256}`. Raw scores, activations, corpus text and keys stay in `~/.mech-interp-private/r6x/` (0700) and are deleted within 72 h.

## Addendum 1 (2026-12-03, committed with the code, before any model forward pass)
Implementation detail, no threshold changed: if R6's fit-score backward over a 128-item batch does not fit in an arm's device memory, the same batches are split into sub-batches of 64, then 32, then 16 for the backward pass (`experiments/r6x/qwen3x_backend.py`). Gradient sums are additive, so only the floating-point summation order changes; the sub-batch used is reported per arm (`score_sub_batch`). The Gutenberg book 113 was not served with the expected bytes by `gutenberg.pglaf.org` (a newer revision); the byte-exact file (SHA-256 `6b0bb5fb...`, as in the V54 public manifest) was taken from the Internet Archive capture of `www.gutenberg.org/cache/epub/113/pg113.txt` at 2026-08-14. The unchanged V54 builder then reproduced the frozen manifest digest `59c514f0...` exactly (800/800/800).
