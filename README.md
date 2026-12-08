# mech-interp-unified

[![CI](https://github.com/Epistetechnician/mech-interp-unified/actions/workflows/ci.yml/badge.svg)](https://github.com/Epistetechnician/mech-interp-unified/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) ![Claims: Unreviewed Local](https://img.shields.io/badge/claims-LocalDevelopmentUnreviewed-orange.svg)

**Unified mechanistic-interpretability workspace consolidating prior neuron-level causal, mechanism-replacement, and SAE/transcoder studies to test and stress-test Goodfire's *"Neural networks are already clean"* thesis.**

This repository brings together immutable, hash-verified imports from three earlier research lines — `composed-zk-benchmark-os` (Astral neuron lane V49–V62 and Lean 4 neuron-gate proofs), `theseus-lab` (mechanism replacement and splitting), and `interpretability-lab-sandbox` (SAE/transcoder harness) — alongside pre-registered reproduction protocols targeting [already-clean.goodfire.com](https://already-clean.goodfire.com/).

- **Synthesis & Claim Ceilings:** [docs/INDEX.md](docs/INDEX.md)
- **Gated Reproduction Protocol:** [docs/REPRODUCTION_PLAN.md](docs/REPRODUCTION_PLAN.md)
- **Governance & Spend Controls:** [AGENTS.md](AGENTS.md) · [docs/AUTHORIZATION.md](docs/AUTHORIZATION.md)

> **Evidence ceiling:** Nothing in this repository is independently reviewed (`LocalDevelopmentUnreviewed`, or `OwnerSelfAttestedLocalDevelopment` where owner-attested). Negative and inconclusive runs are reported with the same prominence as positive ones.

---

## Protocol Status

| Track | Protocol / Scope | Outcome | Record |
| --- | --- | --- | --- |
| **R6** | Second-model causal agreement gate on `Qwen3-1.7B-Base` (layers 8/15/22, `k=32`, 1,000 matched draws, gate v3) | **Replicates** *(single run, unreviewed; T0 `1.437` vs ctl `0.044`, L `1.158` vs `0.038`, P `1.550` vs `0.044`, `p = 0.000999`)* | [docs/protocols/R6-result.md](docs/protocols/R6-result.md) |
| **R4d / R4e** | Powered birth-order clustering & replication (`Pythia-160M` and `Pythia-70M`, fresh text) | **Small replicated effect** *(temporal clustering of token births)* | [R4d-result.md](docs/protocols/R4d-result.md) · [R4e-result.md](docs/protocols/R4e-result.md) |
| **R4** | Offshoot trajectory check | **Confounded** *(passes frozen rule, confounded)* | [docs/protocols/R4-result.md](docs/protocols/R4-result.md) |
| **R4b / R4c** | Growth-vs-stable coherence & initial birth-order similarity | **Unresolved** | [R4b-result.md](docs/protocols/R4b-result.md) · [R4c-result.md](docs/protocols/R4c-result.md) |
| **R5 / R5b** | Planted superposition & privileged-basis causal audit | **Negative / Not validated** *(R5 audit blind to planted superposition; R5b unvalidated)* | [R5-result.md](docs/protocols/R5-result.md) · [R5b-result.md](docs/protocols/R5b-result.md) |
| **R1 / R1b** | `Qwen3-1.7B-Base` token-level neuron audit | **Not validated** *(uninformative about the essay's 90% claim)* | [R1-result.md](docs/protocols/R1-result.md) · [R1b-result.md](docs/protocols/R1b-result.md) |
| **F2** | Planted-flaw organism audit (`audit/results/`) | **0/8 rules gates; 3/8 informed probes** | [`audit/results/`](audit/results/) |

For the full imported historical corpus (Astral Pythia V49–V61, Lean 4.30.0 `neuron-gate-v1`, `theseus-lab` V8/V16–V39, and `interpretability-lab-sandbox`), see [docs/INDEX.md](docs/INDEX.md). Subsequent upstream Astral lanes (V64/V65) continued in `composed-zk-benchmark-os`.

---

## Verification

Verify every byte in `imports/` against [`imports/MANIFEST.json`](imports/MANIFEST.json):

```bash
python3 -I scripts/verify_imports.py
```

Run the repository health gate (lint + model-free unit tests, identical to CI):

```bash
./scripts/check
```

---

## Repository Layout

| Path | Description |
| --- | --- |
| [`imports/`](imports/) | Immutable, byte-exact imports of source research with [`imports/MANIFEST.json`](imports/MANIFEST.json) (SHA-256, source repo, HEAD, dirty state) |
| [`docs/INDEX.md`](docs/INDEX.md) | Cross-line synthesis: every result, status, claim ceiling, and what it does not show |
| [`docs/REPRODUCTION_PLAN.md`](docs/REPRODUCTION_PLAN.md) | Gated claim-by-claim reproduction and improvement protocol |
| [`docs/protocols/`](docs/protocols/) | Pre-registered protocol specifications and result records (`R1`–`R6`) |
| [`docs/AUTHORIZATION.md`](docs/AUTHORIZATION.md) | Spend ceilings and paid compute ledger (USD 35.00 cap for R6, ~USD 25.2 spent; no cap granted for new work) |
| [`audit/`](audit/), [`bench/`](bench/), [`experiments/`](experiments/) | Evaluation harnesses, planted-flaw audits (`F2`), and experiment runners |
| [`scripts/verify_imports.py`](scripts/verify_imports.py), [`scripts/check`](scripts/check) | Import SHA-256 verifier and CI health gate |
| [`AGENTS.md`](AGENTS.md) | Experimental discipline: pre-registration, null-calibrated controls, claim ceilings, and spend gates |

---

## Governance & Non-Claims

- **`imports/` is immutable:** All new work lands in new files; `scripts/verify_imports.py` must stay green.
- **No retuning after seeing data:** Protocols, matched-random controls (`>= 1000` draws), and thresholds are committed before execution.
- **No independent or general claims:** Results do not establish independent replication, cross-device stability, circuits, or production interpretability guarantees.

## License

[MIT](LICENSE)
