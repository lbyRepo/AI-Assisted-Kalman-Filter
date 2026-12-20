# DLKF reproduction testbed

Reproduction and independent verification testbed for:

> S. Li, M. Mikhaylov, T. Pany, R. Menghani, N. Mikhaylov, **Deep-Learning-Assisted Kalman
> Filter for GNSS/MEMS IMU Integration in GNSS-Denied Environments**, *NAVIGATION* 73 (2026),
> DOI 10.33012/navi.787. Local paper: `shuoli_2026.pdf`.

The testbed implements

- a 15-state error-state, loosely coupled GNSS/INS Kalman filter (conventional baseline),
- the paper's DLKF mechanism: a 9-state filter whose 9×6 Kalman gain and 6-D body-axis IMU
  correction are produced by a CNN-LSTM, trained end-to-end through the filter,
- a 3-D trajectory/IMU/GNSS simulator with an ADIS16465-class industrial IMU profile (Allan-derived
  ARW/VRW, 1σ Gauss–Markov bias instability, on/off step bias) and a BNO055-like secondary profile,
- a verification suite: fully-aided checks, 50 paired Monte Carlo trials with a 60 s GNSS outage
  (industrial IMU, held-out trajectories), and open-data pilots (i2Nav-Robot; UrbanNav if feasible).

**Status: all gates accepted and final report released.** Gate N, Gate A, Gate C, Gate V and
Gate M were independently audited/accepted; the final report is
[`docs/final_report.md`](docs/final_report.md) (SHA-256 `b8b0f9a825c2d3b62aaf127629ed6876d7408d0aa99f178ed4c21cd0c43fba38`).

**Headline result:** the implementation and all gates are independently verified at pilot scale.
The gate-qualified 50-pair simulation primary is an **honest negative** for the pilot-scale 30-D
learned filter under the OOD 60 s outage / 300 s horizon: conventional mean 2D outage RMS
**19.96 m** vs learned **36.14 m**; paired learned−conventional **+16.19 m** (trial 95% CI
[10.56, 21.87]; cluster [9.64, 22.97]); 13/50 learned wins. The real pilot is limited and negative
(no gate-qualified real-pilot outage; D037-B not run). Gate M attributes the result predominantly
to the 9-state shell having no bias states and an effectively static/weak learned policy, plus
pilot-scale training/objective limitations, with OOD amplification; implementation/leakage
defects were ruled out. This is not a refutation of the paper's paper-scale claim. Live detail:
[`docs/state.md`](docs/state.md).

**Gate evidence:** [final report](docs/final_report.md) ·
[verification report](verification/reports/verification_report.md) ·
[critic Gate C](docs/critic_report.md) / [activation addendum](docs/critic_report_activation_addendum.md) ·
[critic Gate V](docs/critic_report_gate_v.md) ·
[critic Gate M](docs/critic_report_gate_m.md) ·
[Gate M mechanism](docs/nav_gate_m_mechanism.md).

## Repository map

See [AGENTS.md](AGENTS.md) for the durable five-role map (ownership, gates, handoffs, Monte Carlo ownership). The authoritative technical contract is [docs/contracts.md](docs/contracts.md).

| Path | Contents |
|---|---|
| [`docs/contracts.md`](docs/contracts.md) | frozen conventions, interfaces, acceptance gates, scope |
| [`docs/decisions.md`](docs/decisions.md) | decision log with rationale |
| [`docs/state.md`](docs/state.md) | live gate status, risks, handovers |
| [`docs/final_report.md`](docs/final_report.md) | final released report: scope, results, mechanism, limits, traceability |
| [`AGENTS.md`](AGENTS.md) | durable five-role map, ownership, gates, Monte Carlo/plot ownership |
| [`docs/references.md`](docs/references.md) | external references, including the SensorFusionDemo Monte Carlo plotting contract |
| `docs/nav_api.md`, `docs/ai_api.md` | exact public APIs and assumptions |
| `src/dlkf/nav/` | frames, mechanization, shared PyTorch error-state core, simulator, features |
| `src/dlkf/nn/` | CNN-LSTM policy, losses, training, inference |
| `configs/` | frozen experiment configs |
| `tests/` | unit, gradient, parity, leakage, and integration tests |
| `verification/` | open-data preparation, verification scripts and reports |
| `artifacts/` | checkpoints, logs, verification predictions/metrics/figures |
| `data/` | raw downloads (gitignored) and manifests |

## Conventions at a glance

- Navigation frame NED; IMU body frame FRD; WGS-84; Hamilton scalar-first `q_nb` (body→NED).
- Error state `x = true − estimate`; attitude `R_true = Exp([δψ]×) R_hat`; feedback then reset.
- Conventional: 15 states `[δp, δv, δψ, δb_a, δb_g]`; learned: 9 states `[δp, δv, δψ]` with
  DNN K(9×6) and IMU correction(6); no DNN call and held correction during GNSS outages.
- 50 Hz IMU, 1 Hz GNSS, 1 s (M=50) windows; the 30-D LSTM input (paper-consistent) is primary,
  with the 31-D CNN-scalar extension reported as an ablation/sensitivity (D040; D006 superseded).
- Production initialization is data-only (`align_gnss_aided`); reference PVA is used only for
  loss/scoring (or labelled test-only oracles).

## Quickstart

```bash
# Full nav+AI test suite (116 passed; includes 2 Gate M default-off hook tests)
MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q

# Verification suite under the activated v0.6 + D039 protocol (68 passed, 1 state-aware skip)
python3 -m pytest verification/tests -q
```

Frozen evidence: primary learned checkpoint `artifacts/checkpoints/ai/pilot_30d/best.pt`
(SHA-256 `611d1e98…`); final conventional baseline `configs/nav_conventional.yaml`
(SHA-256 `62ef439f…`); accepted protocol v0.6 target SHA-256 `1c4f8064…`; Gate V 50-pair and
real-pilot evidence under `artifacts/verification/`; Gate M diagnostics under
`artifacts/logs/nav_gate_m/` (DIAGNOSTIC, not Gate V). Exact Gate V commands, seeds, config/approval/
activation hashes and plots are in the [verification report](verification/reports/verification_report.md)
and [final run plan](verification/reports/final_run_plan.md). Training configs/commands are in
[`docs/ai_api.md`](docs/ai_api.md), `configs/ai_*.yaml`, and the [Gate A report](artifacts/logs/ai/gate_a_report.md).

## Data

Open data: [i2Nav-Robot](https://github.com/i2Nav-WHU/i2Nav-Robot) is the primary source, but its
official portal was login-blocked at acquisition time. The verified pilot subset is six sequences
(~2.6 h) from the independent academic mirror documented in D030, using the ADIS16465 IMU and
OEM7 1 Hz positions; the six-of-ten-sequence subset, upstream GPLv3 academic-only terms, and the
mirror provenance are recorded in the verification manifest/report. [UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset)
is secondary. Raw datasets are not redistributed here; download/preparation scripts, manifests,
and checksums live in `verification/` and `data/manifests/`. The paper's proprietary 42 h real
data and code are not public; public data support a pilot, not the paper's headline scale.

## Governance

Five roles: orchestrator, nav-engineer, ai-engineer, critic, verification-engineer. Write
ownership and acceptance gates are specified in [`docs/contracts.md`](docs/contracts.md#1-roles-and-write-ownership).
