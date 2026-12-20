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

**Status and exact results are tracked in [`docs/state.md`](docs/state.md).** This README is
updated as gates complete; no claim is final until `docs/final_report.md` is complete.

## Repository map

See [AGENTS.md](AGENTS.md) for the durable five-role map (ownership, gates, handoffs, Monte Carlo ownership). The authoritative technical contract is [docs/contracts.md](docs/contracts.md).

| Path | Contents |
|---|---|
| [`docs/contracts.md`](docs/contracts.md) | frozen conventions, interfaces, acceptance gates, scope |
| [`docs/decisions.md`](docs/decisions.md) | decision log with rationale |
| [`docs/state.md`](docs/state.md) | live gate status, risks, handovers |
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

To be filled at Gate N/A with the exact commands for tests, simulation, training, and
verification. The final verification report will contain exact command lines, seeds, configs and
metrics.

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
