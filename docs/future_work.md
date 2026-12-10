# Future work

## Journal extension

## Deferred features

### Health monitoring, cut from the reduced scope (2026-12-08)
From `docs/health_monitoring_plan.md` §2–§8; the reduced scope is §0a there.
- DC current in the copper planes (IR drop, current density, one-way Joule coupling) on the same
  layered M-matrix operator; needs a power net in the sampler and a new dataset version.
- Damage maps and remaining-life ranking (rainflow + Miner, Arrhenius, Black, CAF) with certified
  damage intervals; needs failure-model constants filed in `docs/refs/`.
- Moisture diffusion and the CAF index.
- Online drift detection (conformal test martingales / conformal CUSUM).
- Neural fault classifier with conformal prediction sets; sensor-FNO field reconstruction.
- Contracts v1.1: faults F2 (delamination), F6 (copper damage), F7 (sensor fault), and the
  `sensor_frame` and `health` messages.
- A physical sensor rig (would reopen the 2026-11-13 no-hardware decision).

## Open questions
