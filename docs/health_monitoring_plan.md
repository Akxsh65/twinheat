# PCB health monitoring: literature review and integration plan

Draft of 2026-12-08 (week 8 of 12). **A proposal, not a requirement.** Nothing here changes CLAUDE.md, a
spec, a contract or a frozen config. Every item marked **DECIDE** goes to its owner (CLAUDE.md §0 rule 2,
§17). No source below is in CLAUDE.md §16: each one was found by a web search on 2026-12-08, and only its
abstract or search snippet was read. **None may be cited in the report until a team member has read it and
added it to §16 and `docs/refs/`** (§0 rules 10 and 12). Confidence: **High** = several independent
sources, **Medium** = one source, abstract only, **UNVERIFIED** = remembered, or not confirmed in the text
retrieved. No constant for any failure model is given here on purpose (§0 rule 1). Each one is listed
under "Missing information" (§9).

---

## 0 · The idea in one paragraph

TwinHeat now answers one question with a guarantee: *how hot will this design get?* A health-monitoring
system answers three more: *is this board still behaving like its design?* (detection), *what has gone
wrong, and where?* (isolation and estimation), and *how much life is left?* (prognostics). The proposal is
to answer all three **with TwinHeat's existing pieces**:

- the M-matrix certificate (Lemma 2), so that a surrogate error is never mistaken for a fault;
- the conformal layer, so that the false-alarm rate is bounded;
- the batched GPU PCG, used to test many fault hypotheses at once;
- the viewer, which shows what is wrong and where.

Heat stays the hub, because most physics-of-failure mechanisms are driven by temperature. Two more physics
are added: DC current in the copper planes, and (optionally) moisture. Each uses the same layered M-matrix
operator, so Lemma 2 still applies. The rest of this page is what the literature says (§1), what to build
(§2 to §5), how it maps onto the three subjects (§6), how to test it (§7), and when to do it (§8).

---

## 0a · Reduced scope (proposed 2026-12-08; this replaces §8's tiers)

The full plan below is too large for weeks 8 to 12. The reduced scope keeps only what reuses
existing TwinHeat pieces, needs no contract change and no GPU, and can be shown end to end.
Everything else in §2 to §8 becomes future work (`docs/future_work.md`).

| Keep | What | Status |
|---|---|---|
| Faults | F1 vias, F3 fan off / fouling, F4 heat-sink loss, F5 power drift (`health/faults.py`) | done (PR #88) |
| Detection | certified residual + conformal p-value (`health/detect.py`) on a fixed, simple sensor set | core done; sensor set and experiment to do |
| Isolation | after an alarm, solve the few candidate faults on that board (one per fault type and location, a few dozen at most) and keep those consistent with the readings. Lemma M gives a free elimination: if any sensor reads *lower* than certified healthy, no monotone fault (F3/F4/F5) can explain it, so only F1 remains. | to do; CPU, batched GPU timing optional |
| One experiment | false alarms ≤ α on healthy boards (HM1); certification removes surrogate-caused false alarms (HM2); detection rate per fault and severity (HM3, curves); isolation accuracy | to do |
| Viewer | a health panel in replay mode, read from an offline JSON: sensor dots, alarm badge, the isolated fault highlighted | to do (G) |

**Cut (future work):** DC physics, damage maps / RUL, moisture and CAF, online drift detection,
neural fault classifier, sensor-FNO, contracts v1.1 (F2, F6, F7, new messages), hardware.

**Decisions still needed (small):** sensor cells (layer, y, x), sensor noise σ (from a datasheet in
`docs/refs/`), one severity per fault type for the experiment, α, and the score that maps ρ to a
scalar.

**Time:** about 1 to 1.5 weeks of calendar time once those are decided, so it can finish before the
week-10 freeze (27 Dec).

**Checklist (updated as work lands):**
- [x] 1. Plan and reduced scope agreed
- [x] 2. Fault injector F1/F3/F4/F5 + Lemma M tests (`health/faults.py`)
- [x] 3. Certified residual + conformal p-value (`health/detect.py`)
- [x] 4. `config/health.yaml` holding only the open decisions + validated loader (`health/config.py`)
- [x] 5. Sensor model (`health/sensors.py`)
- [x] 6. Detector pipeline: certified reference field, frame score, false-alarm test (`health/detect.py`)
- [x] 7. Candidate-fault isolation + Lemma M elimination (`health/isolate.py`)
- [x] 8. Experiment script HM1–HM3 + isolation accuracy, smoke-tested (`experiments/health_e1.py`)
- [x] 9. Replay JSON exporter for the viewer (`health/export.py`)
- [x] 10. Viewer health panel (`viewer/src/health.js`, written for G to review; not yet checked in a headset)
- [x] 11. CLAUDE.md §3 and `docs/future_work.md` updated
- [x] 12. `config/health.yaml` values confirmed by N, M, G and `provisional: false` (2026-12-09, decisions.md); tagged `v3.1-health` (6110bf5)
- [x] 12a. Sensors under each via array (`via_array_sensors: L4_centre`, per-board layout)
- [ ] 13. Reported run on a tagged commit, figure with footer. Runbook: `bash experiments/health_e1_rvcse.sh` on rvcse
  (checks out `v3.1-health` in its own worktree, predicts μ on GPU 2 or with `DEVICE=cpu`, smoke run, reported run,
  bundle at `/media/rvcse22/CSERV/health_e1_results.tgz`, pushes `m/health-e1-results` if git can)
- [ ] 14. PR review by N and M, merge

---

## 1 · Literature review

### 1.1 What PHM for electronics is, and where TwinHeat sits

| Strand | What it says | Sources | Conf. |
|---|---|---|---|
| Three approaches to PHM | PHM for electronics uses three approaches: data-driven, model-based (physics-of-failure, PoF) and fusion. It began in avionics. Board-level PoF models are scarce. | [TU Delft study](https://repository.tudelft.nl/file/File_47bda9bc-94fa-4bc3-b7e7-b0cd746cc146); Wileman, Perinpanayagam & Aslam, [Appl. Sci. 2021](https://eprints.whiterose.ac.uk/id/eprint/226973/1/applsci-11-02679-v2.pdf); Ahsan, Stoyanov & Bailey 2016, [data-driven PHM for automotive electronics](https://e-space.mmu.ac.uk/624875/1/D26_PAPER.pdf); [CALCE modelling approaches](https://neo-calceweb.eng.umd.edu/articles/free/modeling_approaches_PHM.pdf) | Medium |
| Why not handbook failure rates | MIL-HDBK-217-style constant failure rates are widely criticised. The PoF community holds that reliability should be predicted **only when the component layout and the exact thermal map are known**. That is TwinHeat's output. | National Research Council, [*Reliability Growth*, App. D](https://www.nap.edu/read/18987/chapter/17); Pecht & Kang 1988, [CALCE abstract](https://web.calce.umd.edu/articles/abstracts/1988/ANL51.html); Gu & Pecht 2007, [CALCE](https://web.calce.umd.edu/articles/abstracts/2007/methods.htm) | Medium (several sources, abstracts only) |
| Fusion and physics-informed PHM | Fusion of PoF and data trending. Recent reviews argue that physics constraints prevent physically impossible predictions, and caution that some claimed benefits lack evidence. | [CALCE hybrid approach 2008](https://web.calce.umd.edu/articles/abstracts/2008/Data_Driven_Aproach_PHM_paper_for_special_issue_Dr_Pecht_formated.html); Fink et al., [arXiv 2509.21207](https://arxiv.org/abs/2509.21207v1); Braun, Raible & Huber, [arXiv 2608.10047](https://arxiv.org/pdf/2608.10047); [Appl. Math. Modelling vol. 124 review](https://hal.umontpellier.fr/FONISEN-X-OAD/hal-04290849v1) | Medium |
| Thermal digital twins for health | Fraunhofer ISIT fits a compact thermal model, then tracks degradation through thermal impedance (power modules). Siemens and imec (MIRELAI) use an augmented Kalman filter on a reduced thermal model to estimate the heat-transfer coefficient from sparse sensors. Their robust sensor placement did **not** clearly beat the baseline, because sensors on FR-4 are hard to read near chips. Liu et al. 2025 estimate SiC MOSFET on-resistance (a health indicator) from a thermo-electrical twin and PCB temperature sensors. | [Fraunhofer ISIT](https://www.isit.fraunhofer.de/content/dam/isit/de/dateien-2026/messen/Digital%20Twin.pdf); Siemens blogs [1](https://blogs.sw.siemens.com/art-of-the-possible/towards-robust-optimal-sensor-placement-for-thermal-digital-twins-in-electronics/), [2](https://blogs.sw.siemens.com/art-of-the-possible/realizing-reliable-microelectronic-systems); Depaola & Moens, THERMINIC 2025, [Zenodo](https://zenodo.org/records/17542541); [Worch 2026 digital-twin paper](https://cse.sc.edu/~adowney2/publications/Journal_publications\Worch2026DigitalTwinBased/Worch2026DigitalTwinBased.pdf) | Medium |

**Gap the search found.** No source pairs (i) a fast neural surrogate of a full multilayer PCB thermal field with
(ii) a **guarantee** that separates surrogate error from a real fault, or with (iii) a false-alarm bound. The
closest work (MIRELAI) uses a reduced-order model and a Kalman filter, with no certificate. This is a gap
in **one search pass**. It still has to go through a proper novelty search (§8, week 8) before anyone
calls it new.

### 1.2 Failure mechanisms a PCB monitor must cover

| Mechanism | Driver(s) | Standard model | What TwinHeat can supply | Sources | Conf. |
|---|---|---|---|---|---|
| Solder-joint thermal fatigue | cyclic ΔT, mean T, CTE mismatch, distance from the neutral point | Coffin–Manson / Engelmaier power law (later versions add lead-free and dwell). Cycles are counted by rainflow and summed by Miner's rule. | ΔT and T_mean at every pad under a power-cycling profile | [Wikipedia: solder fatigue](https://en.wikipedia.org/wiki/Solder_fatigue) (secondary); [SAC305 modified Engelmaier, PMC4121147](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4121147/); [FE digital twin + RUL, tram field data (tm 2025)](https://www.degruyterbrill.com/document/doi/10.1515/teme-2025-0056/pdf); [ML lifetime, PMC7481227](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7481227/) | Medium |
| Mission-profile damage | load profile → T_j(t) → cycles → damage | Rainflow + (Arrhenius-)Coffin–Manson + Miner. A 2025 Fraunhofer study shows large disagreement between lifetime models. Profile accuracy is the main limit. | the T(t) trace at each component, fast enough to run many profiles | [AAU IGBT lifetime thesis](https://projekter.aau.dk/projekter/files/79982590/Lifetime_estimation_of_IGBT_power_modules.pdf); [Morel & Morel, Energies 2024](https://mdpi.com/1996-1073/17/18/4589); [Fraunhofer 2025](https://publica.fraunhofer.de/handle/publica/489033); [PLECS rainflow demo](https://docs.plexim.com/plecs-demos/motor-drives/rainflow-counting/) | High (several agree) |
| Electrolytic-capacitor wear-out | temperature (Arrhenius), electrical stress | ESR rise / capacitance loss. NASA tracks state of health with a Kalman filter and gives RUL. **A public, real aging dataset exists.** | capacitor case temperature from the board field | Celaya, Kulkarni, Biswas & Goebel, [NASA NTRS](https://ntrs.nasa.gov/api/citations/20110023769/downloads/20110023769.pdf); [data.gov record](https://catalog.data.gov/dataset/towards-prognostics-of-electrolytic-capacitors) | Medium |
| Conductive anodic filament (CAF) | humidity, T (Arrhenius), bias V, conductor spacing, resin | Several empirical MTTF forms; no agreed failure criterion; constants fitted per laminate | T per via pair; spacing from the record; RH as an input | [Yung, HKPCA](https://smtnet.com/library/files/upload/0_2013418103623.pdf); [IPC presentation](https://www.ipc.org/system/files/technical_resource/E24%2600007.pdf); [Isola test method](https://www.isola-group.com/wp-content/uploads/Standardizing-a-Test-Method-for-Conductive.pdf); [IEC 61189-5-503 preview](https://www.vde-verlag.de/iec-normen/preview-pdf/info_iec61189-5-503{ed1.0}b.pdf) | Medium (sources disagree on the form) |
| Moisture ingress | RH, T | Fickian diffusion through the resin only, with Arrhenius diffusivity. Links to electrochemical migration and popcorning. | the same FV machinery (a diffusion PDE) | [CALCE 1999](https://web.calce.umd.edu/articles/abstracts/1999/ingresslam.htm); [IPC/Intel humidity paper](https://www.ipc.org/system/files/technical_resource/E40%26S36_03%20-%20Junaid%20Shafaat.doc.pdf); [NASA NEPP moisture report](https://nepp.nasa.gov/DocUploads/B9C0B2A1-4C69-4CB5-94863C560CBB0B19/Moisture-Characteristics-3-part-NEPP-report.pdf) | Medium |
| Electromigration / via current | current density J, T | Black's equation: a power law in J times an Arrhenius term. The exponent is reported between 1 and 3. **No PCB-via-specific source was found.** | J from a DC plane solve, T from the thermal field | [TU Wien thesis §1.4.3](https://www.iue.tuwien.ac.at/phd/rovitto/node24.html); [via arrays, arXiv 1801.08281](https://arxiv.org/pdf/1801.08281) | Medium for the form; **no PCB constants** |
| DC IR drop and Joule heating | current in planes, vias, traces | DC conduction on planes (a Laplacian). Joule power I²R is the source term of the thermal solve. Because copper resistivity rises with T, two-way iteration is used. | the same layered operator, with electrical sheet conductance | [Siemens HyperLynx DC Drop](https://eda.sw.siemens.com/en-US/pcb/hyperlynx/power-integrity/hyperlynx-dc-drop); [Altium PDN Analyzer](https://www.altium.com/documentation/altium-designer/pdn-analyzer-v2); [two-way DC-IR/thermal, NSF PAR 10465872](https://par.nsf.gov/servlets/purl/10465872); [4-layer 7 A FEA, bipcm-2025-0014](https://reference-global.com/article/10.2478/bipcm-2025-0014) | Medium |
| Thermomechanical warpage | CTE mismatch, T field | Linear elasticity with a thermal load. Neural surrogates are recent (2026 preprints, packages rather than PCBs). | T field as the load | WarPGNN, [arXiv 2603.18581](https://arxiv.org/pdf/2603.18581v1); WarpagePINN, [arXiv 2607.00364](https://arxiv.org/abs/2607.00364) | Medium |
| Vibration fatigue | PSD, board modes, component position | Steinberg's allowable board displacement (beam model with an empirical constant) | not thermal; would need a modal solver | [Altair, Steinberg's method](https://altair.com/resource/simulation-based-assessment-of-vibration-fatigue-in-printed-circuit-boards-using-steinbergs-method); [Sandia OSTI 1239092](https://www.osti.gov/servlets/purl/1239092) | Medium |

### 1.3 How health is sensed in situ

| Signal | Finding | Sources | Conf. |
|---|---|---|---|
| Daisy-chain DC resistance | Robust and simple, but it reacts **late**: no warning before the first resistance spike. Failure criteria differ (IPC-SM-785 discontinuity, or a 20 % rise). | [TU Delft](https://repository.tudelft.nl/file/File_c904cb27-4d68-45a9-8817-ef276cbb0ab1); [NSF PAR 10593475](https://par.nsf.gov//servlets/purl/10593475) | Medium |
| RF impedance / TDR | Gives precursors (detected by a sequential probability ratio test) while DC resistance stays flat | [CALCE, RF impedance](https://neo-calceweb.eng.umd.edu/articles/free/Prog_Interconnect_Degrad_RF_Imped.pdf) | Medium (one group) |
| Thermography / inverse heat conduction | Delaminations can be reconstructed from IR thermography by inversion, but the forward solves are slow. Thin delaminations are hard to see. No source found for via-barrel cracks. | [IEEE 8889418](https://ieeexplore.ieee.org/document/8889418); [NASA NTRS 20110011183](https://ntrs.nasa.gov/api/citations/20110011183/downloads/20110011183.pdf); [PCB NDT review, PMC10975778](https://pmc.ncbi.nlm.nih.gov/articles/PMC10975778) | Medium |
| Sparse thermal sensors + reconstruction | Voronoi-CNN rebuilds a full field from any number and placement of sensors. Follow-ups apply it to temperature. | Fukami et al., [Nat. Mach. Intell. 2021 / arXiv 2101.00554](https://arxiv.org/abs/2101.00554v1); [arXiv 2512.01196](https://arxiv.org/pdf/2512.01196); [arXiv 2408.12531](https://arxiv.org/pdf/2408.12531) | Medium-High |
| Sensor placement | QR pivoting is fast but tends to overfit and to cluster sensors. Physics-driven placement is competitive. Sensors placed far from heaters do worse. | [arXiv 2409.18423](https://arxiv.org/pdf/2409.18423v1); [arXiv 2206.13968](https://arxiv.org/pdf/2206.13968); [physics-driven OSP](https://ouci.dntb.gov.ua/works/4VjA2zX4) | Medium |

### 1.4 Statistical tools that already match TwinHeat's conformal layer

| Tool | What it gives | Sources | Conf. |
|---|---|---|---|
| Conformal p-values for outliers | Finite-sample control of false alarms when a new board is compared with a healthy reference set. Benjamini–Hochberg (BH) stays valid across many boards; there are calibration-conditional variants. | Bates, Candès, Lei, Romano & Sesia, *Ann. Statist.* 2023, [arXiv 2104.08279](https://arxiv.org/abs/2104.08279v1) | High |
| Conformal test martingales, conformal CUSUM | **Online** change detection under the i.i.d. null, with false-alarm control from Ville's inequality (UNVERIFIED wording). Retrain-or-not decisions. Caveats: low power under some shifts, and the reference set gets contaminated after a change. | Vovk, [*Stat. Sci.* 2021](https://projecteuclid.org/journals/statistical-science/volume-36/issue-4/Testing-Randomness-Online/10.1214/20-STS817.pdf); [Retrain or not, arXiv 2102.10439](https://arxiv.org/pdf/2102.10439.pdf); [conformal CUSUM, arXiv 2412.03464](https://arxiv.org/html/2412.03464v1); [harmful-shift tracking, arXiv 2110.06177](https://arxiv.org/pdf/2110.06177); [Shaer et al., arXiv 2602.13848](https://www.arxiv.org/pdf/2602.13848) | High (one author line, several papers) |
| Conformal classification sets | Prediction **sets** of fault classes with coverage | Angelopoulos & Bates (already in `docs/refs/angelopoulos_bates_cp.txt`) | High |

---

## 2 · How it plugs into TwinHeat: the architecture

```
                 (design time: unchanged)                   (in service: NEW)
 record ─► FNO ensemble ─► gate (G5/G6) ─► certify   sensor frame y(t) + operating point u(t)
                                │                              │
                                ▼                              ▼
                  healthy reference field θ₀ ◄──────── H1 DETECT  certified residual + conformal p-value / CTM
                  + Lemma 2 interval at sensors                │ alarm
                                                               ▼
                                         H2 ISOLATE  batched PCG over K fault hypotheses (warm-started from θ₀)
                                                    + surrogate classifier → conformal set of fault classes
                                                               │
                                                               ▼
                                         H3 ESTIMATE  fault severity by inversion (differentiable FNO), verified
                                                    by one exact solve (Lemma 2 again)
                                                               │
                                                               ▼
                                         H4 PROGNOSE  T(t), J(t), RH(t) → damage maps (rainflow + Miner, Arrhenius,
                                                    Black, CAF) → certified damage interval → risk ranking / RUL
                                                               │
                                                               ▼
                                         viewer "health mode": sensors, alarm, fault posterior, damage layers
```

Without hardware (decision of 2026-11-13), the "board in service" is a **simulated twin**. The exact
solver generates sensor frames from records into which degradation has been injected, plus a sensor
noise model. This is a simulation study, and the report must say so, just as it does for the thermal
claims. **DECIDE (all three):** does the teacher's request reopen that decision for a small sensor rig?
See §10, risk R1.

---

## 3 · The four stages in depth

### 3.1 Fault library: degradations as parameter changes (N)

Each mechanism changes one parameter that the existing model already has. The exact solver therefore
produces faulty boards with no new physics:

| Fault | Physical cause | Parameter change in §7.2 | Sign of the effect (M-matrix) |
|---|---|---|---|
| F1 via-array degradation | barrel crack, voids | ν ↓ inside one `via_arrays` rectangle → g_lm ↓ | L1 rises under the chip, L4 falls: a **dipole** signature; no global sign |
| F2 delamination | moisture, reflow, cycling | k_FR4,z term → about 0 in a region (vias still conduct) | same as F1, over a wider area |
| F3 cooling loss | fan failure, dust, blocked airflow | h_top ↓ in `forced_zone` or everywhere | θ rises **everywhere** (see the note below) |
| F4 heat-sink detachment | loose clamp, failed TIM | a Dirichlet edge is removed | θ rises everywhere (same argument) |
| F5 component drift | ESR rise, R_ds,on rise, leakage | P_i ↑ for one chip | δθ = A⁻¹ δq ≥ 0: a non-negative bump centred on the chip |
| F6 copper damage | trace or plane crack | G_l ↓ along a line segment | local; heat dams up on one side of the crack |
| F7 sensor fault | drift, open sensor | no physics change; y is offset | a single-sensor signature (must not be read as a board fault) |

Note on the sign column. When A′ ≤ A entrywise (h ↓ or Dirichlet removed: the diagonal shrinks, the
off-diagonals do not change) and both are nonsingular M-matrices, A′⁻¹ ≥ A⁻¹, so θ′ ≥ θ for q ≥ 0. This is
a standard M-matrix comparison result (**UNVERIFIED** from memory; N to check, and to find a citable
source). Conductance faults (F1, F2, F6) change diagonal and off-diagonal entries together. They have
**no** global sign, which is why they need hypothesis testing rather than a threshold.

Severity is a scalar s ∈ (0, 1] for each fault, such as the fraction of ν that remains. The ranges and
priors are **DECIDE (N)**: no number is invented here. Records get an additive `faults: [...]` field, a
contracts minor version 1.1 that needs the three signatures (CLAUDE.md §10).

### 3.2 H1: detection with a certified residual (M, with N for the certificate)

At sensor locations S (|S| small, for example a handful of points on L1 and L4), measurement y, healthy
prediction μ:

1. **Deterministic layer.** Lemma 2(c) gives |θ₀ − μ| ≤ w at every cell, for the healthy discrete
   model at the current operating point. Only w restricted to S is needed. Use the pointwise variant
   where it is tight, or else κ̂‖r‖∞.
2. **Certified residual.** ρ_j = max(0, |y_j − μ_j| − w_j) for each sensor. This removes surrogate error
   **deterministically**: whatever ρ still contains is sensor noise, manufacturing variation or a real
   change. This is the direct analogue of S⁺ in Lemma 1′.
3. **Statistical layer, one-shot.** Score D = a scalar of ρ (for example a noise-whitened norm). A conformal
   p-value against D on healthy calibration boards gives P(false alarm) ≤ α under exchangeability (Bates
   et al.). Across a fleet, use BH for false discovery rate control.
4. **Statistical layer, online.** For gradual wear, feed the per-frame conformal p-values into a conformal
   test martingale or conformal CUSUM (Vovk). Report the detection delay against the false-alarm level.

Why this is more than "residual > threshold". Model-based fault detection with residuals is textbook
(**UNVERIFIED**; Isermann-style FDI, from memory, needs a source). What TwinHeat adds is that **no alarm
can be caused by the surrogate**. The certificate guarantees it, and the certificate is cheap (§8.6 of
CLAUDE.md). Novelty is to be checked (§8).

Assumptions to state honestly:
- Exchangeability holds only between healthy calibration boards and the board under test, which means the
  same sampler, the same sensor model and the same operating-condition distribution. Retraining the model
  breaks old calibration scores (same caveat as G2, CLAUDE.md §18.2).
- Operating inputs (chip powers, ambient, airflow) must be known or measured. If power is unknown, F5
  cannot be told apart from "the user ran it harder". **DECIDE (M):** treat powers as telemetry (assumed
  known, with noise) or as nuisance parameters.

### 3.3 H2 and H3: isolation and estimation (N on GPU, M on the DL side)

- **Batched hypothesis solves (PAGP).** For K candidate faults, for example (fault type × location ×
  severity grid), solve the K faulty systems in **one batched, warm-started PCG launch**: this is
  `certify/pcg_batched.py` as it is. Faults are local, so the healthy field θ₀ is an excellent warm start
  (expected; to be measured). Each hypothesis stops as soon as its certificate decides "consistent with y"
  or "inconsistent with y". This is the same decision-sufficient stopping as §8.4, with a new decision.
- **Low-rank shortcut.** A local fault changes A on a few rows: A′ = A + UVᵀ. The Woodbury identity gives
  θ′ from θ₀ plus a small number of solves with A. The A⁻¹U columns are sensor-to-cell sensitivities and
  can be cached per board. An exact-arithmetic identity, plus a certificate on the result. Worth
  benchmarking against the batched PCG (an E3-style comparison).
- **Neural isolation (DL).** A classifier takes (ρ at sensors, sensor mask, record channels) and returns
  the fault class and location. Its softmax goes through **conformal classification sets**, so the output
  is "F1 at via array 2 or F2 in that region, with coverage 1 − α" instead of a single guess.
- **Estimation.** Find the severity s by gradient descent through the differentiable FNO (P3 already does
  this for design). Then **verify with one exact solve**: Lemma 2 certifies that the estimated faulty
  board reproduces y within the band. This is the "flag" path of the gate, reused.
- **Field reconstruction (DL).** An FNO variant whose inputs are the existing 13 channels plus two more
  (sensor values on a Voronoi tessellation, and a sensor mask; Fukami et al. style). It reconstructs the
  as-is field of a possibly faulty board from sparse sensors. This is "the twin that tracks the real
  board".

### 3.4 H4: prognostics with certified damage intervals (M, with N for transient solves)

- **Mission profile.** A power-cycling profile P_i(t). If power changes slowly compared with the board's
  thermal time constant, model it as a sequence of steady states. Then each state is one surrogate call,
  and linearity (B4) makes each state a weighted sum of per-chip fields. If not, add an implicit-Euler
  transient: (C/Δt + A) is also an M-matrix, so Lemma 2 holds **at each step**. How errors accumulate
  across steps is **UNSURE** and needs N's sign-off.
- **Damage maps.** For each component: rainflow on T_j(t) → Coffin–Manson/Engelmaier N_f per cycle →
  Miner sum. Arrhenius acceleration for capacitors. Black's equation for via current (needs §4). A CAF
  index per via pair. **All constants come from sources in `docs/refs/`, not from this page** (§9).
- **Certified damage interval (the clean integration).** Every one of these models is monotone in its
  temperature input over its validity range: Arrhenius increases with T, and Coffin–Manson damage
  increases with ΔT (to be checked model by model). The Lemma 2 interval [T⁻, T⁺] therefore maps to a
  rigorous interval [D⁻, D⁺] on damage, **given the model constants**. Surrogate error is then fully
  accounted for, and what remains is model-form and constant uncertainty, which the report must state.
  Mean-T and ΔT need care: ΔT⁺ = T_max⁺ − T_min⁻, which is valid but conservative.
- **RUL claims.** Without real failure data the absolute RUL is not validated. Report a **relative risk
  ranking** of components and designs, plus a sensitivity analysis over the constants' published ranges.
  One real-data check is possible: the NASA electrolytic-capacitor aging data (§1.2) for a DL RUL baseline.
  **DECIDE (M):** licence and scope (the data.gov record says "No license information").
- **Reliability-aware design.** The proposers (P1 to P3) can minimise damage or risk instead of peak T.
  Lemma 1 holds for **any** score, so the gate covers S = |D̂ − D|/s unchanged (CLAUDE.md §8.2 A1–A3 still
  apply). This ties the new component back into the main contribution instead of bolting it on.

---

## 4 · Second physics: DC current in the copper (N)

The layered operator of §7.2 with electrical instead of thermal coefficients:

- in-plane conductance G_l^el = t_Cu,l · φ_l / ρ_Cu; FR-4 contributes **nothing**;
- through-plane conductance = via barrels only (ν · A_v / (ρ_Cu · d));
- voltage-regulator pins as Dirichlet nodes, loads as current sinks.

**It is an M-matrix only on the copper-connected cells.** Cells with φ = 0 have zero rows. Islands not
connected to a source make A singular. The assembly must therefore extract connected components and
**raise** on any loaded island with no source (§0 rule 5: no "small leakage" fudge). After that,
B1-style checks and Lemma 2 apply to V, giving certified IR drop.

Outputs: certified IR drop per load, a current-density map J = −σ∇V, and the Joule source q_J = |J|²ρ fed
into the thermal right-hand side.
- One-way coupling (fixed ρ) stays **linear**, so it is still inside the certified scope.
- Two-way coupling (ρ(T)) is nonlinear, so it is **outside** the certified scope (CLAUDE.md §7.2). Report
  it as a fixed-point iteration whose every linear solve is certified, with no claim about the outer loop.

Honest expectation: on TwinHeat's boards (≤ 6 W of chips), Joule heating in the planes may be negligible.
Measure it before building on it. The DC solve is still worth having for F6 (a crack shows up much more
strongly in V than in θ) and for electromigration risk.

Prerequisite: records have **no netlist** (`docs/pcb_realism.md` §1). A minimal power net is needed: the
regulator location, a rail voltage, and which chips draw from L3. **DECIDE (M, sampler owner):** this is
a sampler change, an additive contract field, and a new dataset version (released splits are never
edited, CLAUDE.md §5).

Moisture diffusion (Fickian, through the resin) is a third M-matrix diffusion problem on the same grid
(transient). It mainly feeds the CAF index. **Tier 3**; build it only if time remains.

---

## 5 · Repository integration (proposed; the CLAUDE.md §3 layout changes by PR)

| New or changed | Owner | Purpose |
|---|---|---|
| `config/health.yaml` | M + N | fault types and severity priors, sensor layout and noise, α for alarms, mission profiles (all **DECIDE**) |
| `health/faults.py` | N | inject F1 to F7 into a record (additive `faults` field) |
| `health/sensors.py` | M | sensor model: location, layer, noise, quantisation, F7 drift |
| `health/detect.py` | M | certified residual, conformal p-value, BH, conformal CUSUM / test martingale |
| `health/isolate.py` | N + M | hypothesis grid → `pcg_batched` with a consistency stop; Woodbury path |
| `health/estimate.py` | M | severity inversion through the FNO + verification solve |
| `health/damage.py` | M | rainflow, Miner, Arrhenius, Black, CAF index, interval propagation |
| `solvers/dc_ir.py` | N | electrical assembly on copper components, M-matrix check, IR drop, J, q_J |
| `models/` sensor-FNO + fault classifier | M | sparse reconstruction, isolation (with conformal sets) |
| `contracts/` v1.1 | all three sign | `faults` field in records; new messages `sensor_frame`, `health` (alarm, p-value, fault set, damage summary) |
| `viewer/src/health/` | G | health mode (§6, CGVR) |
| `experiments/h*_*.py` | M | §7 experiments; a separate frozen block, not touching `frozen.yaml` for E7 to E16 |
| tests | owner of each file | B1 on the DC operator; certificate ≥ true error at sensors (a B7 analogue); false-alarm-rate test; interval-monotonicity test |

**Proposed new invariants** (they become barriers only by CLAUDE.md PR):
- **B9** no healthy board is ever alarmed *because of* surrogate error (certified residual = 0 when y is
  noise-free and healthy);
- **B10** certified damage interval ⊇ damage computed from the 1e-8 oracle field;
- **B11** the DC operator passes the B1 checks on its copper components, and raises on unsourced loaded
  islands.

---

## 6 · What each subject gets (40 marks each, CLAUDE.md §1)

| Subject | New depth | Builds on |
|---|---|---|
| **PAGP** (N) | Batched hypothesis PCG with a consistency stop. Woodbury low-rank fault updates vs batched PCG (a roofline and crossover analysis). Electrical M-matrix assembly with GPU connected components (union-find or label propagation). Mission-profile batching: thousands of steady states via linearity, as a single GEMM over per-chip fields. Parallel rainflow (scan-based, reusing `scan.cu` ideas). | `pcg_batched`, `scan.cu`, the B4 linearity |
| **Deep Learning** (M) | Sparse-sensor field reconstruction (Voronoi-input FNO vs plain FNO vs U-Net). Fault classifier with conformal prediction sets. Severity inversion through the ensemble. Conformal anomaly detection vs an autoencoder baseline. RUL baseline on real NASA capacitor data. | FNO ensemble, P3 gradient machinery, conformal layer |
| **CGVR** (G) | Health mode: sensor glyphs with live readings. Alarm state on the existing trust badge. **Fault-posterior heatmap** (VSUP-style uncertainty over location). Per-component damage shown as instanced bars, or as a "wear" material blend (PBR roughness and discolouration). A time scrubber for damage accumulation over the mission profile. In VR, *grab a via array and crack it*: interactive fault injection that sends a `query`, then shows detection and isolation live. Current-density flow particles (reuse T1.2 with F = J). | T1.1 layer peel, T1.2 particles, T1.6 trust, T1.7 anytime band |

---

## 7 · Experiments and hypotheses (labels HM1 to HM6, to avoid clashing with the dropped H10)

| ID | Hypothesis | Metric | Success (thresholds are **DECIDE**, set before running) |
|---|---|---|---|
| HM1 | The certified-residual detector keeps the false-alarm rate ≤ α on healthy boards, ID and under operating-point variation | empirical false-alarm rate over seeds | ≤ α + binomial slack in ≥ 95 % of runs |
| HM2 | Certification removes surrogate-induced false alarms that an uncertified residual detector raises | alarms on healthy boards, certified vs raw | fewer at equal α; zero attributable to the surrogate (B9) |
| HM3 | Detection power per fault class grows with severity and sensor count; F1/F2 need L4 sensors | ROC/AUC, detection delay (online) | reported as curves; no pass/fail |
| HM4 | Batched certified hypothesis testing isolates faults with fewer PCG iterations than solving each hypothesis to 1e-8 | iterations, wall-clock, top-1 and set accuracy | iteration saving, with the bar set in advance |
| HM5 | Conformal fault sets reach their nominal coverage | coverage, mean set size | coverage ≥ 1 − α |
| HM6 | Certified damage intervals contain the oracle damage, and design rankings by risk are stable across constant ranges | B10 violations (must be 0), rank correlation | zero violations |

Data: healthy and faulty trajectories generated by the existing `data/generate.py` path plus
`health/faults.py`, solved to 1e-8, with hashes in the manifest. Same hygiene as CLAUDE.md §5: the
calibration split is used only for conformal initialisation.

---

## 8 · Schedule (weeks 8 to 12; v3-freeze is week 10)

The main results (E7 to E16) **must not move**. The health component gets its own tag
(`v3.1-health`) and its own frozen config. A tiered plan, so that whatever is cut, something complete
remains:

| Week | N | M | G |
|---|---|---|---|
| 8 (now) | Check the M-matrix comparison claim (F3/F4); `faults.py` | Novelty search for the certified residual (§3.2); `config/health.yaml` decisions; sensor model | Health-mode mock-up on recorded data; contract 1.1 draft (all three sign) |
| 9 | Fault dataset (healthy + F1 to F7); batched hypothesis solve | `detect.py` (conformal + CUSUM); HM1 and HM2 | Sensor glyphs, alarm badge, fault-injection grab |
| 10 | Woodbury vs batched benchmark (HM4) | Fault classifier + conformal sets (HM5); sensor-FNO | Fault-posterior heatmap; live demo path |
| 11 | **Tier 2:** `dc_ir.py` + one-way Joule coupling | **Tier 2:** `damage.py` + certified intervals (HM6) | Damage overlay + time scrubber |
| 12 | Report sections | Report sections | Demo, deck |

- **Tier 1 (must):** §3.1 to §3.3 and HM1 to HM5, plus the viewer health mode.
- **Tier 2 (should):** DC physics (§4) and damage maps (§3.4, HM6).
- **Tier 3 (stretch):** moisture/CAF, transient mission profiles, the NASA-data RUL baseline, reliability-aware proposers.

**Cut order:** moisture → transient → NASA RUL → Woodbury → DC two-way.

---

## 9 · Missing information (must come from `docs/refs/` before the code uses it)

- Engelmaier / Coffin–Manson constants for the solder alloys assumed (and which alloy).
- Arrhenius activation energy and reference life for an electrolytic capacitor (a datasheet).
- A CAF model form and constants for FR-4 (the sources disagree; pick one paper and file it).
- Black's equation n and E_a for plated copper vias (no PCB source found).
- Copper resistivity and its temperature coefficient (a primary source).
- Sensor noise and accuracy (a thermistor or digital sensor datasheet), and a sensor count and placement rule.
- FR-4 moisture diffusivity, D₀ and activation energy (Tier 3 only).
- A citable source for the M-matrix comparison result (§3.1) and for classical residual-based fault detection (§3.2).

---

## 10 · Risks

| ID | Risk | Mitigation |
|---|---|---|
| R1 | "Health monitoring" without a physical board reads as a simulation exercise | State it plainly. Use the NASA dataset for one real-data element. Or reopen the hardware decision for a cheap sensor rig (**DECIDE, all three**; this would undo part of the 2026-11-13 decision). |
| R2 | Scope creep threatens the frozen main results | Separate tag and config; strict tiers; nothing in E7 to E16 changes |
| R3 | Thin-film faults (F1, F2) are thermally invisible from L1 sensors alone | HM3 measures it; a negative result is still a result (it tells designers where to put sensors) |
| R4 | Absolute lifetime numbers can't be validated | Claim certified intervals *given the constants* and relative rankings, never absolute RUL |
| R5 | The certified residual is already known (interval observers, set-membership FDI) | Novelty search in week 8 before any claim; fall back to "applied" framing |
| R6 | DC operator singular on islands | Assembly raises (§4); a test (B11) |

---

## 11 · Candidate claims (if the novelty search clears them) and non-claims

**Candidate claims.**
1. Certified-residual monitoring: alarms whose surrogate-induced false alarms are ruled out by the
   M-matrix certificate, and whose remaining false-alarm rate is conformally bounded.
2. Decision-sufficient batched hypothesis testing for fault isolation on GPU.
3. Certified damage intervals: Lemma 2 bounds propagated through monotone physics-of-failure models.

**Not ours.** Conformal p-values and BH (Bates et al.); conformal test martingales and CUSUM (Vovk);
physics-of-failure models (Engelmaier, Coffin–Manson, Black, CAF models); rainflow and Miner; Voronoi
sparse reconstruction (Fukami et al.); sensor-placement methods; thermal digital twins with Kalman
filtering (MIRELAI and others); residual-based fault detection in general.
