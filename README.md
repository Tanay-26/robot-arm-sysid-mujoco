# Robot Arm System Identification in MuJoCo

A system-identification pipeline for a 7-DoF manipulator. It drives the arm along
scripted excitation trajectories under a fixed PD controller, logs **commanded versus
achieved** joint states, estimates joint **damping, Coulomb friction and inertia** by
minimising trajectory-tracking residuals with SciPy least-squares, and quantifies how much
closer the simulator gets to the real plant — per joint, on held-out trajectories.

**Python · MuJoCo · NumPy · SciPy · matplotlib**

---

## Result on the default experiment

21 parameters (damping, frictionloss, armature × 7 joints), 16 training rollouts,
12 held-out rollouts, one command (`make run`, ~25 s on a laptop CPU):

| metric | nominal (CAD) model | identified model |
|---|---|---|
| held-out joint-position RMSE | 6.36e-3 rad | **2.0e-4 rad** (−96.9 %) |
| median absolute parameter error | 31.8 % | **0.06 %** |
| mean absolute parameter error | 38.1 % | 0.16 % |

Per joint, on trajectory seeds the optimiser never saw:

| joint | RMSE before [rad] | RMSE after [rad] | improvement |
|---|---|---|---|
| joint1 | 0.00208 | 0.00020 | 90.4 % |
| joint2 | 0.00312 | 0.00020 | 93.6 % |
| joint3 | 0.00477 | 0.00020 | 95.8 % |
| joint4 | 0.00396 | 0.00021 | 94.8 % |
| joint5 | 0.00575 | 0.00020 | 96.5 % |
| joint6 | 0.01236 | 0.00020 | 98.4 % |
| joint7 | 0.00667 | 0.00020 | 97.0 % |

The identified residual (2.0e-4 rad) equals the simulated encoder noise floor
(`noise.position_std = 2e-4`), i.e. the fit is as good as the measurements allow.
**The report says so explicitly** rather than presenting the leftover per-joint ranking as
a model-quality finding — when the residual is at the noise floor, that ranking is noise.
Set `noise.position_std: 0.0` to expose the structural error underneath.

A 28-parameter variant that also identifies link masses and inertias
(`make mass`) reaches 99.1 % error reduction and 0.1 % median parameter error.

---

## Problem statement

A simulator is only useful if it behaves like the robot. The CAD/datasheet values for
joint friction and rotor inertia are routinely wrong by tens of percent, and that error
shows up as sim-to-real gap: a controller tuned in simulation overshoots on hardware.

System identification closes the gap by **fitting the simulator's physical parameters to
measured data**. This project implements the full loop:

1. **Excite** — drive the arm along trajectories designed to make each parameter
   observable (broadband motion for damping, reversals for Coulomb friction, high
   acceleration for inertia).
2. **Log** — record commanded and achieved joint positions, velocities and torques.
3. **Fit** — minimise the difference between simulated and measured joint positions.
4. **Score** — report per-joint position error before and after, on held-out trajectories.

Because the "real robot" here is itself a MuJoCo model with a hidden, perturbed parameter
vector, the fit can be scored two ways: by *prediction error* (which you can also do on
hardware) and by *parameter recovery* (which you cannot, because nobody knows the true
link inertias of a real arm).

---

## Features

- **7-DoF MJCF arm** with Panda-like alternating joint axes, explicit damping, friction,
  armature and mass per link (`models/arm7dof.xml`).
- **Four scripted excitation families** — multisine, chirp, smoothed step battery, slow
  sinusoid — each reproducible from `(kind, seed)` via a process-stable hash.
- **Fixed PD controller with gravity feed-forward** computed from the *nominal* model, so
  the control law is identical on every candidate plant.
- **Commanded-vs-achieved logging** at a configurable rate, with simulated encoder noise,
  written as `.npz` plus a human-readable CSV sample.
- **Multiple-shooting output-error identification** with `scipy.optimize.least_squares`
  (TRF, bounded, normalised parameters, optional robust loss).
- **Train/test split by trajectory seed** — every headline number is on unseen seeds.
- **Per-joint metrics** (RMSE / MAE / max), per-trajectory breakdown, parameter-recovery
  table and an approximate 1σ from the Gauss-Newton covariance.
- **Self-contained HTML report** with embedded figures, plus `metrics.json` and
  `summary.md`.
- **58 tests**, ruff-clean, CI workflow, Dockerfile.

---

## Technology stack

| area | choice | why |
|---|---|---|
| physics | MuJoCo 3/4 (`mujoco` Python bindings) | fast, differentiable-friendly, parameters exposed directly on `mjModel` |
| optimisation | `scipy.optimize.least_squares` (TRF) | bounded non-linear least squares; Coulomb friction makes the problem non-linear in the parameters, so a linear regressor is not an option |
| arrays | NumPy | — |
| figures | matplotlib (Agg) | head-less rendering into the report |
| config | PyYAML + dataclasses | typed config, dumped next to every result for reproducibility |
| tests | pytest | 58 tests including an end-to-end CLI run |
| lint | ruff | |

---

## Architecture

```
scripted trajectory  ──►  PD controller  ──►  "real" plant (hidden θ*)  ──►  measured log
   (kind, seed)              (fixed)                 MuJoCo                 q_cmd, q_act, τ
                                │                                                │
                                │                                                ▼
                                └──────────►  candidate plant (θ)  ──►  predicted q  ──► residual
                                                   MuJoCo                               │
                                                      ▲                                 │
                                                      └──── scipy.least_squares ◄────────┘
                                                               updates θ
```

Three design decisions carry most of the weight:

**1. Output error, not inverse dynamics.** The residual is the difference between a full
closed-loop MuJoCo rollout and the measurement. The common alternative — regressing
measured torques on an inverse-dynamics regressor — needs joint accelerations, which means
double-differentiating noisy encoder data, and it cannot represent Coulomb friction
linearly. Output error avoids both problems at the cost of needing a simulator in the loop.

**2. Multiple shooting.** Over a full 3 s closed-loop horizon the arm is sensitive enough
to its own parameters that the residual surface becomes badly non-convex; least-squares
stalls on the first iteration (measured: `xtol` termination after ~20 evaluations with the
parameters essentially unmoved). Re-initialising the simulation from the measured state
every 0.5 s keeps the residual locally smooth and nearly linear in θ, which is what
Gauss-Newton needs. With shooting the same problem converges in 8 residual evaluations.
*Evaluation deliberately does not use shooting* — it measures free-running accuracy over
the whole trajectory, which is the number a user actually cares about.

**3. Normalised parameters.** Damping (~1), friction (~0.2), armature (~0.05) and mass
(~3) differ by two orders of magnitude. The optimiser works in θ/θ_nominal units, so every
entry starts at 1.0 and one finite-difference step means the same thing everywhere.

### Identifiability, honestly

The gravity feed-forward uses the controller's *nominal* model, never the plant being
simulated. That is both physically right (a real controller only knows its CAD model) and
necessary: if the feed-forward used the true plant, the gravity/Coriolis mismatch — a
large part of what makes link masses identifiable — would cancel out of the residual.

The pipeline also reports an approximate 1σ per parameter from the Gauss-Newton
covariance. A large σ means the data never excited that parameter; that is a result worth
reading, not a failure.

---

## Folder structure

```
robot-arm-sysid-mujoco/
├── models/arm7dof.xml          # 7-DoF MJCF; all identified parameters declared explicitly
├── configs/
│   ├── default.yaml            # 21 parameters, 4 trajectory families   (make run)
│   ├── with_mass.yaml          # 28 parameters, adds link mass/inertia  (make mass)
│   └── fast.yaml               # smoke test used by CI                  (make fast)
├── src/sysid/
│   ├── config.py               # typed config dataclasses + YAML loading
│   ├── model.py                # load MJCF; read/write θ (damping, friction, armature, mass)
│   ├── trajectories.py         # multisine / chirp / step / sinusoid generators
│   ├── controller.py           # fixed PD + nominal-model gravity feed-forward
│   ├── rollout.py              # simulate & log commanded vs achieved (+ multiple shooting)
│   ├── identify.py             # residual function and scipy least-squares driver
│   ├── metrics.py              # per-joint error, before/after comparison, recovery table
│   ├── plots.py                # figure set
│   ├── report.py               # metrics.json, summary.md, self-contained report.html
│   ├── pipeline.py             # collect → identify → evaluate stages
│   └── cli.py                  # `sysid` entry point
├── tests/                      # 58 pytest tests (unit + end-to-end CLI)
├── scripts/clean.py            # `make clean`
├── docs/screenshots/           # where to put README screenshots
├── Dockerfile, Makefile, pyproject.toml, requirements.txt
└── .github/workflows/ci.yml
```

---

## Installation

Requires Python 3.10+. No GPU, no credentials, no network access at run time.

```bash
git clone <your-repo-url>
cd robot-arm-sysid-mujoco

make dev            # creates .venv and installs the package with test extras
# or, by hand:
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Environment variables

The project needs **no secrets**. `.env.example` documents the few optional variables
(`MUJOCO_GL`, `MPLBACKEND`, thread caps) and when you would set them. Copy it with
`cp .env.example .env` if you want them; nothing breaks if you do not.

### Database

None. The pipeline's persistent state is the dataset on disk
(`data/*.npz`, `data/ground_truth.json`, `data/manifest.json`) and the results directory.
A relational database would add nothing: every artefact is a self-describing file keyed by
`(trajectory kind, seed)`, and `sysid collect` regenerates all of it in under a second.

---

## Running it

```bash
make run                     # collect → identify → evaluate → report  (~25 s)
make fast                    # reduced smoke run                        (~20 s)
make mass                    # 28-parameter variant with link masses    (~2 min)
open results/report.html     # the report
```

The stages are also separately addressable:

```bash
sysid info     -c configs/default.yaml   # model summary and nominal parameters
sysid collect  -c configs/default.yaml   # log commanded vs achieved joint states
sysid identify -c configs/default.yaml   # fit on the training split
sysid report   -c configs/default.yaml   # figures + report.html
sysid run      -c configs/default.yaml   # all of the above
```

Useful flags: `--data-dir`, `--results-dir`, `-q/--quiet`.

### Output

```
results/
├── report.html          # self-contained: every figure embedded as base64
├── metrics.json         # every number in the report, machine-readable
├── summary.md           # markdown summary
├── config_used.yaml     # exact config that produced this run
└── figures/
    ├── per_joint_error.png        trajectory_overlay.png
    ├── error_by_trajectory.png    commanded_vs_achieved.png
    ├── parameter_recovery.png     recovery_by_parameter.png
    └── convergence.png
```

---

## Configuration

Every knob lives in a YAML file that maps one-to-one onto the dataclasses in
`src/sysid/config.py` (unknown keys are rejected rather than ignored):

```yaml
model:
  parameters: [damping, frictionloss, armature]  # add `mass` for 28 parameters
  perturbation: 0.6        # log-uniform half-width of the hidden plant's drift
  bound_lo: 0.15           # search box as a multiple of the nominal value
  bound_hi: 6.0
trajectory:
  kinds: [multisine, chirp, step, sinusoid]
  duration: 3.0
  control_hz: 100.0
  log_hz: 50.0
  n_train_seeds: 4         # 4 kinds × 4 seeds = 16 training rollouts
  n_test_seeds: 3          # 4 kinds × 3 unseen seeds = 12 held-out rollouts
optim:
  shooting_window: 25      # logged samples per shooting arc (0.5 s)
  loss: linear             # soft_l1 / huber / cauchy also supported
```

---

## Testing

```bash
make test        # 58 tests, ~2 min (the identification tests actually optimise)
make lint        # ruff
```

What the suite covers:

- **`test_model.py`** — parameter round-trip, mass changes rescaling inertia, group
  validation, perturbation bounds.
- **`test_trajectories.py`** — shapes, joint-limit compliance, commanded velocity really
  being the derivative of commanded position, and **process-stable seeding** (a regression
  test: an earlier version used Python's `hash()`, which is salted per process, so
  reloading a dataset silently regenerated *different* commands).
- **`test_controller.py`** — gain validation, torque clamping, and that gravity
  compensation holds the arm static while removing it makes the arm sag.
- **`test_rollout.py`** — log shapes/decimation, determinism, npz/CSV round-trip, and that
  shooting tracks a mismatched plant better than free running.
- **`test_identify.py`** — **recovers known parameters to <5 % median error**, and that
  the reported "cost before" is computed under the same robust loss SciPy uses (verified
  against `least_squares` for all five losses — otherwise the improvement number is
  fiction).
- **`test_metrics.py`** — error maths against hand-computed values.
- **`test_pipeline.py`** — end-to-end CLI run producing every artefact, plus the guard
  that refuses to load a dataset whose config has changed since collection.

---

## Docker

```bash
make docker-build
make docker-run      # writes ./results and ./data from inside the container
```

---

## Known limitations

- **The plant is simulated.** The "real robot" is MuJoCo with a hidden parameter vector,
  so the model structure is exactly right and only the values are wrong. On hardware there
  is also *structural* mismatch (gear backlash, cable friction, flexible links, position-
  dependent friction), which no amount of fitting these 21 parameters can absorb. The
  per-joint error table is the metric that still works there; parameter recovery is not.
- **The residual bottoms out at the encoder noise floor** on the default config, so the
  per-joint ranking after identification is not significant. The report states this.
- **Friction is viscous + Coulomb only.** No Stribeck effect, no asymmetry between
  directions, no temperature dependence.
- **Finite-difference Jacobians.** 21 parameters → 22 rollouts per Jacobian. MuJoCo is
  fast enough that this is ~20 s, but it is the obvious scaling bottleneck.
- **Single start point.** The optimiser starts from the nominal values, as it would in
  practice. A multi-start or global phase would be needed if the CAD values were wildly
  wrong (the bounds allow a factor of 0.15–6).

## Future improvements

- Analytical/adjoint gradients (MuJoCo `mjd_transitionFD` or MJX) instead of finite
  differences, which would make a 100+ parameter fit practical.
- Optimal excitation design: choose trajectory parameters to maximise the smallest
  singular value of the Fisher information rather than using fixed families.
- A hardware adapter: `collect()` is the only stage that touches the plant, so replaying
  the same commands on a real arm and writing the same `.npz` files is all it takes.
- Parameter confidence intervals by bootstrap over trajectories, to complement the
  Gauss-Newton σ.
- Identify the controller's own gains and actuator delay jointly with the plant.

---

## Screenshots

Generate them with `make run`, then copy from `results/figures/` — see
[docs/screenshots/README.md](docs/screenshots/README.md).

```markdown
![Per-joint error](docs/screenshots/per-joint-error.png)
![Trajectory overlay](docs/screenshots/trajectory-overlay.png)
![Report](docs/screenshots/report-overview.png)
```

## License

MIT — see [LICENSE](LICENSE).
