"""Parameter identification by non-linear least squares.

Problem statement
-----------------
Given measured rollouts from the real plant,

    find  theta  minimising  sum_k || q_sim(theta; u_k) - q_meas_k ||^2

where ``u_k`` is the k-th scripted trajectory and ``q_sim`` is a full MuJoCo
rollout under the *same* PD controller.  The residual is therefore the output
error of a closed-loop simulation - no numerical differentiation of noisy
measurements, no inverse-dynamics regressor, and no assumption that the model
is linear in the parameters (Coulomb friction is not).

Implementation notes
--------------------
* **Scaling.**  Damping (~1), friction (~0.2), armature (~0.05) and mass (~3)
  live on wildly different scales, so the optimiser works in *normalised* units
  ``x = theta / theta_nominal``.  Every entry then starts at 1.0 and the finite
  difference step means the same thing for all of them.
* **Robust loss.**  ``soft_l1`` keeps encoder-noise spikes and the occasional
  torque-saturated sample from dominating the fit.
* **Bounds.**  A multiplicative box around nominal keeps MuJoCo stable and
  encodes the honest prior that CAD values are wrong by a factor, not by orders
  of magnitude.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.optimize import least_squares

from .controller import PDController
from .model import get_parameters, parameter_bounds, set_parameters, validate_groups
from .rollout import RolloutLog, simulate
from .trajectories import Trajectory


@dataclass
class IdentificationResult:
    """Everything needed to reproduce and report an identification run."""

    groups: tuple[str, ...]
    theta_nominal: np.ndarray
    theta_hat: np.ndarray
    theta_true: np.ndarray | None
    cost: float
    cost_initial: float
    n_fev: int
    n_jev: int
    status: int
    message: str
    success: bool
    elapsed_s: float
    cost_history: list[float] = field(default_factory=list)
    parameter_std: np.ndarray | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "groups": list(self.groups),
            "theta_nominal": self.theta_nominal.tolist(),
            "theta_hat": self.theta_hat.tolist(),
            "cost": float(self.cost),
            "cost_initial": float(self.cost_initial),
            "cost_reduction_pct": float(
                100.0 * (1.0 - self.cost / self.cost_initial)
                if self.cost_initial > 0
                else 0.0
            ),
            "n_fev": int(self.n_fev),
            "n_jev": int(self.n_jev),
            "status": int(self.status),
            "message": self.message,
            "success": bool(self.success),
            "elapsed_s": float(self.elapsed_s),
            "cost_history": [float(c) for c in self.cost_history],
        }
        if self.theta_true is not None:
            out["theta_true"] = self.theta_true.tolist()
        if self.parameter_std is not None:
            out["parameter_std"] = self.parameter_std.tolist()
        return out


class ResidualFunction:
    """Closed-loop output-error residual, cached MjModel/MjData for speed."""

    def __init__(
        self,
        model: mujoco.MjModel,
        groups: Sequence[str],
        trajectories: Sequence[Trajectory],
        measurements: Sequence[RolloutLog],
        controller: PDController,
        log_hz: float,
        scale: np.ndarray,
        shooting_window: int = 25,
        weights: np.ndarray | None = None,
    ) -> None:
        if len(trajectories) != len(measurements):
            raise ValueError("one measurement log per trajectory is required")
        self.model = model
        self.data = mujoco.MjData(model)
        self.groups = validate_groups(groups)
        self.trajectories = list(trajectories)
        self.measurements = list(measurements)
        self.controller = controller
        self.log_hz = log_hz
        #: optimiser works in theta/theta_nominal units; this converts back
        self.scale = np.asarray(scale, dtype=float)
        #: length (in logged samples) of one multiple-shooting arc
        self.shooting_window = int(shooting_window)
        n = model.nv
        self.weights = (
            np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        )
        if self.weights.size != n:
            raise ValueError(f"weights must have {n} entries")
        self.n_calls = 0
        self.cost_history: list[float] = []

    def simulate_all(self, theta: np.ndarray) -> list[RolloutLog]:
        set_parameters(self.model, theta, self.groups)
        return [
            simulate(
                self.model,
                tr,
                self.controller,
                log_hz=self.log_hz,
                data=self.data,
                reference=meas,
                restart_every=self.shooting_window,
            )
            for tr, meas in zip(self.trajectories, self.measurements, strict=True)
        ]

    def __call__(self, x_norm: np.ndarray) -> np.ndarray:
        theta = x_norm * self.scale
        sims = self.simulate_all(theta)
        residuals = [
            ((sim.q_act - meas.q_act) * self.weights).ravel()
            for sim, meas in zip(sims, self.measurements, strict=True)
        ]
        r = np.concatenate(residuals)
        if not np.all(np.isfinite(r)):
            # a diverged candidate must not kill the optimiser - penalise it
            r = np.nan_to_num(r, nan=1e3, posinf=1e3, neginf=-1e3)
        self.n_calls += 1
        self.cost_history.append(float(0.5 * np.dot(r, r)))
        return r


def identify(
    model: mujoco.MjModel,
    groups: Sequence[str],
    trajectories: Sequence[Trajectory],
    measurements: Sequence[RolloutLog],
    controller: PDController,
    log_hz: float,
    optim_cfg,
    theta_true: np.ndarray | None = None,
    bound_lo: float = 0.15,
    bound_hi: float = 6.0,
    theta_init: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[IdentificationResult, ResidualFunction]:
    """Run SciPy least-squares over the seeded training rollouts."""
    groups = validate_groups(groups)
    theta_nominal = get_parameters(model, groups)
    scale = np.where(np.abs(theta_nominal) > 1e-9, theta_nominal, 1.0)

    residual = ResidualFunction(
        model=model,
        groups=groups,
        trajectories=trajectories,
        measurements=measurements,
        controller=controller,
        log_hz=log_hz,
        scale=scale,
        shooting_window=optim_cfg.shooting_window,
    )

    start = theta_nominal if theta_init is None else np.asarray(theta_init, float)
    if optim_cfg.init_jitter and rng is not None:
        start = start * np.exp(
            rng.uniform(-optim_cfg.init_jitter, optim_cfg.init_jitter, start.shape)
        )
    x0 = start / scale

    lo, hi = parameter_bounds(theta_nominal, bound_lo, bound_hi)
    bounds = (lo / scale, hi / scale)
    x0 = np.clip(x0, bounds[0] + 1e-9, bounds[1] - 1e-9)

    r0 = residual(x0)
    cost_initial = _robust_cost(r0, optim_cfg.loss, optim_cfg.f_scale)

    t0 = time.time()
    sol = least_squares(
        residual,
        x0,
        bounds=bounds,
        method=optim_cfg.method,
        loss=optim_cfg.loss,
        f_scale=optim_cfg.f_scale,
        x_scale=optim_cfg.x_scale,
        max_nfev=optim_cfg.max_nfev,
        ftol=optim_cfg.ftol,
        xtol=optim_cfg.xtol,
        gtol=optim_cfg.gtol,
        diff_step=optim_cfg.diff_step,
        verbose=optim_cfg.verbose,
    )
    elapsed = time.time() - t0

    theta_hat = sol.x * scale
    std = _parameter_std(sol, scale)

    result = IdentificationResult(
        groups=groups,
        theta_nominal=theta_nominal,
        theta_hat=theta_hat,
        theta_true=None if theta_true is None else np.asarray(theta_true, float),
        cost=float(sol.cost),
        cost_initial=cost_initial,
        n_fev=int(sol.nfev),
        n_jev=int(getattr(sol, "njev", 0) or 0),
        status=int(sol.status),
        message=str(sol.message),
        success=bool(sol.success),
        elapsed_s=elapsed,
        cost_history=residual.cost_history,
        parameter_std=std,
    )
    # leave the model holding the identified parameters
    set_parameters(model, theta_hat, groups)
    return result, residual


def _robust_cost(r: np.ndarray, loss: str, f_scale: float) -> float:
    """Cost of a residual vector under SciPy's robust losses.

    ``least_squares`` reports ``sol.cost`` *after* applying ``loss``, so the
    "before" number has to be computed the same way or the two are not
    comparable (an easy way to report a fake improvement).
    """
    z = (np.asarray(r, dtype=float) / f_scale) ** 2
    if loss == "linear":
        rho = z
    elif loss == "soft_l1":
        rho = 2.0 * (np.sqrt(1.0 + z) - 1.0)
    elif loss == "huber":
        rho = np.where(z <= 1.0, z, 2.0 * np.sqrt(z) - 1.0)
    elif loss == "cauchy":
        rho = np.log1p(z)
    elif loss == "arctan":
        rho = np.arctan(z)
    else:
        raise ValueError(f"unsupported loss '{loss}'")
    return float(0.5 * f_scale**2 * np.sum(rho))


def _parameter_std(sol, scale: np.ndarray) -> np.ndarray | None:
    """Approximate 1-sigma from the Gauss-Newton covariance J^T J ~ H.

    Large values flag parameters the data did not actually excite - that is a
    result worth reporting, not a failure.
    """
    try:
        J = np.asarray(sol.jac, dtype=float)
        dof = max(J.shape[0] - J.shape[1], 1)
        s2 = 2.0 * float(sol.cost) / dof
        JTJ = J.T @ J
        cov = np.linalg.pinv(JTJ) * s2
        var = np.clip(np.diag(cov), 0.0, None)
        return np.sqrt(var) * scale
    except Exception:  # pragma: no cover - diagnostics only
        return None
