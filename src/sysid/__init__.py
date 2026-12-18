"""Robot-arm system identification in MuJoCo.

A small, dependency-light research pipeline that

1. drives a 7-DoF manipulator along scripted trajectories with a fixed PD law,
2. logs *commanded* versus *achieved* joint states,
3. estimates joint damping, Coulomb friction and inertia (armature / link mass)
   by minimising trajectory-tracking residuals with SciPy least-squares, and
4. quantifies per-joint position error before and after identification.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
