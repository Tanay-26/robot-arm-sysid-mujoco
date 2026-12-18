# Screenshots

`make run` writes everything this folder is meant to show:

| source file | suggested name here |
|---|---|
| `results/report.html` (open in a browser, capture the summary tiles) | `report-overview.png` |
| `results/figures/per_joint_error.png` | `per-joint-error.png` |
| `results/figures/trajectory_overlay.png` | `trajectory-overlay.png` |
| `results/figures/parameter_recovery.png` | `parameter-recovery.png` |

Reference them from the top-level README:

```markdown
![Per-joint error](docs/screenshots/per-joint-error.png)
```

Figures are regenerated on every run, so they are deliberately not committed
from `results/` (that directory is git-ignored); copy the ones you want to keep
into this folder.
