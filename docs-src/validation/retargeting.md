# CPU and GPU retargeting checks

## Joint limits

MuJoCo applies the [ball joint limit](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint) to the rotation angle. For example, two rotation vector components of 0.8 times the limit give a total angle of 1.131 times that limit. The CPU and GPU solvers use the model reference in `qpos0` even when a neutral keyframe rotates the joint. Both solvers first clip each component to its allowed interval for the frame. If the vector exceeds the angle limit, they move it toward the point in these intervals nearest zero until it reaches the limit. This preserves the component bounds when the preceding pose was feasible.

With contact tracking, both solvers also check the relative rotation between consecutive solved poses. If its angle exceeds the speed limit times the elapsed time, the solver shortens the rotation vector step toward the previous pose. The resulting vector distance bounds the relative angle from above. This correction can be conservative for a change of rotation axis. The [quality checks](../pipeline/qa.md) measure the angle between consecutive quaternions. At 15 rad/s the speed check allows one floating point spacing at π in the stored pose precision multiplied by the sample rate. This accounts for rounding when consecutive poses are stored as float32.

Run from the repository root in a clean environment. The GPU checks require PyTorch with CUDA support. With PyTorch and Warp installed, the kinematics test always exercises Warp on the CPU. It also runs on CUDA when available.

```bash
python -m pip install -e ".[c3d,dev,gpu]"
python -m pytest -q -rs tests/test_gpu_kinematics_ball.py tests/test_import.py tests/test_config.py
```

The synthetic model replaces three shoulder hinges per side with a ball joint on the bundled MyoFullBody model. The tests exercise a rotated initial pose, an oblique limit violation and a speed bound that would prevent simple radial rescaling. They compare marker and sole positions against MuJoCo and Jacobians against central differences. The maximum absolute differences must stay below 1e-10 m and 1e-6, respectively.

## Paired walking trial

Both solvers passed the [public walking demo](../getting-started/demo.md) with the bundled MyoFullBody profile. The [Schreiber and Moissenet dataset](https://doi.org/10.1038/s41597-019-0124-4) provides 52 markers for 183 frames at 100 Hz in trial `2014001_C3_03`. Calibration used the static trial and 40 frames from the walking trial. This comparison measures solver agreement on shared calibration data. The synthetic test above exercises the ball joints.

Both solvers excluded the same 43 marker observations and solved every frame. Each report gave a median body marker residual of 6.2 mm and a 95th percentile of 21.0 mm. The largest absolute difference between paired residuals was 0.04213 mm. This run used MuJoCo 4.1.0, Warp 1.20.1, PyTorch 2.15.0 and an RTX 5080. The package pins MuJoCo 3.11.0. Numerical results can vary with solver versions and hardware.

Use fresh output folders. Copy the prepared markers, input cache and fitted offsets so the second run uses identical inputs. Existing trial solutions are cached.

```bash
mocap2myo demo data/gait_cpu
python -c "from shutil import copytree; copytree('data/gait_cpu/markers', 'data/gait_gpu/markers'); copytree('data/gait_cpu/raw_cache', 'data/gait_gpu/raw_cache')"
python -c "from pathlib import Path; from shutil import copy2; p = Path('data/gait_gpu/ik'); p.mkdir(); copy2('data/gait_cpu/ik/2014001_offsets.npz', p)"
mocap2myo run --dataset datasets/moissenet2019.toml --root data/gait_gpu --gpu --from ik --to report
```

Compare `ik/report.json` in the two folders. Check the rejected observations before comparing the residuals in Python.

```python
import numpy as np

trial = "ik/2014001_C3_03.npz"
with np.load(f"data/gait_cpu/{trial}") as cpu, np.load(f"data/gait_gpu/{trial}") as gpu:
    np.testing.assert_array_equal(cpu["labels"], gpu["labels"])
    np.testing.assert_array_equal(cpu["rejected"], gpu["rejected"])
    a, b = cpu["marker_err"], gpu["marker_err"]
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
    print("Excluded observations", cpu["rejected"].sum())
    print("Maximum absolute difference (mm)", 1000 * np.nanmax(np.abs(a - b)))
```

## BONES-SEED pilot protocol

[Motion Data by Bones Studio](https://bones.studio/). Follow the [dataset access instructions](../getting-started/public-datasets.md) and the BONES-SEED licence. Keep source motion, retargeted motion and take lists local. Use a local copy of revision `2f59b2077b9da34dd4e43618e705c7cb962c9a66` under `data/seed`. Select the actor with the most original recordings among the first 48 BVH files in archive order. This produces ten original recordings. The sample represents one actor. Keep mirrored copies separate when estimating coverage.

```python
from collections import Counter
from itertools import islice
from pathlib import Path
import tarfile
from mocap2myo import bones_seed

root = Path("data/seed")
rows = {r["move_soma_proportional_path"]: r for r in bones_seed.metadata(root).values()}
with tarfile.open(root / "soma_proportional.tar.gz", "r|gz") as archive:
    files = (m.name for m in archive if m.isfile() and m.name.endswith(".bvh"))
    sample = [rows[name] for name in islice(files, 48)]
originals = [r for r in sample if not bones_seed.mirrored(r)]
actor = Counter(r["take_actor"] for r in originals).most_common(1)[0][0]
takes = [r["filename"] for r in originals if r["take_actor"] == actor]
Path("data/pilot.txt").write_text("\n".join(takes) + "\n", encoding="utf-8")
```

The following commands use the bundled model. For another profile, set `M2M_MODEL` before import and keep it set during tracking. Use a new study folder for each model. The importer uses the selected profile's landmarks and standing height. An explicit profile height takes precedence. The computed height already includes the soft tissue allowance. The study writer escapes local paths in TOML.

```bash
mocap2myo import bones-seed data/seed data/pilot --takes data/pilot.txt --workers 2
mocap2myo run --dataset data/pilot/a000/a000.toml --gpu --to report
```

Check `clips.json` and any `failed_clips.json` against the requested list. Then inspect `ik/report.json` and `ik/qa.json`. The importer generates 50 virtual markers at 60 Hz. The default calibration uses eight iterations with 40 sampled frames and additional foot contact frames. Fitting and evaluating the same recordings measures calibration fit. For an independent test, pass a separate list to `--calibration-takes` and evaluate only the requested test recordings.

Count PASS trials and their frames separately. Keep WARN and FAIL trials for review. Inspect `limb_lost_s` and residuals for each limb in seated poses with crossed legs. A low median residual can conceal loss of a single limb. Verify that frames classified as standing depict upright poses. Object contacts require separate reference labels.
