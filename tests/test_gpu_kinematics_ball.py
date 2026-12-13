"""GpuKinematics (Warp on CPU or CUDA) against MuJoCo: marker and sole-point
positions and their Jacobians (finite differences of MarkerModel.pose) on a model with ball
joints among the IK joints, and on the default profile.

  python tests/test_gpu_kinematics_ball.py [PROFILE ...]   (default: myofullbody + a ball model)
"""
import sys

import numpy as np
from scipy.spatial.transform import Rotation as sRot

from mocap2myo import ik


def ball_model():
  """MyoFullBody with each shoulder's three hinges (elv_angle, shoulder_elv, shoulder_rot)
  replaced by one ball joint at the shoulder: a model with ball IK joints, built here."""
  import mujoco
  from mocap2myo import profile as P
  prof = P.load("myofullbody")
  spec = prof.spec()
  for s in "rl":
    js = [spec.joint(f"{n}_{s}") for n in ("elv_angle", "shoulder_elv", "shoulder_rot")]
    body, pos = js[0].parent, np.array(js[0].pos)
    for j in js:
      for e in list(spec.equalities):  # couplings that name these joints go with them
        if j.name in (e.name1, e.name2):
          spec.delete(e)
      spec.delete(j)
    body.add_joint(name=f"shoulder_ball_{s}", type=mujoco.mjtJoint.mjJNT_BALL, pos=pos,
                   range=[0, 2.5], limited=mujoco.mjtLimited.mjLIMITED_TRUE)
  prof.spec = lambda: spec
  prof.ik_cfg["joints"] = [j for j in prof.ik_cfg["joints"]
                           if not j.startswith(("elv_angle", "shoulder_elv", "shoulder_rot"))] \
      + ["shoulder_ball_r", "shoulder_ball_l"]
  prof.ik_cfg.pop("smooth_gated", None)
  return ik.MarkerModel(prof, "soma_bvh")


def check(mm, rng, n=8, h=1e-6, device="cpu"):
  import torch
  from mocap2myo import ik_gpu
  gk = ik_gpu.GpuKinematics(mm, device=device)
  worst_p = worst_j = 0.0
  for _ in range(n):
    x = np.r_[rng.normal(size=3) * 0.1 + [0, 0, 1], np.zeros(3),
              mm.lo + rng.random(len(mm.lo)) * (mm.hi - mm.lo)]
    for k, a, r0, lim in mm.balls:
      v = rng.normal(size=3)
      x[6 + k:9 + k] = v / np.linalg.norm(v) * rng.uniform(0, min(lim, 0.95 * np.pi))
    qroot = sRot.random(random_state=rng.integers(1 << 30)).as_quat()[[3, 0, 1, 2]]
    q = mm.pose(x, qroot)
    Rr = sRot.from_quat(q[[4, 5, 6, 3]]).as_matrix()
    t = dict(dtype=torch.float64, device=device)
    pts, jac = gk.fk(torch.tensor(x[None, :3], **t), torch.tensor(Rr[None], **t),
                     torch.tensor(x[None, 6:], **t), torch.zeros(1, dtype=torch.int32, device=device))
    pts, jac = pts[0].cpu().numpy(), jac[0].cpu().numpy()  # [npt, 3], [npt, 3, nx]

    def world(xx):
      qq = mm.pose(xx, qroot)
      mk = mm.markers(qq)
      return np.r_[mk, mm.foot_points()]
    ref = world(x)
    act = np.r_[mm.active, np.ones(len(mm.fp_body), bool)]
    worst_p = max(worst_p, np.abs(pts[act] - ref[act]).max())
    for c in range(6, len(x)):
      xp, xm = x.copy(), x.copy()
      xp[c] += h
      xm[c] -= h
      fd = (world(xp) - world(xm)) / (2 * h)
      worst_j = max(worst_j, np.abs(jac[act, :, c] - fd[act]).max())
  return worst_p, worst_j


def test_ball_angle():
  # Each component is legal, but their composite angle exceeds the shoulder limit.
  mm = ball_model()
  x = np.r_[mm.qref[:3], np.zeros(3), mm.jx(mm.qref)]
  k, a, _, limit = mm.balls[0]
  x[6 + k:9 + k] = limit * np.array([0.8, 0.8, 0.0])
  root = mm.qref[3:7]
  target = mm.markers(mm.pose(x, root)).copy()
  sol, _ = mm.solve(target, x, root)
  q = mm.pose(sol, root)
  assert sRot.from_quat(q[a:a + 4][[1, 2, 3, 0]]).magnitude() <= limit + 1e-12


def test_rotated_initial_pose_keeps_model_reference(monkeypatch):
  from mocap2myo import profile

  def rotated_start(self, m):
    q = m.qpos0.copy()
    a = m.joint("shoulder_ball_r").qposadr[0]
    q[a:a + 4] = sRot.from_rotvec([0.5, 0., 0.]).as_quat()[[3, 0, 1, 2]]
    return q

  monkeypatch.setattr(profile.Profile, "reference_qpos", rotated_start)
  mm = ball_model()
  k = mm.free.index("shoulder_ball_r:rx")
  np.testing.assert_allclose(mm.jx(mm.m.qpos0)[k:k + 3], 0., atol=1e-14)
  np.testing.assert_allclose(mm.jx(mm.qref)[k:k + 3], [0.5, 0., 0.], atol=1e-14)
  np.testing.assert_allclose(mm.set_jx(mm.qref.copy(), mm.jx(mm.m.qpos0)), mm.m.qpos0, atol=1e-14)


def test_speed_box_at_angle_limit():
  # Radially normalizing the first row would violate the previous frame's speed box.
  q = np.array([[0.9, 0.3, 0.45], [0.1, 0.0, 0.2], [0., 0., 0.]])
  lo = np.array([[0.89, 0.1, 0.25], [-1.] * 3, [-1.] * 3])
  hi = np.array([[1.0, 0.3, 0.45], [1.] * 3, [1.] * 3])
  ik._limit_balls(q, lo, hi, np.array([[0, 1, 2]]), np.array([[1.]]))
  assert np.all(q >= lo) and np.all(q <= hi)
  np.testing.assert_allclose(np.linalg.norm(q[0]), 1.)
  np.testing.assert_array_equal(q[1:], [[0.1, 0., 0.2], [0., 0., 0.]])


def _shoulder_step(mm):
  x = np.r_[mm.qref[:3], np.zeros(3), mm.jx(mm.qref)]
  k, a, _, _ = mm.balls[0]
  target = x.copy()
  target[6 + k:9 + k] = [0.5, 0.5, 0.0]
  markers = mm.markers(mm.pose(target, mm.qref[3:7])).copy()
  return x, target, markers, a


def test_ball_speed():
  mm = ball_model()
  x, target, markers, a = _shoulder_step(mm)
  root = mm.qref[3:7]
  contact = dict(anchors={}, floor=-1., w_floor=0., w_anchor=0., max_step=15 / 60)
  sol, _ = mm.solve(markers, target, root, x_prev=x, contact=contact)
  angle = sRot.from_quat(mm.pose(sol, root)[a:a + 4][[1, 2, 3, 0]]).magnitude()
  assert 0 < angle <= contact["max_step"] + 1e-12


def test_legal_ball_step_keeps_its_rotation():
  # At a rotated start the vector step can exceed the relative angle.
  prev = np.array([2., 0., 0.])
  q = np.array([2., 0.19, 0.19])
  assert (sRot.from_rotvec(q) * sRot.from_rotvec(prev).inv()).magnitude() < 0.25 < np.linalg.norm(q - prev)
  expected = q.copy()
  ik._limit_ball_steps(q, prev, np.array([[0, 1, 2]]), 0.25)
  np.testing.assert_array_equal(q, expected)


def test_warp_ball():
  import pytest
  torch = pytest.importorskip("torch")
  pytest.importorskip("warp")
  from mocap2myo import ik_gpu
  mm = ball_model()
  for device in (["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]):
    p, j = check(mm, np.random.default_rng(0), n=2, device=device)
    assert p < 1e-10 and j < 1e-6, (p, j)
    solver = ik_gpu.GpuIK(mm, device=device)
    batch = ik_gpu._Batch(solver, 2, smooth=False, contact=False)
    batch.lo[:] = solver.jlo
    batch.hi[:] = solver.jhi
    batch.q[:] = solver.jhi * 0.8
    solver.start(batch)
    solver.iterate(batch)
    angles = torch.linalg.norm(batch.q[:, solver.ball_idx], dim=-1)
    assert torch.all(angles <= solver.ball_radius2[:, 0].sqrt() + 1e-12)


def test_warp_ball_speed():
  import pytest
  torch = pytest.importorskip("torch")
  pytest.importorskip("warp")
  from mocap2myo import ik_gpu
  mm = ball_model()
  x, _, markers, a = _shoulder_step(mm)
  P = np.stack([mm.markers(mm.qref).copy(), markers])
  first = (x, np.zeros(len(mm.labels)), mm.qref[3:7])
  for device in (["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]):
    (q, _), = ik_gpu.ik_trials_gpu(mm, [P], first=[first], rate=60, smooth=0., w_floor=0., w_anchor=0.,
                                  robust=0.025, device=device, graphs=device != "cpu", min_batch=1)
    r = sRot.from_quat(q[:, [a + 1, a + 2, a + 3, a]])
    assert 0 < (r[1] * r[0].inv()).magnitude() <= 15 / 60 + 1e-12


if __name__ == "__main__":
  rng = np.random.default_rng(0)
  names = sys.argv[1:] or ["myofullbody", "ball"]
  for name in names:
    mm = ball_model() if name == "ball" else ik.MarkerModel(name, "soma_bvh")
    p, j = check(mm, rng)
    print(f"{name}: balls {mm.ball_joints}; max |point - MuJoCo| {p:.2e} m, "
          f"max |Jacobian - finite difference| {j:.2e}")
    assert p < 1e-10 and j < 1e-6, (p, j)
  print("ok")
