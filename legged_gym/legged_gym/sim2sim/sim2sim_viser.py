#!/usr/bin/env python3
"""Universal MuJoCo + Viser Web 3D Sim2Sim Viewer.

Loads compatible ONNX + JSON policies via UniversalPolicyRunner.

Usage from the repository root:
    python legged_gym/legged_gym/sim2sim/sim2sim_viser.py \
        --model <model_dir> --host 127.0.0.1 --port 8080

Open http://127.0.0.1:8080 in your browser.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from runtime.policy_runner import UniversalPolicyRunner, quat_rotate_inverse_wxyz


SCENES_DIR = os.path.join(SCRIPT_DIR, "assets", "mjcf", "scenes")
MODELS_DIR = os.path.join(SCRIPT_DIR, "exported_models")
NOSING_SCENE = "stairs_nosing"
STAIR_FIELDS = (("级高", 80, 160), ("前沿间距", 250, 350), ("外挑", 0, 30), ("前沿厚度", 20, 40))
DEFAULT_STAIR_MM = (148, 283, 20, 30)

TERRAIN_LABELS = {
    "flat": "flat (平地)",
    "stairs_up_down": "stairs_up_down (10/14cm 上下楼梯)",
    "stairs_148_283": "stairs_148_283 (14.8×28.3cm 实物楼梯)",
    NOSING_SCENE: "stairs_nosing (可调外挑楼梯 · 上下各10级)",
    "slopes": "slopes (12°/18° 坡道与侧坡)",
    "discrete_obstacles": "discrete_obstacles (离散障碍块)",
    "mixed_parkour": "mixed_parkour (综合跑酷测试场)",
    "robocon2027": "robocon2027 (Robocon 2027 赛场)",
}


def discover_scenes() -> Dict[str, str]:
    """Map labels to XML paths or the in-memory staircase."""
    xmls = sorted(glob.glob(os.path.join(SCENES_DIR, "*.xml")))
    by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in xmls}
    by_stem[NOSING_SCENE] = NOSING_SCENE
    ordered: Dict[str, str] = {}
    for stem in TERRAIN_LABELS:
        if stem in by_stem:
            ordered[TERRAIN_LABELS.get(stem, stem)] = by_stem.pop(stem)
    for stem, path in sorted(by_stem.items()):
        ordered[TERRAIN_LABELS.get(stem, stem)] = path
    return ordered


def _random_stair_mm():
    # One uniform flight, drawn from the training ranges for levels 6 to 9.
    rng = np.random.default_rng()
    lo, hi, short, long, max_nose, prob = (
        (80, 95, 280, 350, 0, 0.0),
        (105, 120, 260, 350, 15, 0.25),
        (130, 145, 250, 330, 20, 0.4),
        (145, 160, 250, 320, 30, 0.5),
    )[rng.integers(4)]
    going = rng.integers(short, long + 1)
    rise = rng.integers(lo, min(hi, 150 if going <= 250 else hi) + 1)
    nose = rng.integers(10, max_nose + 1) if rng.random() < prob else 0
    return tuple(map(int, (rise, going, nose, rng.integers(20, 41))))


def _nosing_model(stair_mm) -> mujoco.MjModel:
    """Stack non-overlapping courses. Both nosings face the lower step."""
    if len(stair_mm) != 4 or not all(lo <= v <= hi for v, (_, lo, hi) in zip(stair_mm, STAIR_FIELDS)):
        raise ValueError(f"Invalid staircase dimensions (mm): {stair_mm}, expected {STAIR_FIELDS}")
    rise, going, nose, thick = (v / 1000.0 for v in stair_mm)
    spec = mujoco.MjSpec.from_file(os.path.join(SCENES_DIR, "flat.xml"))
    center = 1.5 + 9 * going + 0.7  # 1.5 m approach, 1.4 m top landing

    def box(name, half_length, z0, z1, color):
        spec.worldbody.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[center, 0, (z0 + z1) / 2], size=[half_length, 1.5, (z1 - z0) / 2],
            rgba=color, friction=[1.0, 0.05, 0.05],
        )

    for i in range(10):
        half_length = 0.7 + (9 - i) * going
        top = (i + 1) * rise
        # Set the riser back without changing nose-to-nose spacing.
        split = top - thick if nose else top
        box(f"riser_{i+1}", half_length - nose, i * rise, split, [0.56, 0.36, 0.27, 1])
        if nose:
            box(f"tread_{i+1}", half_length, split, top, [0.82, 0.57, 0.39, 1])
    return spec.compile()


def discover_models(extra_model: Optional[str] = None) -> Dict[str, str]:
    """Return ordered mapping: display_name -> policy_config.json path."""
    found: Dict[str, str] = {}
    if extra_model:
        p = os.path.abspath(extra_model)
        cfg_p = os.path.join(p, "policy_config.json") if os.path.isdir(p) else p
        if not os.path.isfile(cfg_p):
            raise FileNotFoundError(f"Cannot load --model: {cfg_p}")
        label = os.path.basename(os.path.dirname(cfg_p))
        found[label] = cfg_p
    for cfg_p in sorted(glob.glob(os.path.join(MODELS_DIR, "*", "policy_config.json")), reverse=True):
        label = os.path.basename(os.path.dirname(cfg_p))
        if label not in found:
            found[label] = cfg_p
    return found


def _quat_wxyz_to_matrix4(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    rot9 = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot9, np.asarray(quat_wxyz, dtype=np.float64))
    mat[:3, :3] = rot9.reshape(3, 3)
    mat[:3, 3] = pos
    return mat


def _quat_wxyz_to_rpy(q: np.ndarray) -> Tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _geom_rgba(model: mujoco.MjModel, gid: int) -> np.ndarray:
    rgba = np.array(model.geom_rgba[gid], dtype=np.float32)
    matid = int(model.geom_matid[gid])
    if matid >= 0:
        mat_rgba = np.array(model.mat_rgba[matid], dtype=np.float32)
        if np.allclose(rgba, [0.5, 0.5, 0.5, 1.0], atol=1e-3):
            rgba = mat_rgba
    rgba = np.clip(rgba, 0.0, 1.0)
    return (rgba * 255.0).astype(np.uint8)


def _geom_to_trimesh(model: mujoco.MjModel, gid: int) -> Optional[trimesh.Trimesh]:
    gtype = int(model.geom_type[gid])
    size = np.array(model.geom_size[gid], dtype=np.float64)

    if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
        return None
    elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(model.geom_dataid[gid])
        if mid < 0:
            return None
        v_adr = int(model.mesh_vertadr[mid])
        v_num = int(model.mesh_vertnum[mid])
        f_adr = int(model.mesh_faceadr[mid])
        f_num = int(model.mesh_facenum[mid])
        verts = np.array(model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float64)
        faces = np.array(model.mesh_face[f_adr : f_adr + f_num], dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2.0 * size)
    elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=float(size[0]))
    elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=float(size[0]), height=2.0 * float(size[1]), sections=20)
    elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(height=2.0 * float(size[1]), radius=float(size[0]), count=[12, 12])
    else:
        return None

    tf = _quat_wxyz_to_matrix4(model.geom_pos[gid], model.geom_quat[gid])
    mesh.apply_transform(tf)

    rgba_u8 = _geom_rgba(model, gid)
    mat = PBRMaterial(
        baseColorFactor=rgba_u8,
        metallicFactor=0.08,
        roughnessFactor=0.72,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    return mesh


def build_body_glbs(model: mujoco.MjModel, include_robot: bool = True) -> Tuple[Optional[bytes], Dict[int, bytes], Dict[int, bytes]]:
    """Build single merged GLB for static world terrain, plus per-body visual & collision GLBs."""
    world_meshes: List[Tuple[str, trimesh.Trimesh]] = []
    body_visual: Dict[int, List[Tuple[str, trimesh.Trimesh]]] = {}
    body_collision: Dict[int, List[Tuple[str, trimesh.Trimesh]]] = {}

    for gid in range(model.ngeom):
        if not include_robot and int(model.geom_bodyid[gid]) != 0:
            continue
        bid = int(model.geom_bodyid[gid])
        group = int(model.geom_group[gid])
        has_col = (int(model.geom_contype[gid]) > 0) or (int(model.geom_conaffinity[gid]) > 0)
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"

        mesh = _geom_to_trimesh(model, gid)
        if mesh is None:
            continue

        if bid == 0:
            world_meshes.append((f"w_{gid}_{gname}", mesh))
        else:
            # In rcdog.xml: group 1 = visual meshes, group 4 = collision primitives
            is_visual = (group == 1) or (not has_col)
            if is_visual:
                body_visual.setdefault(bid, []).append((f"v_{gid}_{gname}", mesh))
            else:
                col_mat = PBRMaterial(
                    baseColorFactor=np.array([40, 210, 120, 110], dtype=np.uint8),
                    alphaMode="BLEND",
                    metallicFactor=0.0,
                    roughnessFactor=0.8,
                )
                mesh.visual = trimesh.visual.TextureVisuals(material=col_mat)
                body_collision.setdefault(bid, []).append((f"c_{gid}_{gname}", mesh))

    def pack_glb(items: List[Tuple[str, trimesh.Trimesh]]) -> Optional[bytes]:
        if not items:
            return None
        scene = trimesh.Scene()
        for name, m in items:
            scene.add_geometry(m, node_name=name, geom_name=name)
        return scene.export(file_type="glb")

    world_glb = pack_glb(world_meshes)
    vis_glbs = {bid: pack_glb(items) for bid, items in body_visual.items() if items}
    col_glbs = {bid: pack_glb(items) for bid, items in body_collision.items() if items}
    return world_glb, vis_glbs, col_glbs


class J60Simulation:
    """CDUT sensor and target timing on the simulation clock, independent of rendering."""

    # Representative transport ages, not measured end-to-end latencies. The gyro
    # filter's own phase lag is additional. Units are seconds.
    IMU_DT = 1.0 / 200
    GYRO_AGE, GRAVITY_AGE, JOINT_AGE, TARGET_DELAY = 0.005, 0.0075, 0.002, 0.003

    @staticmethod
    def supports(runner):
        names = {f"{leg}_{axis}_joint" for leg in ("fl", "fr", "rl", "rr")
                 for axis in ("hip", "thigh", "calf")}
        return set(runner.robot_joint_names) == names and "dof_pos_limits" in runner.cfg["joints"]

    def __init__(self, ctx):
        runner, self.dt = ctx.runner, ctx.sim_dt
        joints, order = runner.cfg["joints"], runner.policy_to_robot
        calf = np.array([name.endswith("_calf_joint") for name in runner.robot_joint_names])
        r2 = np.where(calf, 4.0, 1.0)
        # Quantize the nominal gains once, in motor space. Preserve the policy JSON.
        for name, gain, maximum, scale in (("kp", runner.kp_robot, 1023, 1), ("kd", runner.kd_robot, 51, 5)):
            # Use the JSON precision at half-code boundaries (e.g. Kd=0.7).
            nominal = np.broadcast_to(np.asarray(joints[name], dtype=float), order.shape)[order]
            code = np.floor(np.clip(nominal / r2, 0, maximum) * scale + 0.5)
            gain[:] = code * r2 / scale

        lo, hi = np.asarray(joints["dof_pos_limits"], dtype=float)[order].T
        factor = float(runner.cfg.get("control", {}).get("joint_limit_factor", 1.0))
        self.rates = (np.asarray(joints["target_rates"], dtype=float)[order]
                      if "target_rates" in joints else np.where(calf, 25.0, 30.0))
        if not (0 < factor <= 1 and np.all(hi > lo) and np.all(self.rates > 0)
                and np.isfinite(self.rates).all()):
            raise ValueError("Invalid J60 joint limits or target rates")
        margin = (hi - lo) * (1 - factor) / 2
        self.lower, self.upper = lo + margin, hi - margin
        self.goal = self.sent = np.clip(ctx.data.qpos[ctx.qpos_adr], self.lower, self.upper)

        # WitImuSensor: 30 Hz Butterworth, initialized at the first measurement.
        k = math.tan(math.pi * 30 * self.IMU_DT)
        norm = 1 / (1 + math.sqrt(2) * k + k * k)
        self.b = k * k * norm
        self.a1 = 2 * (k * k - 1) * norm
        self.a2 = (1 - math.sqrt(2) * k + k * k) * norm
        self.raw = ctx.data.qvel[3:6].copy()
        self.z1, self.z2 = (1 - self.b) * self.raw, (self.b - self.a2) * self.raw
        self.phase = 0.0
        self.gyros = deque([self.raw], maxlen=1 + math.ceil(self.GYRO_AGE / self.IMU_DT))
        self.states = deque(maxlen=1 + math.ceil(max(self.GRAVITY_AGE, self.JOINT_AGE) / self.dt))
        self._save_state(ctx)

    def _save_state(self, ctx):
        d = ctx.data
        self.states.appendleft(np.concatenate((d.qpos[3:7], d.qpos[ctx.qpos_adr], d.qvel[ctx.qvel_adr])))

    def record(self, ctx):
        self._save_state(ctx)
        raw = ctx.data.qvel[3:6]
        self.phase += self.dt
        # 5 ms IMU ticks can fall between the 2 ms MuJoCo ticks.
        while self.phase >= self.IMU_DT - 1e-12:
            self.phase = max(0.0, self.phase - self.IMU_DT)
            x = raw + (self.raw - raw) * (self.phase / self.dt)
            y = self.b * x + self.z1
            self.z1 = 2 * self.b * x - self.a1 * y + self.z2
            self.z2 = self.b * x - self.a2 * y
            self.gyros.appendleft(y)
        self.raw = raw.copy()

    @staticmethod
    def _past(samples, age):
        age = min(max(age, 0.0), len(samples) - 1)
        i = int(age)
        if age == i:
            return samples[i]
        return samples[i] + (age - i) * (samples[i + 1] - samples[i])

    def observe(self):
        gyro = self._past(self.gyros, (self.GYRO_AGE - self.phase) / self.IMU_DT)
        quat = self._past(self.states, self.GRAVITY_AGE / self.dt)[:4]
        gravity = quat_rotate_inverse_wxyz(quat / np.linalg.norm(quat), [0., 0., -1.])
        q, dq = np.split(self._past(self.states, self.JOINT_AGE / self.dt)[4:], 2)
        return gyro, gravity, q, dq

    def target(self, desired, substep):
        if substep == 0:
            self.previous, self.goal = self.goal, np.clip(desired, self.lower, self.upper)
        # Continue slewing towards the prior goal during transport, splitting a
        # tick if the new target arrives mid-step. Never clamp measured qvel.
        held = min(self.dt, max(0.0, self.TARGET_DELAY - substep * self.dt))
        for goal, duration in ((self.previous, held), (self.goal, self.dt - held)):
            if duration > 0:
                step = self.rates * duration
                self.sent = self.sent + np.clip(goal - self.sent, -step, step)
        return self.sent


class MuJoCoSimContext:
    """Encapsulates MuJoCo model/data + UniversalPolicyRunner with clean hot-swap support."""

    def __init__(self, scene_xml: str, policy_path: str, sim_dt_override: Optional[float] = None,
                 stair_mm=DEFAULT_STAIR_MM, hardware=True):
        self.stair_mm = tuple(stair_mm)
        self.hardware = hardware
        self.scene_xml = scene_xml
        self.policy_path = policy_path
        self.sim_dt_override = sim_dt_override

        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self.runner: UniversalPolicyRunner
        self.act_joint_names: List[str] = []
        self.qpos_adr: np.ndarray
        self.qvel_adr: np.ndarray
        self.ctrl_ids: np.ndarray
        self.sim_dt: float = 0.002
        self.decimation: int = 10
        self.q_target: np.ndarray
        self.last_tau: np.ndarray
        self.sim_time: float = 0.0
        self.step_count: int = 0

        self.load_scene_and_policy(scene_xml, policy_path)

    def load_scene_and_policy(self, scene_xml: str, policy_path: str):
        self.scene_xml = scene_xml
        self.policy_path = policy_path

        self.model = (_nosing_model(self.stair_mm) if scene_xml == NOSING_SCENE
                      else mujoco.MjModel.from_xml_path(scene_xml))
        self.data = mujoco.MjData(self.model)

        # Map actuators to their joint names, qpos/qvel addresses, and ctrl indices
        act_names, qpos_a, qvel_a, ctrl_i = [], [], [], []
        for aid in range(self.model.nu):
            jid = int(self.model.actuator_trnid[aid, 0])
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            act_names.append(jname)
            qpos_a.append(int(self.model.jnt_qposadr[jid]))
            qvel_a.append(int(self.model.jnt_dofadr[jid]))
            ctrl_i.append(aid)

        self.act_joint_names = act_names
        self.qpos_adr = np.asarray(qpos_a, dtype=np.int64)
        self.qvel_adr = np.asarray(qvel_a, dtype=np.int64)
        self.ctrl_ids = np.asarray(ctrl_i, dtype=np.int64)

        self.runner = UniversalPolicyRunner(policy_path, robot_joint_names=self.act_joint_names)

        # Sync armature & timestep from JSON (unless overridden)
        self.sim_dt = float(self.sim_dt_override or self.runner.sim_dt)
        self.model.opt.timestep = self.sim_dt
        self.decimation = max(1, int(round(self.runner.control_dt / self.sim_dt)))

        for i, v_adr in enumerate(self.qvel_adr):
            if self.runner.armature_robot[i] > 0.0:
                self.model.dof_armature[v_adr] = float(self.runner.armature_robot[i])

        self.q_target = self.runner.default_pos_robot.copy()
        self.last_tau = np.zeros(len(self.act_joint_names), dtype=np.float64)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = self.runner.init_base_pos
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.data.qpos[self.qpos_adr] = self.runner.default_pos_robot.astype(np.float64)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.runner.reset()
        # Restore nominal gains on every reset, including mode/model changes.
        self.runner.set_robot_joints(self.act_joint_names)
        self.j60 = J60Simulation(self) if self.hardware and J60Simulation.supports(self.runner) else None
        self.q_target = self.runner.default_pos_robot.copy()
        self.last_tau[:] = 0.0
        self.sim_time = 0.0
        self.step_count = 0

    def push_robot(self, speed_xy: float = 0.8):
        angle = np.random.uniform(0.0, 2.0 * math.pi)
        self.data.qvel[0] += speed_xy * math.cos(angle)
        self.data.qvel[1] += speed_xy * math.sin(angle)

    def get_base_state(self):
        base_pos = self.data.qpos[0:3].copy()
        base_quat = self.data.qpos[3:7].copy()  # [w, x, y, z]
        base_lin_vel_world = self.data.qvel[0:3].copy()
        base_lin_vel_body = quat_rotate_inverse_wxyz(base_quat, base_lin_vel_world)
        base_ang_vel_body = self.data.qvel[3:6].astype(np.float32).copy()
        proj_grav = quat_rotate_inverse_wxyz(base_quat, np.array([0.0, 0.0, -1.0], dtype=np.float64))
        return base_pos, base_quat, base_lin_vel_body, base_ang_vel_body, proj_grav

    def read_sensors(self):
        if self.j60 is not None:
            return self.j60.observe()
        _, _, _, gyro, gravity = self.get_base_state()
        return gyro, gravity, self.data.qpos[self.qpos_adr], self.data.qvel[self.qvel_adr]

    def step_joints(self, desired, substep, strength=None):
        self.q_target = self.j60.target(desired, substep) if self.j60 is not None else desired
        q, dq = self.data.qpos[self.qpos_adr], self.data.qvel[self.qvel_adr]
        self.last_tau = self.runner.compute_pd_torques(q, dq, self.q_target)
        if strength is not None:
            self.last_tau *= strength
        self.data.ctrl[self.ctrl_ids] = self.last_tau
        mujoco.mj_step(self.model, self.data)
        if self.j60 is not None:
            self.j60.record(self)
        return self.last_tau, dq

    def step_control(self, cmd: np.ndarray):
        """Run one policy control step (control_dt) with `decimation` physics substeps."""
        base_ang_vel_body, proj_grav, q_robot, dq_robot = self.read_sensors()
        base_lin_vel_body = quat_rotate_inverse_wxyz(self.data.qpos[3:7], self.data.qvel[:3])

        q_target_robot, actions, aux = self.runner.step(
            base_ang_vel=base_ang_vel_body,
            projected_gravity=proj_grav,
            commands=cmd,
            dof_pos_robot=q_robot,
            dof_vel_robot=dq_robot,
            base_lin_vel=base_lin_vel_body,
        )
        for substep in range(self.decimation):
            self.step_joints(q_target_robot, substep)

        self.sim_time += self.decimation * self.sim_dt
        self.step_count += 1
        return actions, aux


def run_headless(ctx: MuJoCoSimContext, steps: int, cmd: np.ndarray):
    """Run automated headless MuJoCo Sim2Sim benchmark & sanity check."""
    heights, vxs, vys, wzs, max_tau_pcts, est_errs, infer_ms = [], [], [], [], [], [], []
    fallen = False

    for s in range(steps):
        _, aux = ctx.step_control(cmd)
        base_pos, base_quat, lin_vel, ang_vel, proj_grav = ctx.get_base_state()
        heights.append(float(base_pos[2]))
        vxs.append(float(lin_vel[0]))
        vys.append(float(lin_vel[1]))
        wzs.append(float(ang_vel[2]))
        tau_pct = float(np.max(np.abs(ctx.last_tau) / (ctx.runner.torque_limits_robot + 1e-6)) * 100.0)
        max_tau_pcts.append(tau_pct)
        infer_ms.append(ctx.runner.last_infer_ms)
        if "est_vel" in aux and len(aux["est_vel"]) >= 3:
            est_errs.append(float(np.linalg.norm(aux["est_vel"][:3] - lin_vel)))
        if base_pos[2] < 0.16 or proj_grav[2] > -0.35:
            fallen = True

    print(f"=== Headless Sim2Sim Summary ({steps} control steps = {ctx.sim_time:.2f}s) ===")
    print(f"Model:          {ctx.runner.name} ({ctx.runner.algorithm})")
    print(f"J60 emulation:  {ctx.j60 is not None}")
    print(f"Scene:          {os.path.basename(ctx.scene_xml)}")
    if ctx.scene_xml == NOSING_SCENE:
        print(f"Rise, going, nose, thickness (mm): {ctx.stair_mm}")
    print(f"Command:        vx={cmd[0]:+.2f}, vy={cmd[1]:+.2f}, wz={cmd[2]:+.2f}")
    print(f"Mean vel (2nd half): vx={np.mean(vxs[steps//2:]):+.3f}, vy={np.mean(vys[steps//2:]):+.3f}, wz={np.mean(wzs[steps//2:]):+.3f}")
    print(f"Base height z:  mean={np.mean(heights):.4f}m, min={np.min(heights):.4f}m, max={np.max(heights):.4f}m")
    if est_errs:
        print(f"CENet est_vel L2 err: mean={np.mean(est_errs[steps//2:]):.4f} m/s")
    print(f"Peak torque %:  mean={np.mean(max_tau_pcts):.1f}%, max={np.max(max_tau_pcts):.1f}%")
    print(f"ONNX infer ms:  mean={np.mean(infer_ms):.3f} ms")
    print(f"Fallen:         {fallen}")
    assert np.all(np.isfinite(heights)), "NaN/Inf in simulation!"
    return not fallen


def run_viser_app(args):
    scenes = discover_scenes()
    if not scenes:
        raise FileNotFoundError(f"No MuJoCo scene XMLs found in {SCENES_DIR}")

    models = discover_models(args.model)
    if not models:
        raise FileNotFoundError(
            f"No exported model found! Run exporters/export_dreamwaq.py first or pass --model <dir>."
        )

    # Initial scene selection
    init_scene_label = next(iter(scenes.keys()))
    if args.scene:
        for lbl, p in scenes.items():
            if args.scene == lbl or args.scene == os.path.splitext(os.path.basename(p))[0]:
                init_scene_label = lbl
                break
    init_model_label = next(iter(models.keys()))

    ctx = MuJoCoSimContext(scenes[init_scene_label], models[init_model_label], sim_dt_override=args.sim_dt,
                           stair_mm=getattr(args, "stair_mm", DEFAULT_STAIR_MM),
                           hardware=not getattr(args, "ideal", False))

    if args.headless_steps > 0:
        cmd = np.array([args.cmd_vx, args.cmd_vy, args.cmd_wz], dtype=np.float32)
        run_headless(ctx, args.headless_steps, cmd)
        return

    import viser

    server = viser.ViserServer(host=args.host, port=args.port, label="CDUT Dog Universal Sim2Sim")
    server.scene.set_up_direction("+z")
    server.scene.add_grid(
        "/world/grid",
        width=40.0,
        height=40.0,
        plane="xy",
        cell_size=0.5,
        section_size=1.0,
        position=(0.0, 0.0, -0.002),
    )

    sim_lock = threading.Lock()
    body_frames: Dict[int, object] = {}
    collision_handles: List[object] = []
    world_glb_cache: Dict[str, Optional[bytes]] = {}
    world_handle = None
    show_collisions = False

    DEFAULT_CAM_OFFSET = np.array([1.6, -1.6, 0.75], dtype=np.float64)
    cam_lock = threading.Lock()
    client_offsets: Dict[int, np.ndarray] = {}
    client_last_drag: Dict[int, float] = {}
    client_last_sent_target: Dict[int, np.ndarray] = {}
    smooth_target = np.array([0.0, 0.0, 0.35], dtype=np.float64)
    force_camera_snap = False

    def _safe_set_camera(client, pos_xyz: np.ndarray, target_xyz: np.ndarray):
        try:
            with client.atomic():
                client.camera.position = tuple(float(v) for v in pos_xyz)
                client.camera.look_at = tuple(float(v) for v in target_xyz)
        except Exception:
            pass

    def reset_camera_to_robot(reset_offset: bool = True):
        nonlocal smooth_target, force_camera_snap
        base_pos, _, _, _, _ = ctx.get_base_state()
        smooth_target = np.array([base_pos[0], base_pos[1], max(base_pos[2], 0.25)], dtype=np.float64)
        with cam_lock:
            for cid in list(client_offsets.keys()):
                if reset_offset:
                    client_offsets[cid] = DEFAULT_CAM_OFFSET.copy()
                client_last_drag[cid] = 0.0
                client_last_sent_target.pop(cid, None)
            force_camera_snap = True

    def rebuild_viser_scene(rebuild_robot: bool = True):
        nonlocal world_handle, body_frames, collision_handles
        if rebuild_robot or ctx.scene_xml == NOSING_SCENE or ctx.scene_xml not in world_glb_cache:
            world_glb, vis_glbs, col_glbs = build_body_glbs(ctx.model, include_robot=rebuild_robot)
            world_glb_cache[ctx.scene_xml] = world_glb
        else:
            world_glb = world_glb_cache[ctx.scene_xml]
            vis_glbs, col_glbs = {}, {}

        if world_handle is not None:
            world_handle.remove()
            world_handle = None
        if world_glb is not None:
            world_handle = server.scene.add_glb("/world/terrain", world_glb)

        if rebuild_robot:
            for fh in body_frames.values():
                fh.remove()
            body_frames.clear()
            collision_handles.clear()

            for bid in range(1, ctx.model.nbody):
                bname = mujoco.mj_id2name(ctx.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                frame = server.scene.add_frame(
                    f"/robot/{bname}",
                    show_axes=False,
                    position=tuple(ctx.data.xpos[bid].tolist()),
                    wxyz=tuple(ctx.data.xquat[bid].tolist()),
                )
                body_frames[bid] = frame
                if bid in vis_glbs and vis_glbs[bid] is not None:
                    server.scene.add_glb(f"/robot/{bname}/visual", vis_glbs[bid])
                if bid in col_glbs and col_glbs[bid] is not None:
                    ch = server.scene.add_glb(
                        f"/robot/{bname}/collision",
                        col_glbs[bid],
                        visible=show_collisions,
                    )
                    collision_handles.append(ch)

    rebuild_viser_scene(rebuild_robot=True)

    # --- Viser GUI Sidebar ---
    with server.gui.add_folder("模型与地形 (Model & Terrain)"):
        model_dropdown = server.gui.add_dropdown(
            "策略模型 (ONNX+JSON)",
            options=list(models.keys()),
            initial_value=init_model_label,
        )
        refresh_btn = server.gui.add_button("刷新导出模型列表")
        terrain_dropdown = server.gui.add_dropdown(
            "仿真地形 (Terrain)",
            options=list(scenes.keys()),
            initial_value=init_scene_label,
        )

    with server.gui.add_folder("外挑楼梯 (mm)", visible=ctx.scene_xml == NOSING_SCENE) as stair_folder:
        stair_inputs = [
            server.gui.add_slider(label, min=lo, max=hi, step=1, initial_value=v)
            for (label, lo, hi), v in zip(STAIR_FIELDS, ctx.stair_mm)
        ]
        apply_stairs = server.gui.add_button("应用尺寸并重置")
        random_stairs = server.gui.add_button("随机生成并重置")
        stair_info = server.gui.add_markdown(f"当前尺寸 **{' / '.join(map(str, ctx.stair_mm))}** mm")

    with server.gui.add_folder("速度指令 (Velocity Command)"):
        vx_lo, vx_hi = ctx.runner.cmd_ranges["lin_vel_x"]
        vy_lo, vy_hi = ctx.runner.cmd_ranges["lin_vel_y"]
        wz_lo, wz_hi = ctx.runner.cmd_ranges["ang_vel_yaw"]
        vx_slider = server.gui.add_slider("vx (m/s)", min=vx_lo * 1.5, max=vx_hi * 1.5, step=0.05, initial_value=0.0)
        vy_slider = server.gui.add_slider("vy (m/s)", min=vy_lo * 1.5, max=vy_hi * 1.5, step=0.05, initial_value=0.0)
        wz_slider = server.gui.add_slider("wz (rad/s)", min=wz_lo * 1.5, max=wz_hi * 1.5, step=0.05, initial_value=0.0)

        btn_stand = server.gui.add_button("站立 (0, 0, 0)")
        btn_walk = server.gui.add_button("前进 (vx=+0.5)")
        btn_fast = server.gui.add_button("快走 (vx=+1.0)")
        btn_back = server.gui.add_button("后退 (vx=-0.5)")
        btn_turn = server.gui.add_button("原地转 (wz=+0.8)")

    CAM_FOLLOW = "跟随 (可自由旋转)"
    CAM_CHASE = "尾随 (随航向转动)"
    CAM_FREE = "自由 (不跟随)"

    with server.gui.add_folder("仿真控制 (Simulation)"):
        pause_cb = server.gui.add_checkbox("暂停 (Pause)", initial_value=False)
        hardware_cb = server.gui.add_checkbox("模拟实机反馈与关节控制（切换重置）",
                                              initial_value=ctx.hardware,
                                              hint="200 Hz 陀螺仪采样、30 Hz 低通、反馈与执行延迟、PD 量化、目标角度和变化率限制",
                                              visible=J60Simulation.supports(ctx.runner))
        cam_mode_dd = server.gui.add_dropdown(
            "视角模式 (Camera)",
            options=[CAM_FOLLOW, CAM_CHASE, CAM_FREE],
            initial_value=CAM_FOLLOW,
        )
        center_cam_btn = server.gui.add_button("视角回正 (Center Camera)")
        col_cb = server.gui.add_checkbox("显示碰撞体 (Collision)", initial_value=False)
        speed_slider = server.gui.add_slider("仿真倍速", min=0.1, max=2.0, step=0.1, initial_value=1.0)
        reset_btn = server.gui.add_button("重置机器人 (Reset)")
        push_btn = server.gui.add_button("随机推一把 (+0.8 m/s)")

    with server.gui.add_folder("实时状态 (Telemetry)"):
        telemetry_md = server.gui.add_markdown("Initializing...")

    # --- GUI Callbacks ---
    @btn_stand.on_click
    def _(_):
        vx_slider.value = 0.0
        vy_slider.value = 0.0
        wz_slider.value = 0.0

    @btn_walk.on_click
    def _(_):
        vx_slider.value = 0.5
        vy_slider.value = 0.0
        wz_slider.value = 0.0

    @btn_fast.on_click
    def _(_):
        vx_slider.value = 1.0
        vy_slider.value = 0.0
        wz_slider.value = 0.0

    @btn_back.on_click
    def _(_):
        vx_slider.value = -0.5
        vy_slider.value = 0.0
        wz_slider.value = 0.0

    @btn_turn.on_click
    def _(_):
        vx_slider.value = 0.0
        vy_slider.value = 0.0
        wz_slider.value = 0.8

    @center_cam_btn.on_click
    def _(_):
        with sim_lock:
            reset_camera_to_robot(reset_offset=True)

    @cam_mode_dd.on_update
    def _(_):
        if cam_mode_dd.value != CAM_FREE:
            with sim_lock:
                reset_camera_to_robot(reset_offset=False)

    @hardware_cb.on_update
    @reset_btn.on_click
    def _(_):
        with sim_lock:
            ctx.hardware = hardware_cb.value
            ctx.reset()
            if cam_mode_dd.value != CAM_FREE:
                reset_camera_to_robot(reset_offset=False)

    @push_btn.on_click
    def _(_):
        with sim_lock:
            ctx.push_robot(0.8)

    @col_cb.on_update
    def _(_):
        nonlocal show_collisions
        show_collisions = bool(col_cb.value)
        for ch in collision_handles:
            ch.visible = show_collisions

    @refresh_btn.on_click
    def _(_):
        nonlocal models
        models = discover_models(args.model)
        if models:
            model_dropdown.options = list(models.keys())

    def switch_scene(scene):
        ctx.load_scene_and_policy(scene, ctx.policy_path)
        hardware_cb.visible = J60Simulation.supports(ctx.runner)
        rebuild_viser_scene(rebuild_robot=False)
        stair_folder.visible = scene == NOSING_SCENE
        if cam_mode_dd.value != CAM_FREE:
            reset_camera_to_robot(reset_offset=False)

    @terrain_dropdown.on_update
    def _(_):
        with sim_lock:
            switch_scene(scenes[terrain_dropdown.value])

    @apply_stairs.on_click
    @random_stairs.on_click
    def _(event):
        with sim_lock:
            if ctx.scene_xml != NOSING_SCENE:
                return
            if event.target is random_stairs:
                for slider, value in zip(stair_inputs, _random_stair_mm()):
                    slider.value = value
            ctx.stair_mm = tuple(s.value for s in stair_inputs)
            switch_scene(NOSING_SCENE)
            stair_info.content = f"当前尺寸 **{' / '.join(map(str, ctx.stair_mm))}** mm"

    @model_dropdown.on_update
    def _(_):
        sel = model_dropdown.value
        if sel in models:
            with sim_lock:
                ctx.load_scene_and_policy(ctx.scene_xml, models[sel])
                hardware_cb.visible = J60Simulation.supports(ctx.runner)

    @server.on_client_connect
    def _(client: viser.ClientHandle):
        cid = client.client_id
        with sim_lock:
            base_pos, _, _, _, _ = ctx.get_base_state()
            init_target = np.array([base_pos[0], base_pos[1], max(base_pos[2], 0.25)], dtype=np.float64)
        with cam_lock:
            client_offsets[cid] = DEFAULT_CAM_OFFSET.copy()
            client_last_drag[cid] = 0.0
            client_last_sent_target[cid] = init_target.copy()
        _safe_set_camera(client, init_target + DEFAULT_CAM_OFFSET, init_target)

        @client.camera.on_update
        def _(cam: viser.CameraHandle):
            try:
                rel = np.asarray(cam.position, dtype=np.float64) - np.asarray(cam.look_at, dtype=np.float64)
            except Exception:
                return
            if not np.all(np.isfinite(rel)):
                return
            dist = float(np.linalg.norm(rel))
            if dist < 0.25 or dist > 50.0:
                return
            with cam_lock:
                prev = client_offsets.get(cid)
                if cam_mode_dd.value == CAM_CHASE and prev is not None:
                    # In Chase mode, yaw is driven by robot heading; only adopt user's zoom/height changes
                    old_hd = float(np.linalg.norm(prev[:2]))
                    new_hd = float(np.linalg.norm(rel[:2]))
                    if abs(new_hd - old_hd) > 2e-2 or abs(rel[2] - prev[2]) > 2e-2:
                        client_offsets[cid] = rel
                        client_last_drag[cid] = time.perf_counter()
                else:
                    # In Follow/Free mode, (position - look_at) is invariant to pure camera translation,
                    # so it only changes when the user actually orbits or zooms with the mouse!
                    if prev is None or float(np.linalg.norm(rel - prev)) > 2e-3:
                        client_offsets[cid] = rel
                        client_last_drag[cid] = time.perf_counter()

    @server.on_client_disconnect
    def _(client: viser.ClientHandle):
        cid = client.client_id
        with cam_lock:
            client_offsets.pop(cid, None)
            client_last_drag.pop(cid, None)
            client_last_sent_target.pop(cid, None)

    # --- Main Simulation & Viser Sync Loop ---
    actual_port = server.get_port()
    if actual_port != args.port:
        print(f"[Viser Sim2Sim] Requested port {args.port} unavailable. Forward port {actual_port} instead.")
    print(f"[Viser Sim2Sim] Ready on http://{args.host}:{actual_port}")
    print(f"  Active Model:   {init_model_label} ({ctx.runner.algorithm})")
    print(f"  Active Terrain: {init_scene_label}")
    print(f"  Available Terrains: {list(scenes.keys())}")

    render_interval = 1.0 / 30.0
    telemetry_interval = 0.2
    last_render = time.perf_counter()
    last_telemetry = time.perf_counter()
    rtf = 1.0

    try:
        while True:
            t_loop = time.perf_counter()
            if not pause_cb.value:
                cmd = np.array([vx_slider.value, vy_slider.value, wz_slider.value], dtype=np.float32)
                with sim_lock:
                    _, aux = ctx.step_control(cmd)
            else:
                aux = ctx.runner.last_aux

            now = time.perf_counter()
            if now - last_render >= render_interval:
                with sim_lock:
                    with server.atomic():
                        for bid, frame in body_frames.items():
                            frame.position = tuple(ctx.data.xpos[bid].tolist())
                            frame.wxyz = tuple(ctx.data.xquat[bid].tolist())

                        base_pos, base_quat, lin_vel, ang_vel, proj_grav = ctx.get_base_state()
                        # Velocity arrow indicators above robot
                        p0 = base_pos + np.array([0.0, 0.0, 0.25])
                        rot9 = np.zeros(9, dtype=np.float64)
                        mujoco.mju_quat2Mat(rot9, base_quat)
                        R = rot9.reshape(3, 3)
                        cmd_w = R @ np.array([vx_slider.value, vy_slider.value, 0.0], dtype=np.float64)
                        vel_w = R @ np.array([lin_vel[0], lin_vel[1], 0.0], dtype=np.float64)
                        arrow_pts = []
                        arrow_cols = []
                        if np.linalg.norm(cmd_w) > 0.03:
                            arrow_pts.append([p0, p0 + 0.5 * cmd_w])
                            arrow_cols.append([40, 220, 80])
                        if np.linalg.norm(vel_w) > 0.03:
                            arrow_pts.append([p0, p0 + 0.5 * vel_w])
                            arrow_cols.append([50, 140, 255])
                        if arrow_pts:
                            server.scene.add_arrows(
                                "/robot/vel_arrows",
                                points=np.asarray(arrow_pts, dtype=np.float32),
                                colors=np.asarray(arrow_cols, dtype=np.uint8),
                                shaft_radius=0.012,
                                head_radius=0.028,
                                head_length=0.06,
                                visible=True,
                            )
                        else:
                            server.scene.add_arrows(
                                "/robot/vel_arrows",
                                points=np.array([[p0, p0 + np.array([0.05, 0.0, 0.0])]], dtype=np.float32),
                                colors=np.array([[40, 220, 80]], dtype=np.uint8),
                                shaft_radius=0.012,
                                head_radius=0.028,
                                head_length=0.06,
                                visible=False,
                            )

                    # Smooth 3D camera tracking (WAN-jitter-free & mouse-drag friendly)
                    raw_target = np.array([base_pos[0], base_pos[1], max(base_pos[2], 0.20)], dtype=np.float64)
                    if np.linalg.norm(raw_target - smooth_target) > 1.5:
                        smooth_target = raw_target.copy()
                    else:
                        smooth_target[:2] = 0.65 * smooth_target[:2] + 0.35 * raw_target[:2]
                        smooth_target[2] = 0.85 * smooth_target[2] + 0.15 * raw_target[2]

                    mode = cam_mode_dd.value
                    if mode != CAM_FREE:
                        _, _, yaw = _quat_wxyz_to_rpy(base_quat)
                        now_cam = time.perf_counter()
                        with cam_lock:
                            snap = force_camera_snap
                            force_camera_snap = False
                            for cid, client in server.get_clients().items():
                                # Don't fight the user while they are actively orbiting/zooming!
                                if not snap and (now_cam - client_last_drag.get(cid, 0.0)) < 0.25:
                                    continue
                                last_t = client_last_sent_target.get(cid)
                                if mode == CAM_CHASE:
                                    # Keep camera behind the dog along its heading yaw; preserve user's distance & pitch
                                    cur_off = client_offsets.get(cid, DEFAULT_CAM_OFFSET)
                                    horiz_d = max(float(np.linalg.norm(cur_off[:2])), 0.8)
                                    off = np.array(
                                        [-horiz_d * math.cos(yaw), -horiz_d * math.sin(yaw), cur_off[2]],
                                        dtype=np.float64,
                                    )
                                    need_send = snap or last_t is None or float(np.linalg.norm(smooth_target - last_t)) > 3e-3 or abs(ang_vel[2]) > 0.05
                                    if need_send:
                                        client_offsets[cid] = off
                                        _safe_set_camera(client, smooth_target + off, smooth_target)
                                        client_last_sent_target[cid] = smooth_target.copy()
                                else:
                                    # Follow mode: translate smoothly with robot in 3D, preserve user's exact orbit & zoom
                                    off = client_offsets.get(cid, DEFAULT_CAM_OFFSET)
                                    if snap or last_t is None or float(np.linalg.norm(smooth_target - last_t)) > 3e-3:
                                        _safe_set_camera(client, smooth_target + off, smooth_target)
                                        client_last_sent_target[cid] = smooth_target.copy()
                last_render = now

            if now - last_telemetry >= telemetry_interval:
                with sim_lock:
                    base_pos, base_quat, lin_vel, ang_vel, _ = ctx.get_base_state()
                    roll, pitch, _ = _quat_wxyz_to_rpy(base_quat)
                    tau_pct = float(np.max(np.abs(ctx.last_tau) / (ctx.runner.torque_limits_robot + 1e-6)) * 100.0)
                    est_line = ""
                    if "est_vel" in aux and len(aux["est_vel"]) >= 3:
                        ev = aux["est_vel"][:3]
                        err = float(np.linalg.norm(ev - lin_vel))
                        est_line = f"\n- **CENet 估计速度**: `({ev[0]:+.2f}, {ev[1]:+.2f}, {ev[2]:+.2f})` m/s (L2误差 `{err:.3f}`)"

                    telemetry_md.content = (
                        f"- **算法/模型**: `{ctx.runner.algorithm}` / `{ctx.runner.name}`\n"
                        f"- **指令**: `vx={vx_slider.value:+.2f}`, `vy={vy_slider.value:+.2f}`, `wz={wz_slider.value:+.2f}`\n"
                        f"- **实测速度**: `vx={lin_vel[0]:+.2f}`, `vy={lin_vel[1]:+.2f}`, `wz={ang_vel[2]:+.2f}`"
                        f"{est_line}\n"
                        f"- **机身**: `z={base_pos[2]:.3f}m`, `roll={math.degrees(roll):+.1f}°`, `pitch={math.degrees(pitch):+.1f}°`\n"
                        f"- **最大力矩占比**: `{tau_pct:.1f}%` | **ONNX**: `{ctx.runner.last_infer_ms:.2f} ms`\n"
                        f"- **仿真时间**: `{ctx.sim_time:.1f}s` | **RTF**: `{rtf:.2f}x`\n"
                        f"- *(绿箭头=指令速度，蓝箭头=实际速度)*"
                    )
                last_telemetry = now

            # Real-time pacing
            target_dt = ctx.runner.control_dt / max(0.1, float(speed_slider.value))
            elapsed = time.perf_counter() - t_loop
            if not pause_cb.value and elapsed > 0:
                rtf = 0.9 * rtf + 0.1 * min(ctx.runner.control_dt / max(elapsed, 1e-6), float(speed_slider.value))
            sleep_s = target_dt - elapsed
            if sleep_s > 0.0005:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[Viser Sim2Sim] Stopped.")


def main():
    parser = argparse.ArgumentParser(description="Universal ONNX+JSON MuJoCo Sim2Sim with Viser")
    parser.add_argument("--model", type=str, default=None, help="Path to exported model dir or policy_config.json")
    parser.add_argument("--scene", type=str, default="flat", help=f"Initial scene name ({', '.join(TERRAIN_LABELS)})")
    parser.add_argument("--stair_mm", nargs=4, type=int, default=DEFAULT_STAIR_MM,
                        metavar=("RISE", "GOING", "NOSE", "THICKNESS"), help="stairs_nosing dimensions in mm")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Viser bind host")
    parser.add_argument("--port", type=int, default=8080, help="Viser port")
    parser.add_argument("--sim_dt", type=float, default=None, help="Override MuJoCo physics timestep (default from JSON: 0.002)")
    parser.add_argument("--ideal", action="store_true", help="Use the original undelayed simulation without J60 emulation")
    parser.add_argument("--headless_steps", type=int, default=0, help="If >0, run headless verification for N control steps and exit")
    parser.add_argument("--cmd_vx", type=float, default=0.5, help="Headless command vx")
    parser.add_argument("--cmd_vy", type=float, default=0.0, help="Headless command vy")
    parser.add_argument("--cmd_wz", type=float, default=0.0, help="Headless command wz")
    args = parser.parse_args()
    run_viser_app(args)


if __name__ == "__main__":
    main()
