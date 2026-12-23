"""Universal ONNX + JSON Policy Runner for legged locomotion (DreamWaQ / HIMLoco / PPO / etc.).

Zero PyTorch / Isaac Gym dependency — uses only numpy, onnxruntime, and json so the exact
same runner works in MuJoCo Sim2Sim and real-robot deployment.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quat_rotate_inverse_wxyz(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate 3D vector from world frame into body frame given body orientation quaternion [w, x, y, z]."""
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    q_vec = np.array([x, y, z], dtype=np.float64)
    v = np.asarray(vec, dtype=np.float64)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v) * (2.0 * w)
    c = q_vec * (2.0 * float(np.dot(q_vec, v)))
    return (a - b + c).astype(np.float32)


class UniversalPolicyRunner:
    """Algorithm-agnostic policy runner driven entirely by policy_config.json + policy.onnx."""

    def __init__(
        self,
        model_dir_or_json: str,
        robot_joint_names: Optional[Sequence[str]] = None,
        verify_sha256: bool = True,
        intra_op_threads: int = 1,
    ):
        path = os.path.abspath(model_dir_or_json)
        if os.path.isdir(path):
            self.config_path = os.path.join(path, "policy_config.json")
            self.model_dir = path
        else:
            self.config_path = path
            self.model_dir = os.path.dirname(path)

        if not os.path.isfile(self.config_path):
            raise FileNotFoundError(f"Missing policy_config.json at {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        meta = self.cfg.get("meta", {})
        self.name = str(meta.get("name", os.path.basename(self.model_dir)))
        self.algorithm = str(meta.get("algorithm", "unknown"))
        onnx_rel = meta.get("onnx_file", "policy.onnx")
        self.onnx_path = os.path.join(self.model_dir, onnx_rel)
        if not os.path.isfile(self.onnx_path):
            raise FileNotFoundError(f"Missing ONNX model at {self.onnx_path}")

        expected_sha = meta.get("onnx_sha256")
        if verify_sha256 and expected_sha:
            actual_sha = _sha256_file(self.onnx_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"ONNX SHA-256 mismatch for {self.onnx_path}: expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                )

        # ONNX I/O spec
        io_cfg = self.cfg.get("onnx_io", {})
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(intra_op_threads)
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            self.onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        available_inputs = [i.name for i in self.session.get_inputs()]
        available_outputs = [o.name for o in self.session.get_outputs()]

        self.input_name = io_cfg.get("input_name", available_inputs[0])
        self.output_name = io_cfg.get("output_name", available_outputs[0])
        requested_aux = io_cfg.get("aux_outputs", [])
        self.aux_output_names = [n for n in requested_aux if n in available_outputs]
        self._fetch_names = [self.output_name] + self.aux_output_names

        # Joint parameters (in POLICY order)
        jcfg = self.cfg["joints"]
        self.policy_joint_names: List[str] = list(jcfg["names"])
        self.num_joints = len(self.policy_joint_names)
        self.default_pos_policy = np.asarray(jcfg["default_pos"], dtype=np.float32)
        self.action_scale_policy = self._as_joint_vec(jcfg["action_scale"])
        self.kp_policy = self._as_joint_vec(jcfg["kp"])
        self.kd_policy = self._as_joint_vec(jcfg["kd"])
        self.torque_limits_policy = self._as_joint_vec(jcfg["torque_limits"])
        self.armature_policy = self._as_joint_vec(jcfg.get("armature", 0.0))

        # Control parameters
        ccfg = self.cfg.get("control", {})
        self.control_dt = float(ccfg.get("control_dt", 0.02))
        self.sim_dt = float(ccfg.get("sim_dt", 0.002))
        self.action_clip = tuple(float(x) for x in ccfg.get("action_clip", [-100.0, 100.0]))
        self.init_base_pos = np.asarray(ccfg.get("init_base_pos", [0.0, 0.0, 0.37]), dtype=np.float64)

        # Observation & history contract
        ocfg = self.cfg["observation"]
        self.obs_dim = int(ocfg["obs_dim"])
        self.history_len = int(ocfg.get("history_len", 1))
        self.history_order = str(ocfg.get("history_order", "oldest_first"))
        if self.history_order not in ("oldest_first", "newest_first"):
            raise ValueError(f"Unsupported history_order: {self.history_order}")
        self.history_init = str(ocfg.get("history_init", "repeat_first"))
        self.obs_clip = tuple(float(x) for x in ocfg.get("obs_clip", [-100.0, 100.0]))
        self.obs_terms = list(ocfg["terms"])

        total_dim = sum(int(t["dim"]) for t in self.obs_terms)
        if total_dim != self.obs_dim:
            raise ValueError(f"Sum of observation.terms dims ({total_dim}) != obs_dim ({self.obs_dim})")

        # Validate ONNX input dimension
        in_shape = self.session.get_inputs()[0].shape
        expected_flat = self.history_len * self.obs_dim
        if len(in_shape) >= 2 and isinstance(in_shape[-1], int) and in_shape[-1] != expected_flat:
            raise ValueError(
                f"ONNX input dim ({in_shape[-1]}) != history_len * obs_dim ({expected_flat})"
            )

        # Command ranges (for UI bounds)
        cmd_cfg = self.cfg.get("commands", {})
        self.cmd_ranges = {
            "lin_vel_x": tuple(float(x) for x in cmd_cfg.get("lin_vel_x", [-1.0, 1.0])),
            "lin_vel_y": tuple(float(x) for x in cmd_cfg.get("lin_vel_y", [-1.0, 1.0])),
            "ang_vel_yaw": tuple(float(x) for x in cmd_cfg.get("ang_vel_yaw", [-1.0, 1.0])),
        }

        # Joint mapping between policy order and robot/simulator order
        self.set_robot_joints(robot_joint_names or self.policy_joint_names)

        # Runtime state
        self.obs_history = np.zeros((self.history_len, self.obs_dim), dtype=np.float32)
        self.last_actions_policy = np.zeros(self.num_joints, dtype=np.float32)
        self.last_aux: Dict[str, np.ndarray] = {}
        self.last_infer_ms: float = 0.0
        self._initialized = False

    def _as_joint_vec(self, val) -> np.ndarray:
        if isinstance(val, (int, float)):
            return np.full(self.num_joints, float(val), dtype=np.float32)
        arr = np.asarray(val, dtype=np.float32)
        if arr.shape != (self.num_joints,):
            raise ValueError(f"Expected length {self.num_joints}, got {arr.shape}")
        return arr

    def set_robot_joints(self, robot_joint_names: Sequence[str]):
        """Bind runner to a robot/simulator joint ordering by matching joint names."""
        self.robot_joint_names = list(robot_joint_names)
        if set(self.robot_joint_names) != set(self.policy_joint_names):
            missing = set(self.policy_joint_names) - set(self.robot_joint_names)
            extra = set(self.robot_joint_names) - set(self.policy_joint_names)
            raise ValueError(f"Joint name mismatch! missing={missing}, extra={extra}")

        robot_idx = {n: i for i, n in enumerate(self.robot_joint_names)}
        policy_idx = {n: i for i, n in enumerate(self.policy_joint_names)}
        # robot_to_policy[p] = r  =>  arr_policy = arr_robot[robot_to_policy]
        self.robot_to_policy = np.array([robot_idx[n] for n in self.policy_joint_names], dtype=np.int64)
        # policy_to_robot[r] = p  =>  arr_robot = arr_policy[policy_to_robot]
        self.policy_to_robot = np.array([policy_idx[n] for n in self.robot_joint_names], dtype=np.int64)

        self.default_pos_robot = self.default_pos_policy[self.policy_to_robot]
        self.kp_robot = self.kp_policy[self.policy_to_robot]
        self.kd_robot = self.kd_policy[self.policy_to_robot]
        self.torque_limits_robot = self.torque_limits_policy[self.policy_to_robot]
        self.armature_robot = self.armature_policy[self.policy_to_robot]

    def reset(self):
        self.obs_history.fill(0.0)
        self.last_actions_policy.fill(0.0)
        self.last_aux = {}
        self._initialized = False

    def build_obs(
        self,
        base_ang_vel: np.ndarray,
        projected_gravity: np.ndarray,
        commands: np.ndarray,
        dof_pos_robot: np.ndarray,
        dof_vel_robot: np.ndarray,
        base_lin_vel: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Assemble single-frame observation strictly according to JSON observation.terms."""
        q_pol = np.asarray(dof_pos_robot, dtype=np.float32)[self.robot_to_policy]
        dq_pol = np.asarray(dof_vel_robot, dtype=np.float32)[self.robot_to_policy]

        sources = {
            "base_ang_vel": np.asarray(base_ang_vel, dtype=np.float32),
            "projected_gravity": np.asarray(projected_gravity, dtype=np.float32),
            "commands": np.asarray(commands, dtype=np.float32),
            "dof_pos_rel": q_pol - self.default_pos_policy,
            "dof_pos_offset": q_pol - self.default_pos_policy,
            "dof_pos": q_pol,
            "dof_vel": dq_pol,
            "last_actions": self.last_actions_policy,
            "actions": self.last_actions_policy,
        }
        if base_lin_vel is not None:
            sources["base_lin_vel"] = np.asarray(base_lin_vel, dtype=np.float32)

        parts = []
        for term in self.obs_terms:
            tname = term["name"]
            tdim = int(term["dim"])
            if tname not in sources:
                raise KeyError(f"Unsupported observation term in JSON: {tname!r}")
            vec = sources[tname]
            if vec.shape != (tdim,):
                raise ValueError(f"Obs term {tname!r}: expected dim {tdim}, got {vec.shape}")
            scale = term.get("scale", 1.0)
            if isinstance(scale, (list, tuple)):
                vec = vec * np.asarray(scale, dtype=np.float32)
            else:
                vec = vec * float(scale)
            parts.append(vec.astype(np.float32))

        obs = np.concatenate(parts, axis=0)
        return np.clip(obs, self.obs_clip[0], self.obs_clip[1]).astype(np.float32)

    def _push_history(self, obs: np.ndarray) -> np.ndarray:
        if not self._initialized:
            if self.history_init == "repeat_first":
                self.obs_history[:] = obs[None, :]
            else:
                self.obs_history.fill(0.0)
                if self.history_order == "oldest_first":
                    self.obs_history[-1] = obs
                else:
                    self.obs_history[0] = obs
            self._initialized = True
        else:
            if self.history_order == "oldest_first":
                self.obs_history[:-1] = self.obs_history[1:]
                self.obs_history[-1] = obs
            else:
                self.obs_history[1:] = self.obs_history[:-1]
                self.obs_history[0] = obs
        return self.obs_history.reshape(1, self.history_len * self.obs_dim)

    def step(
        self,
        base_ang_vel: np.ndarray,
        projected_gravity: np.ndarray,
        commands: np.ndarray,
        dof_pos_robot: np.ndarray,
        dof_vel_robot: np.ndarray,
        base_lin_vel: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Run one policy step.

        Returns:
            q_target_robot: target joint angles [num_joints] in robot joint order
            actions_policy: raw clipped policy actions [num_joints] in policy order
            aux: dict of optional auxiliary ONNX outputs (e.g. {"est_vel": np.ndarray(3,)})
        """
        obs = self.build_obs(
            base_ang_vel=base_ang_vel,
            projected_gravity=projected_gravity,
            commands=commands,
            dof_pos_robot=dof_pos_robot,
            dof_vel_robot=dof_vel_robot,
            base_lin_vel=base_lin_vel,
        )
        net_in = self._push_history(obs)

        t0 = time.perf_counter()
        outputs = self.session.run(self._fetch_names, {self.input_name: net_in})
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0

        actions = np.asarray(outputs[0], dtype=np.float32).reshape(self.num_joints)
        actions = np.clip(actions, self.action_clip[0], self.action_clip[1])
        self.last_actions_policy = actions.copy()

        aux: Dict[str, np.ndarray] = {}
        for name, val in zip(self.aux_output_names, outputs[1:]):
            aux[name] = np.asarray(val, dtype=np.float32).reshape(-1)
        self.last_aux = aux

        q_target_policy = self.default_pos_policy + self.action_scale_policy * actions
        q_target_robot = q_target_policy[self.policy_to_robot]
        return q_target_robot, actions, aux

    def compute_pd_torques(
        self,
        q_robot: np.ndarray,
        dq_robot: np.ndarray,
        q_target_robot: np.ndarray,
    ) -> np.ndarray:
        """Compute joint PD torques in robot order with torque_limits clipping."""
        tau = self.kp_robot * (q_target_robot - q_robot) - self.kd_robot * dq_robot
        return np.clip(tau, -self.torque_limits_robot, self.torque_limits_robot).astype(np.float64)
