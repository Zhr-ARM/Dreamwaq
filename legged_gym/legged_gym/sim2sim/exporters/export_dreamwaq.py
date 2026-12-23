#!/usr/bin/env python3
"""Export a DreamWaQ checkpoint (model_*.pt + env_cfg.yaml + train_cfg.yaml)
into a self-contained deterministic ONNX model + universal policy_config.json.

Run from the repository root with a trusted training run:
    python legged_gym/legged_gym/sim2sim/exporters/export_dreamwaq.py \
        --log_dir legged_gym/logs/cdut_dog/<run>
"""

import argparse
import glob
import hashlib
import inspect
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import yaml


LEGGED_GYM_ROOT_DIR = Path(__file__).resolve().parents[3]
# Checkpoints store rsl_rl.utils.rms.RunningMeanStd objects from this checkout.
sys.path.insert(0, str(LEGGED_GYM_ROOT_DIR.parent / "rsl_rl"))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_latest_checkpoint(log_dir: str) -> str:
    pts = glob.glob(os.path.join(log_dir, "model_*.pt"))
    if not pts:
        raise FileNotFoundError(f"No model_*.pt found in {log_dir}")

    def iter_num(p: str) -> int:
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(p))
        return int(m.group(1)) if m else -1

    pts.sort(key=iter_num)
    return pts[-1]


def parse_urdf_joints(urdf_path: str):
    """Extract ordered actuated revolute/continuous joints and their limits from URDF."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    joints = []
    for j in root.findall("joint"):
        jtype = j.attrib.get("type", "")
        if jtype not in ("revolute", "continuous", "prismatic"):
            continue
        if j.find("mimic") is not None:
            continue
        name = j.attrib["name"]
        lim = j.find("limit")
        lower = float(lim.attrib["lower"]) if (lim is not None and "lower" in lim.attrib) else -3.14159
        upper = float(lim.attrib["upper"]) if (lim is not None and "upper" in lim.attrib) else 3.14159
        effort = float(lim.attrib["effort"]) if (lim is not None and "effort" in lim.attrib) else 100.0
        velocity = float(lim.attrib["velocity"]) if (lim is not None and "velocity" in lim.attrib) else 30.0
        joints.append(
            {
                "name": name,
                "lower": lower,
                "upper": upper,
                "effort": effort,
                "velocity": velocity,
            }
        )
    return joints


def match_joint_param(param, joint_names, default_val=0.0):
    """Match either a scalar or a substring-keyed dict (legged_gym convention) to each joint."""
    if isinstance(param, (int, float)):
        return [float(param) for _ in joint_names]
    if isinstance(param, (list, tuple)):
        assert len(param) == len(joint_names), f"Length mismatch: {len(param)} vs {len(joint_names)}"
        return [float(x) for x in param]
    if isinstance(param, dict):
        out = []
        for jn in joint_names:
            matched = None
            for k, v in param.items():
                if k in jn:
                    matched = float(v)
            if matched is None:
                matched = float(default_val)
            out.append(matched)
        return out
    return [float(default_val) for _ in joint_names]


def get_activation(name: str) -> nn.Module:
    name = (name or "elu").lower()
    table = {
        "elu": nn.ELU,
        "relu": nn.ReLU,
        "selu": nn.SELU,
        "lrelu": nn.LeakyReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }
    if name not in table:
        raise ValueError(f"Unsupported activation: {name}")
    return table[name]()


def build_sequential_from_state_dict(state_dict: dict, prefix: str, activation_name: str) -> nn.Sequential:
    """Reconstruct an nn.Sequential(Linear, Act, Linear, ...) matching keys like `prefix.0.weight`."""
    layer_indices = sorted(
        {
            int(k[len(prefix) :].split(".")[0])
            for k in state_dict.keys()
            if k.startswith(prefix) and k.endswith(".weight")
        }
    )
    if not layer_indices:
        raise KeyError(f"No linear layers found with prefix {prefix!r}")
    max_idx = layer_indices[-1]
    modules = []
    for idx in range(max_idx + 1):
        w_key = f"{prefix}{idx}.weight"
        b_key = f"{prefix}{idx}.bias"
        if w_key in state_dict:
            w = state_dict[w_key]
            lin = nn.Linear(w.shape[1], w.shape[0], bias=(b_key in state_dict))
            lin.weight.data.copy_(w.detach().cpu().float())
            if b_key in state_dict:
                lin.bias.data.copy_(state_dict[b_key].detach().cpu().float())
            modules.append(lin)
        else:
            modules.append(get_activation(activation_name))
    return nn.Sequential(*modules)


class DreamWaQDeployModule(nn.Module):
    """Single deterministic end-to-end DreamWaQ inference module:
      obs_history [B, H * obs_dim] (oldest_first)
        -> obs_rms normalization (baked in)
        -> CENet encoder -> (est_vel_norm [B, 3], mu [B, num_context])
        -> Actor([obs_curr_norm, est_vel_norm, mu]) -> actions [B, num_actions]
        -> also outputs physical est_vel [B, 3] (unnormalized by true_vel_rms) for telemetry.
    """

    def __init__(
        self,
        encoder: nn.Module,
        actor: nn.Module,
        obs_dim: int,
        history_len: int,
        num_estvel: int,
        num_context: int,
        obs_mean=None,
        obs_var=None,
        vel_mean=None,
        vel_var=None,
        l2_norm_context: bool = False,
        est_vel_clip=None,
        lin_vel_scale: float = 1.0,
    ):
        super().__init__()
        self.encoder = encoder
        self.actor = actor
        self.obs_dim = int(obs_dim)
        self.history_len = int(history_len)
        self.num_estvel = int(num_estvel)
        self.num_context = int(num_context)
        self.l2_norm_context = bool(l2_norm_context)
        self.est_vel_clip = float(est_vel_clip) if est_vel_clip is not None else None
        self.lin_vel_scale = float(lin_vel_scale) if float(lin_vel_scale) != 0.0 else 1.0

        self.use_obs_rms = obs_mean is not None and obs_var is not None
        if self.use_obs_rms:
            self.register_buffer("obs_mean", obs_mean.detach().cpu().float().view(1, 1, self.obs_dim))
            self.register_buffer("obs_inv_std", torch.rsqrt(obs_var.detach().cpu().float().view(1, 1, self.obs_dim) + 1e-8))

        self.use_vel_rms = vel_mean is not None and vel_var is not None
        if self.use_vel_rms:
            self.register_buffer("vel_mean", vel_mean.detach().cpu().float().view(1, self.num_estvel))
            self.register_buffer("vel_std", torch.sqrt(vel_var.detach().cpu().float().view(1, self.num_estvel) + 1e-8))

    def forward(self, obs_history: torch.Tensor):
        batch = obs_history.shape[0]
        hist_3d = obs_history.view(batch, self.history_len, self.obs_dim)
        if self.use_obs_rms:
            hist_3d = (hist_3d - self.obs_mean) * self.obs_inv_std

        obs_curr_norm = hist_3d[:, -1, :]  # oldest_first -> newest frame is last
        hist_flat = hist_3d.reshape(batch, self.history_len * self.obs_dim)

        h = self.encoder(hist_flat)
        est_vel_norm = h[:, : self.num_estvel]
        if self.est_vel_clip is not None and self.est_vel_clip > 0.0:
            est_vel_norm = torch.clamp(est_vel_norm, -self.est_vel_clip, self.est_vel_clip)

        mu = h[:, self.num_estvel : self.num_estvel + self.num_context]
        if self.l2_norm_context:
            mu = mu / torch.clamp(torch.norm(mu, p=2, dim=-1, keepdim=True), min=1e-6)

        actor_in = torch.cat([obs_curr_norm, est_vel_norm, mu], dim=-1)
        actions = self.actor(actor_in)

        if self.use_vel_rms:
            est_vel_phys = est_vel_norm * self.vel_std + self.vel_mean
        else:
            est_vel_phys = est_vel_norm / self.lin_vel_scale
        return actions, est_vel_phys


def main():
    parser = argparse.ArgumentParser(description="Export DreamWaQ checkpoint to ONNX + universal policy_config.json")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model_XXXX.pt")
    parser.add_argument("--log_dir", type=str, default=None, help="Run directory containing model_*.pt and env_cfg.yaml")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for policy.onnx + policy_config.json")
    parser.add_argument("--urdf", type=str, default=None, help="Override URDF path (auto-detected from env_cfg.yaml)")
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset version (default: 13)")
    args = parser.parse_args()

    if args.checkpoint is None and args.log_dir is None:
        parser.error("Provide either --checkpoint or --log_dir")

    if args.checkpoint is not None:
        ckpt_path = os.path.abspath(args.checkpoint)
        log_dir = args.log_dir or os.path.dirname(ckpt_path)
    else:
        log_dir = os.path.abspath(args.log_dir)
        ckpt_path = find_latest_checkpoint(log_dir)

    env_cfg_path = os.path.join(log_dir, "env_cfg.yaml")
    train_cfg_path = os.path.join(log_dir, "train_cfg.yaml")
    if not os.path.isfile(env_cfg_path):
        raise FileNotFoundError(f"Missing env_cfg.yaml in {log_dir}")
    if not os.path.isfile(train_cfg_path):
        raise FileNotFoundError(f"Missing train_cfg.yaml in {log_dir}")

    print(f"[Export] Loading checkpoint: {ckpt_path}")
    with open(env_cfg_path, "r") as f:
        env_cfg = yaml.unsafe_load(f)
    with open(train_cfg_path, "r") as f:
        train_cfg = yaml.unsafe_load(f)

    if hasattr(torch.serialization, "safe_globals"):
        from rsl_rl.utils.rms import RunningMeanStd

        with torch.serialization.safe_globals([RunningMeanStd, set]):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    iter_idx = int(ckpt.get("iter", 0))
    if iter_idx == 0:
        m_iter = re.search(r"model_(\d+)\.pt$", os.path.basename(ckpt_path))
        if m_iter:
            iter_idx = int(m_iter.group(1))

    # Resolve URDF & extract exact joint order + limits
    urdf_path = args.urdf or env_cfg["asset"]["file"].format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
    urdf_joints = parse_urdf_joints(urdf_path)
    joint_names = [j["name"] for j in urdf_joints]
    num_actions = int(env_cfg["env"]["num_actions"])
    assert len(joint_names) == num_actions, f"URDF joints ({len(joint_names)}) != num_actions ({num_actions})"

    obs_dim = int(env_cfg["env"]["num_observations"])
    history_len = int(env_cfg["env"].get("len_obs_history", 5))
    num_estvel = int(env_cfg["env"].get("num_estvel", 3))
    num_context = int(env_cfg["env"].get("num_context", 16))
    activation_name = train_cfg.get("policy", {}).get("activation", "elu")

    encoder = build_sequential_from_state_dict(ckpt["cenet_state_dict"], "encoder.", "elu")
    actor = build_sequential_from_state_dict(ckpt["model_state_dict"], "actor.", activation_name)

    rms = ckpt.get("rms") or {}
    obs_rms = rms.get("obs_rms") if train_cfg.get("runner", {}).get("obs_rms", False) else None
    vel_rms = rms.get("true_vel_rms") if train_cfg.get("runner", {}).get("true_vel_rms", False) else None
    vae_cfg = train_cfg.get("vae", {}) or {}
    l2_norm_context = bool(vae_cfg.get("l2_norm_context", False))
    est_vel_clip = vae_cfg.get("est_vel_clip", None)
    fixed_norm_flag = bool(env_cfg.get("normalization", {}).get("fixed_norm", False))
    lin_vel_scale = (
        float(env_cfg.get("normalization", {}).get("obs_scales", {}).get("lin_vel", 2.0))
        if fixed_norm_flag
        else 1.0
    )

    deploy_mod = DreamWaQDeployModule(
        encoder=encoder,
        actor=actor,
        obs_dim=obs_dim,
        history_len=history_len,
        num_estvel=num_estvel,
        num_context=num_context,
        obs_mean=getattr(obs_rms, "mean", None) if obs_rms is not None else None,
        obs_var=getattr(obs_rms, "var", None) if obs_rms is not None else None,
        vel_mean=getattr(vel_rms, "mean", None) if vel_rms is not None else None,
        vel_var=getattr(vel_rms, "var", None) if vel_rms is not None else None,
        l2_norm_context=l2_norm_context,
        est_vel_clip=est_vel_clip,
        lin_vel_scale=lin_vel_scale,
    ).eval()

    # Determine output dir
    if args.out_dir:
        out_dir = os.path.abspath(args.out_dir)
    else:
        run_tag = os.path.basename(log_dir.rstrip("/")).rstrip("_")
        base_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exported_models")
        out_dir = os.path.join(base_out, f"{run_tag}_iter{iter_idx}")
    os.makedirs(out_dir, exist_ok=True)

    onnx_path = os.path.join(out_dir, "policy.onnx")
    dummy_in = torch.zeros(1, history_len * obs_dim, dtype=torch.float32)

    # Keep opset 13 and the original dynamic batch axis across PyTorch versions.
    export_opts = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    with torch.no_grad():
        torch.onnx.export(
            deploy_mod,
            dummy_in,
            onnx_path,
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["obs_history"],
            output_names=["actions", "est_vel"],
            dynamic_axes={
                "obs_history": {0: "batch"},
                "actions": {0: "batch"},
                "est_vel": {0: "batch"},
            },
            **export_opts,
        )

    # Numerical parity verification: PyTorch vs ONNX Runtime
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    max_act_err = 0.0
    max_vel_err = 0.0
    for _ in range(10):
        x_np = rng.standard_normal((1, history_len * obs_dim)).astype(np.float32)
        with torch.no_grad():
            t_act, t_vel = deploy_mod(torch.from_numpy(x_np))
        o_act, o_vel = sess.run(["actions", "est_vel"], {"obs_history": x_np})
        max_act_err = max(max_act_err, float(np.max(np.abs(t_act.numpy() - o_act))))
        max_vel_err = max(max_vel_err, float(np.max(np.abs(t_vel.numpy() - o_vel))))
    print(f"[Verify] PyTorch vs ONNX max abs diff: actions={max_act_err:.2e}, est_vel={max_vel_err:.2e}")
    assert max_act_err < 1e-4 and max_vel_err < 1e-4, "ONNX numerical mismatch!"

    # Build universal policy_config.json
    fixed_norm = bool(env_cfg.get("normalization", {}).get("fixed_norm", False))
    obs_scales = env_cfg.get("normalization", {}).get("obs_scales", {})
    if fixed_norm:
        ang_s = float(obs_scales.get("ang_vel", 0.25))
        lin_s = float(obs_scales.get("lin_vel", 2.0))
        pos_s = float(obs_scales.get("dof_pos", 1.0))
        vel_s = float(obs_scales.get("dof_vel", 0.05))
        cmd_s = [lin_s, lin_s, ang_s]
    else:
        ang_s = 1.0
        pos_s = 1.0
        vel_s = 1.0
        cmd_s = [1.0, 1.0, 1.0]

    default_angles_map = env_cfg["init_state"]["default_joint_angles"]
    default_pos = [float(default_angles_map[jn]) for jn in joint_names]
    action_scale = match_joint_param(env_cfg["control"]["action_scale"], joint_names, 0.25)
    kp = match_joint_param(env_cfg["control"]["stiffness"], joint_names, 30.0)
    kd = match_joint_param(env_cfg["control"]["damping"], joint_names, 1.0)
    armature = match_joint_param(env_cfg["asset"].get("armature", 0.0), joint_names, 0.0)
    torque_limits = [float(j["effort"]) for j in urdf_joints]
    dof_pos_limits = [[float(j["lower"]), float(j["upper"])] for j in urdf_joints]
    dof_vel_limits = [float(j["velocity"]) for j in urdf_joints]

    sim_dt_train = float(env_cfg["sim"]["dt"])
    decimation_train = int(env_cfg["control"]["decimation"])
    control_dt = sim_dt_train * decimation_train
    obs_clip = float(env_cfg.get("normalization", {}).get("clip_observations", 100.0))
    act_clip = float(env_cfg.get("normalization", {}).get("clip_actions", 100.0))
    cmd_ranges = env_cfg.get("commands", {}).get("ranges", {})

    config = {
        "schema_version": "1.0",
        "meta": {
            "name": f"{env_cfg.get('asset', {}).get('name', 'robot')}_dreamwaq_iter{iter_idx}",
            "algorithm": "dreamwaq",
            "source_checkpoint": "/".join(Path(ckpt_path).parts[-2:]),
            "iteration": iter_idx,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "onnx_file": "policy.onnx",
            "onnx_sha256": sha256_file(onnx_path),
            "fixed_norm": fixed_norm,
            "baked_obs_rms": deploy_mod.use_obs_rms,
            "baked_true_vel_rms": deploy_mod.use_vel_rms,
            "l2_norm_context": l2_norm_context,
            "est_vel_clip": est_vel_clip,
        },
        "onnx_io": {
            "input_name": "obs_history",
            "output_name": "actions",
            "aux_outputs": ["est_vel"],
        },
        "control": {
            "control_dt": control_dt,
            "train_sim_dt": sim_dt_train,
            "sim_dt": 0.002,
            "action_clip": [-act_clip, act_clip],
            "init_base_pos": [float(x) for x in env_cfg["init_state"]["pos"]],
        },
        "joints": {
            "names": joint_names,
            "default_pos": default_pos,
            "action_scale": action_scale,
            "kp": kp,
            "kd": kd,
            "torque_limits": torque_limits,
            "dof_pos_limits": dof_pos_limits,
            "dof_vel_limits": dof_vel_limits,
            "armature": armature,
        },
        "observation": {
            "obs_dim": obs_dim,
            "history_len": history_len,
            "history_order": "oldest_first",
            "history_init": "repeat_first",
            "obs_clip": [-obs_clip, obs_clip],
            "terms": [
                {"name": "base_ang_vel", "dim": 3, "scale": [ang_s, ang_s, ang_s]},
                {"name": "projected_gravity", "dim": 3, "scale": [1.0, 1.0, 1.0]},
                {"name": "commands", "dim": 3, "scale": cmd_s},
                {"name": "dof_pos_rel", "dim": num_actions, "scale": pos_s},
                {"name": "dof_vel", "dim": num_actions, "scale": vel_s},
                {"name": "last_actions", "dim": num_actions, "scale": 1.0},
            ],
        },
        "commands": {
            "lin_vel_x": [float(x) for x in cmd_ranges.get("lin_vel_x", [-1.0, 1.0])],
            "lin_vel_y": [float(x) for x in cmd_ranges.get("lin_vel_y", [-1.0, 1.0])],
            "ang_vel_yaw": [float(x) for x in cmd_ranges.get("ang_vel_yaw", [-1.0, 1.0])],
        },
    }

    cfg_out_path = os.path.join(out_dir, "policy_config.json")
    with open(cfg_out_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"[Export] Done! Output directory: {out_dir}")
    print(f"         - {onnx_path} ({os.path.getsize(onnx_path) / 1024:.1f} KB)")
    print(f"         - {cfg_out_path}")


if __name__ == "__main__":
    main()
