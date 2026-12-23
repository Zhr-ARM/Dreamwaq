#!/usr/bin/env python3
"""Comprehensive Gait, Posture & Severe Domain-Randomization Stress Test Suite
for Universal ONNX + policy_config.json Quadruped Policies in MuJoCo.

Usage from the sim2sim directory:
  python eval_stress_test.py --model exported_models/<model>
"""

import argparse
import collections
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

from runtime.policy_runner import UniversalPolicyRunner
from sim2sim_viser import MuJoCoSimContext, _quat_wxyz_to_rpy, quat_rotate_inverse_wxyz


FOOT_NAMES = ["fl_foot_link", "fr_foot_link", "rl_foot_link", "rr_foot_link"]
LEG_SHORT = ["FL", "FR", "RL", "RR"]


def get_foot_geom_groups(model: mujoco.MjModel) -> Dict[str, List[int]]:
    groups = {fn: [] for fn in FOOT_NAMES}
    for gid in range(model.ngeom):
        if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
            continue
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
        if bname in groups:
            groups[bname].append(gid)
    return groups


def get_foot_body_ids(model: mujoco.MjModel) -> List[int]:
    return [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, fn) for fn in FOOT_NAMES]


def compute_foot_contacts_and_clearance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_geoms: Dict[str, List[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (in_contact[4], clearance_m[4], foot_world_xy[4, 2])."""
    geom_to_leg = {}
    for idx, fn in enumerate(FOOT_NAMES):
        for gid in foot_geoms[fn]:
            geom_to_leg[gid] = idx

    in_contact = np.zeros(4, dtype=bool)
    for ci in range(data.ncon):
        c = data.contact[ci]
        l1 = geom_to_leg.get(int(c.geom1), -1)
        l2 = geom_to_leg.get(int(c.geom2), -1)
        if l1 >= 0:
            in_contact[l1] = True
        if l2 >= 0:
            in_contact[l2] = True

    clearance = np.zeros(4, dtype=np.float64)
    foot_xy = np.zeros((4, 2), dtype=np.float64)
    for idx, fn in enumerate(FOOT_NAMES):
        gids = foot_geoms[fn]
        min_z = min(float(data.geom_xpos[g, 2] - model.geom_size[g, 0]) for g in gids)
        clearance[idx] = max(0.0, min_z)
        # Main contact sphere XY
        foot_xy[idx] = data.geom_xpos[gids[0], :2]
    return in_contact, clearance, foot_xy


def perturb_and_run_episode(
    scene_xml: str,
    model_dir: str,
    cmd_fn,
    duration_s: float = 6.0,
    *,
    added_base_mass: float = 0.0,
    com_shift_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    friction: Optional[float] = None,
    motor_strength: float = 1.0,
    leg_strength_mult: Optional[Tuple[float, float, float, float]] = None,
    kp_scale: float = 1.0,
    kd_scale: float = 1.0,
    obs_delay_steps: int = 0,
    act_delay_steps: int = 0,
    ang_vel_noise_std: float = 0.0,
    grav_noise_std: float = 0.0,
    imu_tilt_bias_deg: Tuple[float, float] = (0.0, 0.0),
    dof_pos_noise_std: float = 0.0,
    dof_vel_noise_std: float = 0.0,
    dof_pos_bias_std: float = 0.0,
    pushes: Optional[List[Tuple[float, Tuple[float, float]]]] = None,
    seed: int = 42,
    record_gait: bool = False,
    hardware: bool = True,
) -> Dict:
    rng = np.random.default_rng(seed)
    ctx = MuJoCoSimContext(scene_xml, model_dir, hardware=hardware)
    m, d = ctx.model, ctx.data
    foot_geoms = get_foot_geom_groups(m)
    foot_bids = get_foot_body_ids(m)

    # Apply physical DR
    if added_base_mass != 0.0:
        m.body_mass[1] = max(0.5, float(m.body_mass[1]) + added_base_mass)
    if any(x != 0.0 for x in com_shift_xyz):
        m.body_ipos[1] = m.body_ipos[1] + np.array(com_shift_xyz, dtype=np.float64)
    if friction is not None:
        # Must set BOTH world/terrain AND foot geoms because MuJoCo combines via max()
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] == 0 or any(gid in gs for gs in foot_geoms.values()):
                m.geom_friction[gid, 0] = friction
                m.geom_friction[gid, 1] = min(0.005, friction * 0.05)

    ctx.runner.kp_robot *= kp_scale
    ctx.runner.kd_robot *= kd_scale
    tau_lim = ctx.runner.torque_limits_robot.copy()
    joint_strength = np.full(len(ctx.ctrl_ids), motor_strength, dtype=np.float64)
    if leg_strength_mult is not None:
        for leg_i, mult in enumerate(leg_strength_mult):
            joint_strength[leg_i * 3 : leg_i * 3 + 3] *= mult

    dof_bias = rng.normal(0.0, dof_pos_bias_std, size=len(ctx.ctrl_ids)) if dof_pos_bias_std > 0 else np.zeros(len(ctx.ctrl_ids))
    # IMU static tilt bias rotation matrix
    br, bp_deg = imu_tilt_bias_deg
    rr, pp = math.radians(br), math.radians(bp_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(rr), -math.sin(rr)], [0, math.sin(rr), math.cos(rr)]])
    Ry = np.array([[math.cos(pp), 0, math.sin(pp)], [0, 1, 0], [-math.sin(pp), 0, math.cos(pp)]])
    R_imu_bias = Ry @ Rx

    mujoco.mj_forward(m, d)
    total_mass = float(m.body_mass[1:].sum())

    n_ctrl_steps = int(round(duration_s / ctx.runner.control_dt))
    obs_queue = collections.deque(maxlen=max(1, obs_delay_steps + 1))
    act_queue = collections.deque(maxlen=max(1, act_delay_steps + 1))

    push_idx = 0
    pushes = sorted(pushes or [], key=lambda x: x[0])

    # Logs
    fallen = False
    fall_time = None
    vxs, vys, wzs, zs, rolls, pitches = [], [], [], [], [], []
    est_errs, tau_pcts, vel_pcts, powers = [], [], [], []
    cmd_vxs, cmd_vys, cmd_wzs = [], [], []
    qs_all, qdots_all = [], []
    contacts_hist, clear_hist, foot_xy_hist, foot_vel_hist = [], [], [], []

    dof_vel_lim = np.asarray(ctx.runner.cfg["joints"].get("dof_vel_limits", [24.0] * 12),
                             dtype=np.float64)[ctx.runner.policy_to_robot]

    for step in range(n_ctrl_steps):
        t = step * ctx.runner.control_dt
        # Trigger scheduled pushes
        while push_idx < len(pushes) and t >= pushes[push_idx][0]:
            _, (pvx, pvy) = pushes[push_idx]
            d.qvel[0] += pvx
            d.qvel[1] += pvy
            push_idx += 1

        ang_vel, proj_grav, q, qd = ctx.read_sensors()

        # Noisy sensor measurements
        ang_vel_m = ang_vel + (rng.normal(0.0, ang_vel_noise_std, size=3) if ang_vel_noise_std > 0 else 0.0)
        proj_grav_m = R_imu_bias @ proj_grav
        if grav_noise_std > 0:
            proj_grav_m = proj_grav_m + rng.normal(0.0, grav_noise_std, size=3)
            proj_grav_m /= max(np.linalg.norm(proj_grav_m), 1e-6)
        q_m = q + dof_bias + (rng.normal(0.0, dof_pos_noise_std, size=len(ctx.ctrl_ids)) if dof_pos_noise_std > 0 else 0.0)
        qd_m = qd + (rng.normal(0.0, dof_vel_noise_std, size=len(ctx.ctrl_ids)) if dof_vel_noise_std > 0 else 0.0)

        cmd = np.asarray(cmd_fn(t), dtype=np.float32)
        obs_pkg = (ang_vel_m, proj_grav_m, cmd, q_m, qd_m)
        obs_queue.append(obs_pkg)
        use_obs = obs_queue[0] if len(obs_queue) > obs_delay_steps else obs_queue[0]

        q_des_new, _, aux = ctx.runner.step(
            base_ang_vel=use_obs[0],
            projected_gravity=use_obs[1],
            commands=use_obs[2],
            dof_pos_robot=use_obs[3],
            dof_vel_robot=use_obs[4],
        )
        act_queue.append(q_des_new)
        q_des = act_queue[0] if len(act_queue) > act_delay_steps else act_queue[0]

        max_tau_pct_step = 0.0
        max_vel_pct_step = 0.0
        step_power = 0.0

        for substep in range(ctx.decimation):
            tau, qd_now = ctx.step_joints(q_des, substep, joint_strength)
            max_tau_pct_step = max(max_tau_pct_step, float(np.max(np.abs(tau) / (tau_lim + 1e-6))) * 100.0)
            max_vel_pct_step = max(max_vel_pct_step, float(np.max(np.abs(qd_now) / (dof_vel_lim + 1e-6))) * 100.0)
            step_power += float(np.sum(np.abs(tau * qd_now))) / ctx.decimation

        base_pos, base_quat, lin_vel, ang_vel, proj_grav = ctx.get_base_state()
        roll, pitch, _ = _quat_wxyz_to_rpy(base_quat)

        # Check fall: base too low, flipped, or base/thigh/calf non-foot crash
        if not fallen and (base_pos[2] < 0.14 or proj_grav[2] > -0.35 or abs(roll) > 1.1 or abs(pitch) > 1.1):
            fallen = True
            fall_time = t

        vxs.append(lin_vel[0]); vys.append(lin_vel[1]); wzs.append(ang_vel[2])
        cmd_vxs.append(cmd[0]); cmd_vys.append(cmd[1]); cmd_wzs.append(cmd[2])
        zs.append(base_pos[2]); rolls.append(math.degrees(roll)); pitches.append(math.degrees(pitch))
        tau_pcts.append(max_tau_pct_step); vel_pcts.append(max_vel_pct_step); powers.append(step_power)
        if "est_vel" in aux:
            est_errs.append(float(np.linalg.norm(aux["est_vel"][:3] - lin_vel)))

        if record_gait:
            q_now = np.array([d.qpos[a] for a in ctx.qpos_adr], dtype=np.float64)
            qd_now = np.array([d.qvel[a] for a in ctx.qvel_adr], dtype=np.float64)
            qs_all.append(q_now); qdots_all.append(qd_now)
            c_leg, clr, fxy = compute_foot_contacts_and_clearance(m, d, foot_geoms)
            contacts_hist.append(c_leg); clear_hist.append(clr); foot_xy_hist.append(fxy)
            # World linear velocity of each foot body
            fvel = np.zeros(4, dtype=np.float64)
            for li, bid in enumerate(foot_bids):
                jacp = np.zeros((3, m.nv))
                mujoco.mj_jacBody(m, d, jacp, None, bid)
                vel3 = jacp @ d.qvel
                fvel[li] = math.hypot(vel3[0], vel3[1])
            foot_vel_hist.append(fvel)

        if fallen and not record_gait:
            break

    s0 = max(1, len(vxs) // 3)  # steady-state window (last 2/3)
    mean_v = float(np.mean(np.hypot(vxs[s0:], vys[s0:])))
    mean_power = float(np.mean(powers[s0:]))
    cot = mean_power / (total_mass * 9.81 * max(mean_v, 0.05)) if mean_v > 0.1 else float("nan")
    vel_track_err = float(np.mean(np.hypot(np.array(vxs[s0:]) - np.array(cmd_vxs[s0:]), np.array(vys[s0:]) - np.array(cmd_vys[s0:]))))

    res = {
        "mass_kg": total_mass,
        "survived": not fallen,
        "fall_time": fall_time,
        "sim_s": len(vxs) * ctx.runner.control_dt,
        "vx_mean": float(np.mean(vxs[s0:])),
        "vy_mean": float(np.mean(vys[s0:])),
        "wz_mean": float(np.mean(wzs[s0:])),
        "vel_err": vel_track_err,
        "z_mean": float(np.mean(zs[s0:])),
        "z_std": float(np.std(zs[s0:])),
        "z_ptp": float(np.max(zs[s0:]) - np.min(zs[s0:])),
        "roll_mean": float(np.mean(rolls[s0:])),
        "roll_std": float(np.std(rolls[s0:])),
        "roll_max": float(np.max(np.abs(rolls[s0:]))),
        "pitch_mean": float(np.mean(pitches[s0:])),
        "pitch_std": float(np.std(pitches[s0:])),
        "pitch_max": float(np.max(np.abs(pitches[s0:]))),
        "est_err": float(np.mean(est_errs[s0:])) if est_errs else 0.0,
        "tau_mean_pct": float(np.mean(tau_pcts[s0:])),
        "tau_max_pct": float(np.max(tau_pcts)),
        "vel_max_pct": float(np.max(vel_pcts[s0:])),
        "power_w": mean_power,
        "cot": cot,
    }

    if record_gait and len(contacts_hist) > 20:
        C = np.array(contacts_hist[s0:], dtype=bool)       # (T, 4)
        CLR = np.array(clear_hist[s0:], dtype=np.float64)  # (T, 4)
        FXY = np.array(foot_xy_hist[s0:], dtype=np.float64)  # (T, 4, 2)
        FVEL = np.array(foot_vel_hist[s0:], dtype=np.float64)  # (T, 4)
        Q = np.array(qs_all[s0:], dtype=np.float64)
        QD = np.array(qdots_all[s0:], dtype=np.float64)

        leg_stats = {}
        for li, lname in enumerate(LEG_SHORT):
            c = C[:, li]
            clr = CLR[:, li]
            fxy = FXY[:, li]
            fvel = FVEL[:, li]
            # Find touchdown (False -> True) and liftoff (True -> False) indices
            td = np.where((~c[:-1]) & c[1:])[0] + 1
            lo = np.where(c[:-1] & (~c[1:]))[0] + 1
            # Swing peaks (between liftoff and next touchdown)
            apexes, air_times = [], []
            for l_idx in lo:
                next_tds = td[td > l_idx]
                if len(next_tds) > 0:
                    t_idx = next_tds[0]
                    if t_idx - l_idx >= 2:
                        apexes.append(float(np.max(clr[l_idx:t_idx])))
                        air_times.append((t_idx - l_idx) * ctx.runner.control_dt)
            # Stride length & cycle period (between consecutive touchdowns)
            strides, periods = [], []
            for k in range(len(td) - 1):
                dt_c = (td[k + 1] - td[k]) * ctx.runner.control_dt
                if 0.15 <= dt_c <= 2.0:
                    periods.append(dt_c)
                    strides.append(float(np.linalg.norm(fxy[td[k + 1]] - fxy[td[k]])))
            slip = float(np.mean(fvel[c])) if np.any(c) else 0.0
            leg_stats[lname] = {
                "duty": float(np.mean(c)),
                "apex_mean": float(np.mean(apexes)) if apexes else 0.0,
                "apex_max": float(np.max(apexes)) if apexes else 0.0,
                "air_s": float(np.mean(air_times)) if air_times else 0.0,
                "stride_m": float(np.mean(strides)) if strides else 0.0,
                "period_s": float(np.mean(periods)) if periods else 0.0,
                "freq_hz": (1.0 / float(np.mean(periods))) if periods else 0.0,
                "n_steps": len(apexes),
                "slip_mps": slip,
            }

        # Trot coordination: diagonal pairs (FL==RR and FR==RL), contralateral anti-phase (FL!=FR)
        diag_sync = 0.5 * (float(np.mean(C[:, 0] == C[:, 3])) + float(np.mean(C[:, 1] == C[:, 2])))
        lr_antiphase = 0.5 * (float(np.mean(C[:, 0] != C[:, 1])) + float(np.mean(C[:, 2] != C[:, 3])))
        n_feet_down = np.sum(C, axis=1)
        res["gait"] = {
            "legs": leg_stats,
            "diag_sync": diag_sync,
            "lr_antiphase": lr_antiphase,
            "pct_4feet": float(np.mean(n_feet_down == 4)) * 100.0,
            "pct_3feet": float(np.mean(n_feet_down == 3)) * 100.0,
            "pct_2feet": float(np.mean(n_feet_down == 2)) * 100.0,
            "pct_0or1feet": float(np.mean(n_feet_down <= 1)) * 100.0,
            "hip_deg_mean": [float(np.degrees(np.mean(Q[:, i] - ctx.runner.default_pos_robot[i]))) for i in [0, 3, 6, 9]],
            "thigh_deg_rom": [float(np.degrees(np.ptp(Q[:, i]))) for i in [1, 4, 7, 10]],
            "calf_deg_rom": [float(np.degrees(np.ptp(Q[:, i]))) for i in [2, 5, 8, 11]],
            "calf_vel_max": float(np.max(np.abs(QD[:, [2, 5, 8, 11]]))),
        }

    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    flat_xml = os.path.join(SIM_DIR, "assets/mjcf/scenes/flat.xml")
    slopes_xml = os.path.join(SIM_DIR, "assets/mjcf/scenes/slopes.xml")
    stairs_xml = os.path.join(SIM_DIR, "assets/mjcf/scenes/stairs_up_down.xml")
    obs_xml = os.path.join(SIM_DIR, "assets/mjcf/scenes/discrete_obstacles.xml")

    print("=" * 88)
    print(f"PART A: GAIT, POSTURE, STEP HEIGHT & STRIDE LENGTH EVALUATION ({os.path.basename(args.model)})")
    print("=" * 88)

    speed_cases = [
        ("Stand   (0.0, 0.0, 0.0)", (0.0, 0.0, 0.0)),
        ("Slow    (0.3, 0.0, 0.0)", (0.3, 0.0, 0.0)),
        ("Cruise  (0.6, 0.0, 0.0)", (0.6, 0.0, 0.0)),
        ("Fast    (1.0, 0.0, 0.0)", (1.0, 0.0, 0.0)),
        ("Back   (-0.6, 0.0, 0.0)", (-0.6, 0.0, 0.0)),
        ("Side    (0.0, 0.5, 0.0)", (0.0, 0.5, 0.0)),
        ("Turn    (0.0, 0.0, 0.8)", (0.0, 0.0, 0.8)),
        ("Combo   (0.6, 0.3, 0.4)", (0.6, 0.3, 0.4)),
    ]

    for name, cvec in speed_cases:
        r = perturb_and_run_episode(flat_xml, args.model, lambda t, c=cvec: c, duration_s=6.0, record_gait=True)
        g = r["gait"]
        legs = g["legs"]
        apex_avg = np.mean([legs[l]["apex_mean"] for l in LEG_SHORT]) * 100.0
        apex_each = "/".join(f"{legs[l]['apex_mean']*100:.1f}" for l in LEG_SHORT)
        stride_avg = np.mean([legs[l]["stride_m"] for l in LEG_SHORT]) * 100.0
        freq_avg = np.mean([legs[l]["freq_hz"] for l in LEG_SHORT])
        duty_avg = np.mean([legs[l]["duty"] for l in LEG_SHORT]) * 100.0
        air_avg = np.mean([legs[l]["air_s"] for l in LEG_SHORT]) * 1000.0
        slip_avg = np.mean([legs[l]["slip_mps"] for l in LEG_SHORT])
        print(f"\n[{name}] OK={r['survived']} | v=({r['vx_mean']:+.3f},{r['vy_mean']:+.3f},wz={r['wz_mean']:+.3f}) | est_err={r['est_err']:.3f}m/s")
        print(f"  Posture : z={r['z_mean']:.3f}m (ptp={r['z_ptp']*100:.1f}cm) | roll={r['roll_mean']:+.1f}±{r['roll_std']:.1f}° (max {r['roll_max']:.1f}°) | pitch={r['pitch_mean']:+.1f}±{r['pitch_std']:.1f}° (max {r['pitch_max']:.1f}°)")
        print(f"  Gait    : 步高={apex_avg:.1f}cm (FL/FR/RL/RR={apex_each}cm) | 步长={stride_avg:.1f}cm | 步频={freq_avg:.2f}Hz | 占空比={duty_avg:.1f}% | 腾空={air_avg:.0f}ms | 足端滑移={slip_avg:.3f}m/s")
        print(f"  Trot相序: 对角同步={g['diag_sync']*100:.1f}% | 左右交替={g['lr_antiphase']*100:.1f}% | 4脚/3脚/2脚/≤1脚={g['pct_4feet']:.0f}%/{g['pct_3feet']:.0f}%/{g['pct_2feet']:.0f}%/{g['pct_0or1feet']:.0f}%")
        print(f"  Joint/能耗: 髋偏角={[round(x,1) for x in g['hip_deg_mean']]}° | 大腿ROM={[round(x,1) for x in g['thigh_deg_rom']]}° | 小腿ROM={[round(x,1) for x in g['calf_deg_rom']]}° | calf_max_vel={g['calf_vel_max']:.2f}/7.75 rad/s | tau_max={r['tau_max_pct']:.1f}% | P={r['power_w']:.1f}W CoT={r['cot']:.2f}")

    # Step response (Start -> Cruise -> Brake -> Reverse -> Stop)
    print("\n--- Step Response (0->0.8->0.0->-0.6->0.0) ---")
    def step_cmd(t):
        if t < 1.0: return (0.0, 0.0, 0.0)
        if t < 3.0: return (0.8, 0.0, 0.0)
        if t < 5.0: return (0.0, 0.0, 0.0)
        if t < 7.0: return (-0.6, 0.0, 0.0)
        return (0.0, 0.0, 0.0)
    r_sr = perturb_and_run_episode(flat_xml, args.model, step_cmd, duration_s=9.0, record_gait=True)
    print(f"  Survived={r_sr['survived']} | z_min/max_ptp={r_sr['z_ptp']*100:.1f}cm | roll_max={r_sr['roll_max']:.1f}° | pitch_max={r_sr['pitch_max']:.1f}° | tau_max={r_sr['tau_max_pct']:.1f}%")

    # Diagnose slopes.xml slowdown!
    print("\n--- Slopes Diagnosis (slopes.xml vx=0.6 vs vx=0.9, 6.0s) ---")
    for vx_s in [0.6, 0.9]:
        r_sl = perturb_and_run_episode(slopes_xml, args.model, lambda t, v=vx_s: (v, 0.0, 0.0), duration_s=6.0, record_gait=True)
        g_sl = r_sl["gait"]
        print(f"  vx_cmd={vx_s}: ok={r_sl['survived']} vx_act={r_sl['vx_mean']:+.3f} z={r_sl['z_mean']:.3f}m pitch={r_sl['pitch_mean']:+.1f}±{r_sl['pitch_std']:.1f}°(max {r_sl['pitch_max']:.1f}°) tau_max={r_sl['tau_max_pct']:.1f}% calf_vel_max={g_sl['calf_vel_max']:.2f} slip={np.mean([g_sl['legs'][l]['slip_mps'] for l in LEG_SHORT]):.3f}m/s")

    print("\n" + "=" * 88)
    print("PART B: SEVERE DOMAIN RANDOMIZATION & ROBUSTNESS STRESS TESTS (vx=0.6 m/s, 6.0s)")
    print("=" * 88)
    cruise = lambda t: (0.6, 0.0, 0.0)

    def fmt_row(tag, r):
        st = "PASS" if r["survived"] else f"FAIL@{r['fall_time']:.2f}s"
        print(f"  {tag:34s} | {st:11s} | vx={r['vx_mean']:+.2f} | z={r['z_mean']:.3f}m | r/p_max={r['roll_max']:4.1f}/{r['pitch_max']:4.1f}° | est={r['est_err']:.3f} | tau={r['tau_max_pct']:5.1f}%")

    print("\n[1] Payload / Base Mass Stress (total mass from MuJoCo)")
    for dm in [-3.0, -2.0, 0.0, +2.0, +4.0, +6.0, +8.0, +10.0, +12.0]:
        result = perturb_and_run_episode(flat_xml, args.model, cruise, added_base_mass=dm)
        fmt_row(f"added_mass = {dm:+.1f} kg (tot {result['mass_kg']:.2f}kg)", result)

    print("\n[2] CoM Shift Stress (train DR=±5cm)")
    for label, shift in [
        ("CoM forward  +5 cm", (0.05, 0, 0)),
        ("CoM forward  +8 cm", (0.08, 0, 0)),
        ("CoM forward +12 cm", (0.12, 0, 0)),
        ("CoM backward -5 cm", (-0.05, 0, 0)),
        ("CoM backward -8 cm", (-0.08, 0, 0)),
        ("CoM backward-12 cm", (-0.12, 0, 0)),
        ("CoM lateral  +5 cm", (0, 0.05, 0)),
        ("CoM lateral  +8 cm", (0, 0.08, 0)),
        ("CoM lateral +10 cm", (0, 0.10, 0)),
    ]:
        fmt_row(label, perturb_and_run_episode(flat_xml, args.model, cruise, com_shift_xyz=shift))

    print("\n[3] Ground Friction Stress (train DR=[0.20, 1.25])")
    for mu in [0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.60, 1.00, 1.50, 2.00]:
        fmt_row(f"friction mu = {mu:.2f}", perturb_and_run_episode(flat_xml, args.model, cruise, friction=mu))

    print("\n[4] Motor Strength, PD Gain Mismatch & Single-Leg Failure (train DR=0.9~1.1)")
    for label, kw in [
        ("motor_strength = 0.50x", dict(motor_strength=0.50)),
        ("motor_strength = 0.60x", dict(motor_strength=0.60)),
        ("motor_strength = 0.70x", dict(motor_strength=0.70)),
        ("motor_strength = 0.80x", dict(motor_strength=0.80)),
        ("motor_strength = 1.30x", dict(motor_strength=1.30)),
        ("Kp=0.5x (Kp=15)", dict(kp_scale=0.5)),
        ("Kp=0.7x (Kp=21)", dict(kp_scale=0.7)),
        ("Kp=1.5x (Kp=45)", dict(kp_scale=1.5)),
        ("Kp=2.0x (Kp=60)", dict(kp_scale=2.0)),
        ("Kd=0.4x (Kd=0.4)", dict(kd_scale=0.4)),
        ("Kd=2.0x (Kd=2.0)", dict(kd_scale=2.0)),
        ("FL leg weak 50% (0.5,1,1,1)", dict(leg_strength_mult=(0.5, 1.0, 1.0, 1.0))),
        ("FL leg weak 20% (0.2,1,1,1)", dict(leg_strength_mult=(0.2, 1.0, 1.0, 1.0))),
        ("RL leg weak 50% (1,1,0.5,1)", dict(leg_strength_mult=(1.0, 1.0, 0.5, 1.0))),
    ]:
        fmt_row(label, perturb_and_run_episode(flat_xml, args.model, cruise, **kw))

    print("\n[5] Extra latency and sensor perturbations on top of the simulated hardware")
    for label, kw in [
        ("obs+act delay = 20ms (1+0 step)", dict(obs_delay_steps=1)),
        ("obs+act delay = 40ms (1+1 step)", dict(obs_delay_steps=1, act_delay_steps=1)),
        ("obs+act delay = 60ms (2+1 step)", dict(obs_delay_steps=2, act_delay_steps=1)),
        ("obs+act delay = 80ms (2+2 step)", dict(obs_delay_steps=2, act_delay_steps=2)),
        ("Realistic IMU+Enc noise (1x)", dict(ang_vel_noise_std=0.10, grav_noise_std=0.03, dof_pos_noise_std=0.01, dof_vel_noise_std=0.5)),
        ("Heavy IMU+Enc noise (3x)", dict(ang_vel_noise_std=0.30, grav_noise_std=0.08, dof_pos_noise_std=0.03, dof_vel_noise_std=1.5)),
        ("Extreme IMU+Enc noise (5x)", dict(ang_vel_noise_std=0.50, grav_noise_std=0.15, dof_pos_noise_std=0.05, dof_vel_noise_std=2.5)),
        ("IMU tilt bias roll/pitch = 3°/3°", dict(imu_tilt_bias_deg=(3.0, 3.0))),
        ("IMU tilt bias roll/pitch = 5°/5°", dict(imu_tilt_bias_deg=(5.0, 5.0))),
        ("IMU tilt bias roll/pitch = 8°/8°", dict(imu_tilt_bias_deg=(8.0, 8.0))),
        ("Joint zero-offset std = 0.03 rad", dict(dof_pos_bias_std=0.03)),
        ("Joint zero-offset std = 0.06 rad", dict(dof_pos_bias_std=0.06)),
        ("Joint zero-offset std = 0.10 rad", dict(dof_pos_bias_std=0.10)),
    ]:
        fmt_row(label, perturb_and_run_episode(flat_xml, args.model, cruise, **kw))

    print("\n[6] Impulse Push Stress (single strong impulse at t=2.0s; train max_push=1.0 m/s)")
    for dv in [1.0, 1.5, 2.0, 2.5, 3.0]:
        fmt_row(f"Walk side-push  +y {dv:.1f} m/s", perturb_and_run_episode(flat_xml, args.model, cruise, pushes=[(2.0, (0.0, dv))]))
        fmt_row(f"Walk front-push -x {dv:.1f} m/s", perturb_and_run_episode(flat_xml, args.model, cruise, pushes=[(2.0, (-dv, 0.0))]))
    for dv in [1.0, 1.5, 2.0, 2.5]:
        fmt_row(f"Stand side-push +y {dv:.1f} m/s", perturb_and_run_episode(flat_xml, args.model, lambda t: (0.0, 0.0, 0.0), pushes=[(2.0, (0.0, dv))]))

    print("\n[7] Out-of-Distribution High Speed Stress (train max=1.0 m/s, 1.0 rad/s)")
    for label, cvec in [
        ("OOD vx = 1.2 m/s", (1.2, 0.0, 0.0)),
        ("OOD vx = 1.5 m/s", (1.5, 0.0, 0.0)),
        ("OOD vx = 1.8 m/s", (1.8, 0.0, 0.0)),
        ("OOD vx = 2.0 m/s", (2.0, 0.0, 0.0)),
        ("OOD vy = 0.8 m/s", (0.0, 0.8, 0.0)),
        ("OOD vy = 1.0 m/s", (0.0, 1.0, 0.0)),
        ("OOD wz = 1.5 rad/s", (0.0, 0.0, 1.5)),
        ("OOD wz = 2.0 rad/s", (0.0, 0.0, 2.0)),
    ]:
        fmt_row(label, perturb_and_run_episode(flat_xml, args.model, lambda t, c=cvec: c))

    print("\n[8] Hell-Mode Combined Extreme DR Monte Carlo (30 trials x 6s)")
    print("    Simultaneous: mass[-1.5,+5kg] + CoM[±6cm] + mu[0.15,1.5] + motor[0.75,1.15] + Kp/Kd[0.8,1.2]")
    print("                  + 20ms delay + realistic IMU/Enc noise + 3° bias + 1.2m/s push every 2s")
    mc_rng = np.random.default_rng(2026)
    pass_flat, pass_obs, pass_stairs = 0, 0, 0
    fail_reasons = []
    for i in range(30):
        dm = float(mc_rng.uniform(-1.5, 5.0))
        cx, cy = float(mc_rng.uniform(-0.06, 0.06)), float(mc_rng.uniform(-0.05, 0.05))
        mu = float(mc_rng.uniform(0.15, 1.50))
        ms = float(mc_rng.uniform(0.75, 1.15))
        kps = float(mc_rng.uniform(0.80, 1.20))
        kds = float(mc_rng.uniform(0.80, 1.20))
        ang_p = float(mc_rng.uniform(0, 2 * math.pi))
        pushes = [(2.0, (1.2 * math.cos(ang_p), 1.2 * math.sin(ang_p))),
                  (4.0, (1.2 * math.cos(ang_p + 2.1), 1.2 * math.sin(ang_p + 2.1)))]
        kw = dict(
            added_base_mass=dm, com_shift_xyz=(cx, cy, 0.0), friction=mu,
            motor_strength=ms, kp_scale=kps, kd_scale=kds,
            obs_delay_steps=1, ang_vel_noise_std=0.10, grav_noise_std=0.03,
            imu_tilt_bias_deg=(float(mc_rng.uniform(-3, 3)), float(mc_rng.uniform(-3, 3))),
            dof_pos_noise_std=0.01, dof_vel_noise_std=0.5, dof_pos_bias_std=0.02,
            pushes=pushes, seed=100 + i,
        )
        r_f = perturb_and_run_episode(flat_xml, args.model, cruise, **kw)
        if r_f["survived"]:
            pass_flat += 1
        else:
            fail_reasons.append(f"flat#{i}@{r_f['fall_time']:.1f}s(m={dm:+.1f},mu={mu:.2f},ms={ms:.2f},cx={cx*100:+.1f}cm)")
        if i < 10:
            if perturb_and_run_episode(obs_xml, args.model, cruise, **kw)["survived"]:
                pass_obs += 1
            if perturb_and_run_episode(stairs_xml, args.model, cruise, **kw)["survived"]:
                pass_stairs += 1

    print(f"  Hell-Mode Survival (Flat):               {pass_flat}/30 ({pass_flat/30*100:.1f}%)")
    print(f"  Hell-Mode Survival (Discrete Obstacles): {pass_obs}/10 ({pass_obs/10*100:.1f}%)")
    print(f"  Hell-Mode Survival (Stairs Up/Down):     {pass_stairs}/10 ({pass_stairs/10*100:.1f}%)")
    if fail_reasons:
        print("  Flat failures:", "; ".join(fail_reasons[:8]))


if __name__ == "__main__":
    main()
