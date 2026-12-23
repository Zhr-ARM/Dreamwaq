"""Exact left-right sagittal (X-Z plane, y -> -y) symmetry transforms for CDUT-Dog DreamWaQ.

Verified against cdut_dog.urdf:
  Joint order (12):
    0: fl_hip   axis=(1,0,0) -> swap with fr_hip(3),   sign -1
    1: fl_thigh axis=(0,1,0) -> swap with fr_thigh(4), sign +1
    2: fl_calf  axis=(0,1,0) -> swap with fr_calf(5),  sign +1
    3: fr_hip   axis=(1,0,0) -> swap with fl_hip(0),   sign -1
    4: fr_thigh axis=(0,1,0) -> swap with fl_thigh(1), sign +1
    5: fr_calf  axis=(0,1,0) -> swap with fl_calf(2),  sign +1
    6: rl_hip   axis=(1,0,0) -> swap with rr_hip(9),   sign -1
    7: rl_thigh axis=(0,1,0) -> swap with rr_thigh(10),sign +1
    8: rl_calf  axis=(0,1,0) -> swap with rr_calf(11), sign +1
    9: rr_hip   axis=(1,0,0) -> swap with rl_hip(6),   sign -1
   10: rr_thigh axis=(0,1,0) -> swap with rl_thigh(7), sign +1
   11: rr_calf  axis=(0,1,0) -> swap with rl_calf(8),  sign +1

  Obs frame (45):
    [0:3]   base_ang_vel (wx, wy, wz)       -> (-wx, +wy, -wz)
    [3:6]   projected_gravity (gx, gy, gz)  -> (+gx, -gy, +gz)
    [6:9]   commands (vx, vy, wz)           -> (+vx, -vy, -wz)
    [9:21]  dof_pos - default_dof_pos (12)  -> perm12 * sign12
    [21:33] dof_vel (12)                    -> perm12 * sign12
    [33:45] previous_actions (12)           -> perm12 * sign12

  Clean body recon target (30, clean_body_recon=True):
    [0:3]   base_ang_vel (wx, wy, wz)       -> (-wx, +wy, -wz)
    [3:6]   projected_gravity (gx, gy, gz)  -> (+gx, -gy, +gz)
    [6:18]  dof_pos - default_dof_pos (12)  -> perm12 * sign12
    [18:30] dof_vel (12)                    -> perm12 * sign12

  Privileged obs (190):
    [0:3]   disturb_force (fx, fy, fz)      -> (+fx, -fy, +fz)
    [3:190] height scan (17 x 11, x major)  -> flip along y-axis (dim -1)

  True vel (3):
    [0:3]   (vx, vy, vz)                    -> (+vx, -vy, +vz)
"""

import torch


class CdutDogSymmetry:
    """Exact involutive left-right mirror operator for CDUT-Dog DreamWaQ."""

    def __init__(self, device="cpu", num_obs=45, history_len=5, height_nx=17, height_ny=11):
        self.device = torch.device(device)
        self.num_obs = int(num_obs)
        self.history_len = int(history_len)
        self.height_nx = int(height_nx)
        self.height_ny = int(height_ny)

        jp = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
        js = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0]

        self.joint_perm = torch.tensor(jp, dtype=torch.long, device=self.device)
        self.joint_sign = torch.tensor(js, dtype=torch.float, device=self.device)

        # 45-dim obs perm & sign
        obs_perm = list(range(9))
        obs_sign = [
            -1.0, 1.0, -1.0,   # base_ang_vel: (-wx, +wy, -wz)
            1.0, -1.0, 1.0,    # projected_gravity: (+gx, -gy, +gz)
            1.0, -1.0, -1.0,   # commands: (+vx, -vy, -wz)
        ]
        for base in (9, 21, 33):
            obs_perm.extend([base + idx for idx in jp])
            obs_sign.extend(js)
        self.obs_perm = torch.tensor(obs_perm, dtype=torch.long, device=self.device)
        self.obs_sign = torch.tensor(obs_sign, dtype=torch.float, device=self.device)

        # 30-dim clean_body_obs perm & sign (for clean_body_recon=True)
        body_perm = list(range(6))
        body_sign = [
            -1.0, 1.0, -1.0,   # base_ang_vel
            1.0, -1.0, 1.0,    # projected_gravity
        ]
        for base in (6, 18):
            body_perm.extend([base + idx for idx in jp])
            body_sign.extend(js)
        self.body30_perm = torch.tensor(body_perm, dtype=torch.long, device=self.device)
        self.body30_sign = torch.tensor(body_sign, dtype=torch.float, device=self.device)

        # 3-dim linear velocity / force sign
        self.vel_sign = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float, device=self.device)

        # 187-dim height grid mirror index (17 x 11, flip y-columns)
        n_h = self.height_nx * self.height_ny
        grid_idx = torch.arange(n_h, dtype=torch.long, device=self.device)
        self.height_perm = grid_idx.view(self.height_nx, self.height_ny).flip(-1).reshape(-1)

        # 190-dim privileged obs (3 disturb_force + 187 heights)
        self.priv190_perm = torch.cat(
            [torch.tensor([0, 1, 2], dtype=torch.long, device=self.device), self.height_perm + 3]
        )
        self.priv190_sign = torch.cat(
            [self.vel_sign, torch.ones(n_h, dtype=torch.float, device=self.device)]
        )

    def _ensure_device(self, x: torch.Tensor):
        dev = x.device
        if self.joint_perm.device != dev:
            self.device = dev
            for attr in (
                "joint_perm", "joint_sign", "obs_perm", "obs_sign",
                "body30_perm", "body30_sign", "vel_sign",
                "height_perm", "priv190_perm", "priv190_sign",
            ):
                setattr(self, attr, getattr(self, attr).to(dev))

    def mirror_actions(self, actions: torch.Tensor) -> torch.Tensor:
        self._ensure_device(actions)
        return actions[..., self.joint_perm] * self.joint_sign

    def mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        self._ensure_device(obs)
        return obs[..., self.obs_perm] * self.obs_sign

    def mirror_clean_body_obs(self, body_obs: torch.Tensor) -> torch.Tensor:
        self._ensure_device(body_obs)
        return body_obs[..., self.body30_perm] * self.body30_sign

    def mirror_obs_history(self, obs_history: torch.Tensor) -> torch.Tensor:
        self._ensure_device(obs_history)
        orig_shape = obs_history.shape
        frames = obs_history.reshape(*orig_shape[:-1], self.history_len, self.num_obs)
        mirrored = frames[..., self.obs_perm] * self.obs_sign
        return mirrored.reshape(orig_shape)

    def mirror_vel(self, vel: torch.Tensor) -> torch.Tensor:
        self._ensure_device(vel)
        return vel * self.vel_sign

    def mirror_priv_obs(self, priv_obs: torch.Tensor) -> torch.Tensor:
        self._ensure_device(priv_obs)
        d = priv_obs.shape[-1]
        n_h = self.height_nx * self.height_ny
        if d == 3 + n_h:
            return priv_obs[..., self.priv190_perm] * self.priv190_sign
        elif d == n_h:
            return priv_obs[..., self.height_perm]
        elif d == 3:
            return priv_obs * self.vel_sign
        raise ValueError(f"Unsupported privileged_obs dim for mirroring: {d}")
