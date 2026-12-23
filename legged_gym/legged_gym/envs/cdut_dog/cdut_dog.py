import math

import torch
from isaacgym.torch_utils import quat_apply, quat_rotate_inverse, torch_rand_float

from legged_gym.envs.base.legged_robot import LeggedRobot
from .control_delay import ControlDelay


class CdutDog(LeggedRobot):
    """CDUT Dog environment subclass.

    Keeps CDUT command sampling, transport delays and rewards local to this task.
    """

    def _init_buffers(self):
        super()._init_buffers()
        if self.cfg.control.control_type == "P" and self.cfg.control.quantize_j60_pd:
            # The J60 receives joint gains divided by the external reduction squared.
            # Match CAN half-up rounding, then let the existing motor DR act on that
            # nominal response. Update in place: the batched gains are broadcast views.
            r2 = self.p_gain.new_tensor([4.0 if n.endswith("_calf_joint") else 1.0
                                         for n in self.dof_names])
            for gain, maximum, scale in ((self.p_gain, 1023, 1), (self.d_gain, 51, 5)):
                code = torch.floor((gain / r2).clamp(0, maximum) * scale + 0.5)
                gain.copy_(code * r2 / scale)
        self.delay = None
        if self.cfg.domain_rand.system_delay:
            self.delay = ControlDelay(
                self.cfg.domain_rand, self.sim_params.dt, self.num_envs, self.dof_names, self.device
            )
        self.hip_indices = torch.tensor(
            [i for i, name in enumerate(self.dof_names) if "hip" in name.lower()],
            dtype=torch.long,
            device=self.device,
        )
        self._stair_vx = torch.zeros_like(self.rew_buf)  # Zero selects normal commands.
        self._stair_start_y = torch.zeros_like(self.rew_buf)
        if getattr(self.cfg.terrain, "curriculum", False) and hasattr(
            self, "terrain_types"
        ):
            choices = (
                self.terrain_types.float() / float(self.cfg.terrain.num_cols) + 0.001
            )
            props = self.terrain.proportions
            self.stairs_up_mask = (choices >= props[1]) & (choices < props[2])
            self.stairs_down_mask = (choices >= props[2]) & (choices < props[3])
            self.stairs_mask = self.stairs_up_mask | self.stairs_down_mask

    def set_training_iteration(self, iteration):
        if self.delay is not None:
            self.delay.set_iteration(iteration)

    def _substep_actions(self, substep):
        if self.delay is None or self.delay.strength == 0.0:
            return self.actions
        if substep == 0:
            self.delay.sample(self.reset_buf)
        else:
            # DOFs were refreshed after the last integration. Read the matching IMU.
            self.gym.refresh_actor_root_state_tensor(self.sim)
            self.delay.record(
                quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13]),
                quat_rotate_inverse(self.base_quat, self.gravity_vec),
                self.dof_pos, self.dof_vel,
            )
        return self.delay.apply(self.actions, self.one_before_actions, substep)

    def _filter_sensor_inputs(self, terms):
        if self.delay is None or self.delay.strength == 0.0:
            return terms
        self.delay.record(self.base_ang_vel, self.projected_gravity, self.dof_pos, self.dof_vel)
        gyro, gravity, pos, vel = self.delay.observe()
        # Blend parallel samples. Preserve the original frame at an episode boundary.
        weight = (~self.reset_buf.bool()).float()[:, None] * self.delay.strength
        for key, new in (
            ("base_ang_vel", gyro),
            ("projected_gravity", gravity),
            ("dof_pos", pos - self.default_dof_pos),
            ("dof_vel", vel),
        ):
            terms[key] = torch.lerp(terms[key], new, weight)
        return terms

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        cfg = self.cfg.commands
        if hasattr(self, "stairs_mask") and cfg.heading_command and not cfg.inference_policy:
            # Sample once per episode, before the base reset calls _resample_commands.
            sample = torch.rand(len(env_ids), device=self.device) < cfg.stair_straight_prob
            vx = torch.empty(len(env_ids), device=self.device).uniform_(*cfg.stair_vx_range)
            self._stair_vx[env_ids] = vx * (self.stairs_mask[env_ids] & sample)
        super().reset_idx(env_ids)
        self._stair_start_y[env_ids] = self.root_states[env_ids, 1]
        if self.cfg.terrain.curriculum and "episode" in self.extras:
            if hasattr(self, "stairs_mask") and torch.any(self.stairs_mask):
                self.extras["episode"]["terrain_level_stairs"] = torch.mean(
                    self.terrain_levels[self.stairs_mask].float()
                )
            if hasattr(self, "stairs_up_mask") and torch.any(self.stairs_up_mask):
                self.extras["episode"]["terrain_level_stairs_up"] = torch.mean(
                    self.terrain_levels[self.stairs_up_mask].float()
                )
            if hasattr(self, "stairs_down_mask") and torch.any(self.stairs_down_mask):
                self.extras["episode"]["terrain_level_stairs_down"] = torch.mean(
                    self.terrain_levels[self.stairs_down_mask].float()
                )

    def _get_noise_scale_vec(self, cfg):
        """Return noise scale vector strictly aligned with 45-dim CENet obs_buf.

        Layout:
          [ 0: 3] base_ang_vel
          [ 3: 6] projected_gravity
          [ 6: 9] commands (no noise)
          [ 9:21] dof_pos
          [21:33] dof_vel
          [33:45] last_actions (no noise)
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level

        fixed_norm = bool(self.cfg.normalization.fixed_norm)
        ang_s = self.obs_scales.ang_vel if fixed_norm else 1.0
        pos_s = self.obs_scales.dof_pos if fixed_norm else 1.0
        vel_s = self.obs_scales.dof_vel if fixed_norm else 1.0

        assert noise_vec.shape[0] == 45, (
            f"CdutDog._get_noise_scale_vec expects 45-dim obs_buf, got {noise_vec.shape[0]}"
        )
        noise_vec[0:3] = noise_scales.ang_vel * noise_level * ang_s
        noise_vec[3:6] = noise_scales.gravity * noise_level
        noise_vec[6:9] = 0.0  # commands
        noise_vec[9:21] = noise_scales.dof_pos * noise_level * pos_s
        noise_vec[21:33] = noise_scales.dof_vel * noise_level * vel_s
        noise_vec[33:45] = 0.0  # last_actions
        return noise_vec

    def _resample_commands(self, env_ids):
        """Sample velocity commands with a 0.1 m/s linear velocity deadzone."""
        if len(env_ids) == 0:
            return
        self.commands[env_ids, 0] = torch_rand_float(
            self.command_ranges["lin_vel_x"][0],
            self.command_ranges["lin_vel_x"][1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            self.command_ranges["lin_vel_y"][0],
            self.command_ranges["lin_vel_y"][1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)

        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(
                self.command_ranges["heading"][0],
                self.command_ranges["heading"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(
                self.command_ranges["ang_vel_yaw"][0],
                self.command_ranges["ang_vel_yaw"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)

        # Deadzone: set small linear velocity commands (< 0.1 m/s) to zero
        lin_deadzone = float(getattr(self.cfg.commands, "lin_vel_deadzone", 0.1))
        self.commands[env_ids, :2] *= (
            torch.norm(self.commands[env_ids, :2], dim=1) > lin_deadzone
        ).unsqueeze(1)

        if not self.cfg.commands.inference_policy:
            # Keep +X and the sampled speed through periodic command resampling.
            # Reset starts at yaw zero. The heading controller refreshes wz every step.
            vx = self._stair_vx[env_ids]
            normal = vx == 0.0
            self.commands[env_ids, 0] = torch.where(normal, self.commands[env_ids, 0], vx)
            self.commands[env_ids, 1:4] *= normal.unsqueeze(1)
        else:
            if self.cfg.commands.inference_command == "x":
                self.commands[env_ids, 0] = 1.0
                self.commands[env_ids, 1] = 0.0
                self.commands[env_ids, 2] = 0.0
                self.commands[env_ids, 3] = 0.0
            elif self.cfg.commands.inference_command == "y":
                self.commands[env_ids, 0] = 0.0
                self.commands[env_ids, 1] = 1.0
                self.commands[env_ids, 2] = 0.0
                self.commands[env_ids, 3] = 0.0
            elif self.cfg.commands.inference_command == "mix":
                self.commands[env_ids, 0] = torch_rand_float(
                    self.command_ranges["lin_vel_x"][0],
                    self.command_ranges["lin_vel_x"][1],
                    (len(env_ids), 1),
                    device=self.device,
                ).squeeze(1)
                self.commands[env_ids, 1] = torch_rand_float(
                    self.command_ranges["lin_vel_y"][0],
                    self.command_ranges["lin_vel_y"][1],
                    (len(env_ids), 1),
                    device=self.device,
                ).squeeze(1)
                self.commands[env_ids, 3] = torch_rand_float(
                    self.command_ranges["heading"][0],
                    self.command_ranges["heading"][1],
                    (len(env_ids), 1),
                    device=self.device,
                ).squeeze(1)

    # ------------------------------------------------------------------
    # CDUT-Dog custom / overridden reward functions
    # ------------------------------------------------------------------

    def _reward_stair_heading(self):
        # Straight episodes target +X. Penalize yaw error, not corrective yaw rate.
        forward = quat_apply(self.base_quat, self.forward_vec)
        yaw = torch.atan2(forward[:, 1], forward[:, 0])
        return (self._stair_vx > 0.0) * yaw.square().clamp_max(math.radians(30.0) ** 2)

    def _reward_stair_lateral(self):
        # Straight episodes follow world +X from the randomized spawn point.
        offset = (self.root_states[:, 1] - self._stair_start_y).abs()
        return (self._stair_vx > 0.0) * (offset - 0.05).clamp(0.0, 0.45).square()

    def _reward_stand_still(self):
        """Penalize joint motion only when both linear vel and yaw rate are inside deadzone."""
        lin_deadzone = float(getattr(self.cfg.commands, "lin_vel_deadzone", 0.1))
        ang_deadzone = float(getattr(self.cfg.commands, "ang_vel_deadzone", 0.1))
        lin_still = torch.norm(self.commands[:, :2], dim=1) < lin_deadzone
        ang_still = torch.abs(self.commands[:, 2]) < ang_deadzone
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (
            lin_still & ang_still
        )

    def _reward_hip_pos(self):
        """Penalize hip roll joint deviation from default pose (prevents inward stance)."""
        if len(self.hip_indices) == 0:
            return torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        return torch.sum(
            torch.square(
                self.dof_pos[:, self.hip_indices]
                - self.default_dof_pos[:, self.hip_indices]
            ),
            dim=1,
        )
