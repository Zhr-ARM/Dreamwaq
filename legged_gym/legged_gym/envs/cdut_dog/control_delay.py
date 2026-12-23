"""CDUT sensor latency and per-leg target transport on the physics clock."""

import math

import torch


class ControlDelay:
    def __init__(self, cfg, dt, num_envs, dof_names, device):
        self.start, self.full = cfg.delay_ramp_iterations
        self.strength = 1.0  # standalone evaluation, training sets the iteration
        self.tick_ms = round(dt * 1000.0, 6)  # Isaac Gym returns dt as float32
        legs = [name.split("_", 1)[0] for name in dof_names]
        leg_index = {leg: i for i, leg in enumerate(dict.fromkeys(legs))}
        n = len(leg_index)
        leg = [leg_index[name] for name in legs]
        # Each leg's q and dq share a timestamp, independent of its action channel.
        channels = [cfg.gyro_delay_ms, cfg.gravity_delay_ms]
        channels += [cfg.joint_delay_ms] * n + [cfg.action_delay_ms] * n
        self.low, self.high, self.jitter = torch.tensor(channels, dtype=torch.float32, device=device).T
        self.baseline = self.low.expand(num_envs, -1).clone()
        self.steps = self.baseline / self.tick_ms
        self.motor_index = torch.tensor([2 + n + i for i in leg], device=device)
        columns = [0] * 3 + [1] * 3 + [2 + i for i in leg] * 2
        self.sensor_index = torch.tensor(columns, device=device)
        self.action_ticks = math.ceil(cfg.action_delay_ms[1] / self.tick_ms)
        self.depth = 1 + math.ceil(max(r[1] for r in channels[:-n]) / self.tick_ms)
        self.history = torch.zeros(num_envs, self.depth, len(columns), device=device)
        self.cursor = -1
        self.prime = None
        self.boundary = None

        # Same second-order Butterworth and startup state as WitImuSensor.
        k = math.tan(math.pi * cfg.gyro_lpf_hz * dt)
        norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
        self.b = k * k * norm
        self.a1 = 2.0 * (k * k - 1.0) * norm
        self.a2 = (1.0 - math.sqrt(2.0) * k + k * k) * norm
        self.z1 = torch.zeros(num_envs, 3, device=device)
        self.z2 = torch.zeros_like(self.z1)

    def set_iteration(self, iteration):
        self.strength = min(1.0, max(0.0, (iteration - self.start) / (self.full - self.start)))

    def sample(self, boundary):
        """Hold nominal delays per episode and draw jitter at the policy rate."""
        first = self.boundary is None
        self.boundary = boundary.bool()[:, None]
        fresh = torch.ones_like(self.boundary) if first else self.boundary
        base = self.low + torch.rand_like(self.baseline) * (self.high - self.low)
        self.baseline = torch.where(fresh, base, self.baseline)
        noise = (2 * torch.rand_like(self.baseline) - 1) * self.jitter
        self.steps = (self.baseline + noise).clamp(self.low, self.high) / self.tick_ms
        self.prime = torch.ones_like(self.boundary) if self.cursor < 0 else self.boundary

    def apply(self, current, previous, substep):
        if substep >= self.action_ticks:
            return current
        # A 3 ms transport delay in a 5 ms tick holds the prior target for 60%.
        held = (self.steps[:, self.motor_index] * self.strength - substep).clamp(0.0, 1.0)
        return torch.lerp(current, previous, held.masked_fill(self.boundary, 0.0))

    def record(self, gyro, gravity, q, dq):
        if self.prime is not None:
            # Prime the two filter states from the first new measurement.
            self.z1 = torch.where(self.prime, (1.0 - self.b) * gyro, self.z1)
            self.z2 = torch.where(self.prime, (self.b - self.a2) * gyro, self.z2)
            self.prime = None
        y = self.b * gyro + self.z1
        self.z1 = (2 * self.b) * gyro - self.a1 * y + self.z2
        self.z2 = self.b * gyro - self.a2 * y
        self.cursor = (self.cursor + 1) % self.depth
        self.history[:, self.cursor] = torch.cat((y, gravity, q, dq), dim=1)

    def observe(self):
        age = self.steps[:, self.sensor_index].unsqueeze(1)
        whole = age.long()
        index = self.cursor - whole
        recent = self.history.gather(1, index % self.depth)
        older = self.history.gather(1, (index - 1) % self.depth)
        sample = torch.lerp(recent, older, age - whole).squeeze(1)
        q, dq = sample[:, 6:].chunk(2, dim=1)
        return sample[:, :3], torch.nn.functional.normalize(sample[:, 3:6], dim=1), q, dq
