# MIT License
# Copyright (c) 2024 Jungyeon Lee (curieuxjy)
# https://github.com/curieuxjy
#
# Context-Aided Estimator Network (CENet) implementation
# Unofficial implementation of DreamWaQ (https://arxiv.org/abs/2301.10602)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class CenetRolloutStorage:
    class Transition:
        def __init__(self):
            self.observation_histories = None
            self.true_velocities = None
            self.true_next_observations = None
            self.dones = None

        def clear(self):
            self.__init__()

    def __init__(
        self,
        num_envs,
        num_transitions_per_env,
        obs_history_shape,
        true_vel_shape,
        true_onext_shape,
        device="cpu",
    ):

        self.device = device

        self.obs_history_shape = obs_history_shape
        self.true_vel_shape = true_vel_shape
        self.true_onext_shape = true_onext_shape

        self.observation_histories = torch.zeros(
            num_transitions_per_env,
            num_envs,
            *obs_history_shape,
            device=self.device,
            requires_grad=False,
        )
        self.true_velocities = torch.zeros(
            num_transitions_per_env,
            num_envs,
            *true_vel_shape,
            device=self.device,
            requires_grad=False,
        )
        self.true_next_observations = torch.zeros(
            num_transitions_per_env,
            num_envs,
            *true_onext_shape,
            device=self.device,
            requires_grad=False,
        )
        self.dones = torch.zeros(
            num_transitions_per_env,
            num_envs,
            1,
            device=self.device,
            requires_grad=False,
        )

        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        self.step = 0

    def add_transitions_before_action(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        self.observation_histories[self.step].copy_(transition.observation_histories)
        self.true_velocities[self.step].copy_(transition.true_velocities)

    def add_transitions_after_action(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        self.true_next_observations[self.step].copy_(transition.true_next_observations)
        if transition.dones is not None:
            self.dones[self.step].copy_(
                (transition.dones > 0).float().view(-1, 1).to(self.device)
            )
        else:
            self.dones[self.step].zero_()

        # Increment the step
        self.step += 1

    def clear(self):
        self.step = 0

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(
            num_mini_batches * mini_batch_size, requires_grad=False, device=self.device
        )

        observation_histories = self.observation_histories.flatten(0, 1)
        true_velocities = self.true_velocities.flatten(0, 1)
        true_next_observations = self.true_next_observations.flatten(0, 1)
        dones = self.dones.flatten(0, 1)

        for epoch in range(num_epochs):
            for batch_idx in range(num_mini_batches):
                start = batch_idx * mini_batch_size
                end = (batch_idx + 1) * mini_batch_size
                batch_indices = indices[start:end]

                obs_history_batch = observation_histories[batch_indices]
                true_vel_batch = true_velocities[batch_indices]
                true_onext_batch = true_next_observations[batch_indices]
                dones_batch = dones[batch_indices]

                # Yield a mini-batch of data
                yield obs_history_batch, true_vel_batch, true_onext_batch, dones_batch


class CENet(nn.Module):
    def __init__(
        self,
        num_learning_epochs=1,
        num_mini_batches=1,
        input_dim=225,  # 45 x 5
        hidden_dim1=128,
        hidden_dim2=64,
        hidden_dim3=48,
        latent_dim1=35,  # 3 + 16 x 2 (or 19 when l2_norm_context=True)
        latent_dim2=19,
        output_dim=45,
        beta=1,
        beta_limit=4,
        beta_warmup_iters=0,
        free_bits=0.0,
        max_grad_norm=1.0,
        learning_rate=0.001,
        min_lr=0.001,
        patience=100,
        factor=0.8,
        l2_norm_context=False,
        clean_body_recon=False,
        recon_coef=1.0,
        est_vel_clip=None,
        logit_norm_reg=1.0e-4,
        device="cpu",
    ):

        super().__init__()

        self.device = device
        self.l2_norm_context = bool(l2_norm_context)
        self.clean_body_recon = bool(clean_body_recon)
        self.recon_coef = float(recon_coef)
        self.est_vel_clip = float(est_vel_clip) if est_vel_clip is not None else None
        self.logit_norm_reg = float(logit_norm_reg)
        self.context_dim = latent_dim2 - 3

        enc_out_dim = (3 + self.context_dim) if self.l2_norm_context else latent_dim1

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(in_features=input_dim, out_features=hidden_dim1),
            nn.ELU(),
            nn.Linear(in_features=hidden_dim1, out_features=hidden_dim2),
            nn.ELU(),
            nn.Linear(in_features=hidden_dim2, out_features=enc_out_dim),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(in_features=latent_dim2, out_features=hidden_dim2),
            nn.ELU(),
            nn.Linear(in_features=hidden_dim2, out_features=hidden_dim1),
            nn.ELU(),
            nn.Linear(in_features=hidden_dim1, out_features=hidden_dim3),
            nn.ELU(),
            nn.Linear(in_features=hidden_dim3, out_features=output_dim),
        )

        print("{::^60}".format(" CENet Structure "))
        print(f"Encoder MLP: {self.encoder}")
        print(f"Decoder MLP: {self.decoder}")
        print(
            f"CENet options: l2_norm_context={self.l2_norm_context}, "
            f"clean_body_recon={self.clean_body_recon}, output_dim={output_dim}, "
            f"recon_coef={self.recon_coef}, est_vel_clip={self.est_vel_clip}"
        )

        self.num_mini_batches = num_mini_batches
        self.num_learning_epochs = num_learning_epochs
        self.beta = beta
        self.beta_limit = beta_limit
        self.beta_warmup_iters = beta_warmup_iters
        self.free_bits = free_bits
        self.max_grad_norm = max_grad_norm
        self.last_raw_kl = 0.0
        self.symmetry = None
        self.current_epoch = 0
        self.storage = None  # initialized later
        self.learning_rate = learning_rate
        self.min_lr = min_lr
        self.patience = patience
        self.factor = factor

        # Rollout Storage
        self.transition = CenetRolloutStorage.Transition()

        self.optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=self.optimizer,
            mode="min",
            factor=self.factor,
            patience=self.patience,
            min_lr=self.min_lr,
        )

    def init_storage(
        self,
        num_envs,
        num_transitions_per_env,
        obs_history_shape,
        true_vel_shape,
        true_onext_shape,
    ):

        self.storage = CenetRolloutStorage(
            num_envs,
            num_transitions_per_env,
            obs_history_shape,
            true_vel_shape,
            true_onext_shape,
            self.device,
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def train_mode(self):
        self.encoder.train()
        self.decoder.train()

    def test_mode(self):
        self.encoder.eval()
        self.decoder.eval()

    def _forward_internal(self, obs_history):
        h = self.encoder(obs_history)
        raw_est_vel = h[:, :3]
        if self.est_vel_clip is not None and self.est_vel_clip > 0.0:
            est_vel = torch.clamp(raw_est_vel, -self.est_vel_clip, self.est_vel_clip)
        else:
            est_vel = raw_est_vel

        if self.l2_norm_context:
            raw_ctx = h[:, 3 : 3 + self.context_dim]
            context_vec = F.normalize(raw_ctx, p=2, dim=-1, eps=1e-6)
            mu = context_vec
            logvar = torch.zeros_like(mu)
            latent = torch.cat([est_vel, context_vec], dim=-1)
            return self.decoder(latent), est_vel, mu, logvar, context_vec, raw_est_vel, raw_ctx

        context_vec_params = h[:, 3:]
        last_dim = context_vec_params.size(-1)
        if last_dim % 2 == 0:
            mu, logvar = context_vec_params.split(last_dim // 2, dim=-1)
        else:
            raise AssertionError("Not even number for context vector parameters")

        logvar = torch.clamp(logvar, -10.0, 2.0)
        context_vec = self.reparameterize(mu, logvar)
        latent = torch.cat([est_vel, context_vec], dim=-1)
        return self.decoder(latent), est_vel, mu, logvar, context_vec, raw_est_vel, mu

    def forward(self, obs_history):
        est_onext, est_vel, mu, logvar, context_vec, _, _ = self._forward_internal(
            obs_history
        )
        return est_onext, est_vel, mu, logvar, context_vec

    def before_action(self, obs_history, true_vel):
        est_next_obs, est_vel, mu, logvar, context_vec = self.forward(obs_history)

        self.transition.observation_histories = obs_history
        self.transition.true_velocities = true_vel

        self.storage.add_transitions_before_action(self.transition)
        return est_next_obs, est_vel, mu, logvar, context_vec

    def after_action(self, next_obs, dones=None):
        self.transition.true_next_observations = next_obs
        self.transition.dones = dones
        self.storage.add_transitions_after_action(self.transition)
        self.transition.clear()

    def update(self):
        mean_total_loss = 0.0
        mean_vel_loss = 0.0
        mean_recon_loss = 0.0
        mean_kl_loss = 0.0
        mean_raw_kl = 0.0

        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )

        for (
            obs_history_batch,
            true_vel_batch,
            true_onext_batch,
            dones_batch,
        ) in generator:
            if self.symmetry is not None:
                obs_history_batch = torch.cat(
                    [obs_history_batch, self.symmetry.mirror_obs_history(obs_history_batch)],
                    dim=0,
                )
                true_vel_batch = torch.cat(
                    [true_vel_batch, self.symmetry.mirror_vel(true_vel_batch)],
                    dim=0,
                )
                mir_onext = (
                    self.symmetry.mirror_clean_body_obs(true_onext_batch)
                    if self.clean_body_recon
                    else self.symmetry.mirror_obs(true_onext_batch)
                )
                true_onext_batch = torch.cat([true_onext_batch, mir_onext], dim=0)
                dones_batch = torch.cat([dones_batch, dones_batch], dim=0)

            (
                est_onext_batch,
                est_vel_batch,
                mu_batch,
                logvar_batch,
                context_vec_batch,
                raw_est_vel_batch,
                raw_ctx_batch,
            ) = self._forward_internal(obs_history_batch)

            # Velocity supervision on unclamped raw_est_vel so gradients never saturate
            vel_loss = F.mse_loss(raw_est_vel_batch, true_vel_batch)

            # Mask cross-episode reset transitions (1 - dones) for reconstruction loss
            valid_mask = (1.0 - dones_batch).clamp(min=0.0, max=1.0)
            per_step_recon = (
                (est_onext_batch - true_onext_batch).pow(2).mean(dim=-1, keepdim=True)
            )
            recon_loss_raw = (per_step_recon * valid_mask).sum() / valid_mask.sum().clamp(
                min=1.0
            )
            recon_loss = self.recon_coef * recon_loss_raw

            if self.l2_norm_context:
                ctx_norms = torch.norm(raw_ctx_batch, p=2, dim=-1)
                kl_loss = self.logit_norm_reg * (ctx_norms - 1.0).pow(2).mean()
                raw_kl = ctx_norms.mean()
            else:
                klds_raw = -0.5 * (
                    1 + logvar_batch - mu_batch.pow(2) - logvar_batch.exp()
                )
                if self.free_bits > 0.0:
                    klds_for_loss = torch.clamp(klds_raw, min=self.free_bits)
                else:
                    klds_for_loss = klds_raw
                kl_loss = klds_for_loss.sum(1).mean(0, True) * self.beta
                raw_kl = klds_raw.sum(1).mean(0, True)

            total_loss = vel_loss + recon_loss + kl_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            if self.max_grad_norm is not None and self.max_grad_norm > 0:
                nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_total_loss += total_loss.item()
            mean_vel_loss += vel_loss.item()
            mean_recon_loss += recon_loss.item()
            mean_kl_loss += kl_loss.item()
            mean_raw_kl += raw_kl.item()

        self.current_epoch += 1
        num_updates = self.num_learning_epochs * self.num_mini_batches

        mean_total_loss /= num_updates
        mean_vel_loss /= num_updates
        mean_recon_loss /= num_updates
        mean_kl_loss /= num_updates
        mean_raw_kl /= num_updates
        self.last_raw_kl = mean_raw_kl

        # Step LR scheduler on actual prediction loss (immune to beta warmup)
        self.scheduler.step(mean_vel_loss + mean_recon_loss)

        self.storage.clear()

        if self.l2_norm_context:
            self.beta = 0.0
        elif self.beta_warmup_iters and self.beta_warmup_iters > 0:
            self.beta = self.beta_limit * min(
                1.0, self.current_epoch / float(self.beta_warmup_iters)
            )
        else:
            self.beta = min(self.beta * 1.01, self.beta_limit)
        return mean_total_loss, mean_vel_loss, mean_recon_loss, mean_kl_loss
