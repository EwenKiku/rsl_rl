# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Adversarial motion priors built on the RSL-RL 5.x PPO algorithm."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules.amp import AMPDiscriminator, LossType, resolve_amp_config
from rsl_rl.modules.moe import MoeLayer
from rsl_rl.storage import CircularBuffer, RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_optimizer


class AdaptiveEntropyCoefSchedule:
    """Positive weight that grows while the discriminator rejects the policy.

    ``entropy_coef = low + high - weight``. A policy score below ``signal_target``
    raises the weight and therefore shrinks the entropy bonus. A score above the
    target releases the bonus again.
    """

    def __init__(self, init: float, low: float, high: float, signal_target: float, gain: float) -> None:
        if low <= 0 or high < low or gain <= 0:
            raise ValueError("Expected 0 < low <= high and gain > 0.")
        self.value = float(init)
        self.low = float(low)
        self.high = float(high)
        self.signal_target = float(signal_target)
        self.gain = float(gain)

    def update(self, signal: float) -> float:
        self.value = min(
            max(self.value * math.exp(self.gain * (self.signal_target - signal)), self.low),
            self.high,
        )
        return self.value

    def entropy_coef(self) -> float:
        return self.low + self.high - self.value

    def state_dict(self) -> dict[str, float]:
        return {"value": self.value}

    def load_state_dict(self, state: dict) -> None:
        self.value = float(state["value"])


class DecayEntropyCoefSchedule:
    """Warmup + cosine/linear decay schedule for ``entropy_coef`` over PPO iterations.

    Holds ``init`` for ``warmup_iters`` updates, decays to ``final`` over
    ``decay_iters`` updates, and stays at ``final`` thereafter.
    """

    def __init__(
        self,
        init: float,
        final: float,
        warmup_iters: int = 500,
        decay_iters: int = 2500,
        mode: str = "cosine",
    ) -> None:
        if init < 0 or final < 0:
            raise ValueError("Expected non-negative init and final entropy_coef.")
        if warmup_iters < 0 or decay_iters <= 0:
            raise ValueError("Expected warmup_iters >= 0 and decay_iters > 0.")
        if mode not in ("cosine", "linear"):
            raise ValueError(f"Unsupported decay mode: {mode!r}. Expected 'cosine' or 'linear'.")
        self.init = float(init)
        self.final = float(final)
        self.warmup_iters = int(warmup_iters)
        self.decay_iters = int(decay_iters)
        self.mode = mode
        self.step = 0

    def update(self, _signal: float = 0.0) -> float:
        self.step += 1
        return self.entropy_coef()

    def entropy_coef(self) -> float:
        if self.step <= self.warmup_iters:
            return self.init
        progress = min(max((self.step - self.warmup_iters) / self.decay_iters, 0.0), 1.0)
        if self.mode == "cosine":
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            factor = 1.0 - progress
        return self.final + (self.init - self.final) * factor

    def state_dict(self) -> dict[str, int]:
        return {"step": self.step}

    def load_state_dict(self, state: dict) -> None:
        self.step = int(state["step"])


class PPOAMP(PPO):
    """PPO with an independently optimized motion discriminator."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        amp_cfg: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if amp_cfg is None:
            raise ValueError("PPOAMP requires amp_cfg.")
        self.amp_cfg = amp_cfg
        if amp_cfg["disc_obs_buffer_size"] < storage.num_transitions_per_env:
            raise ValueError("disc_obs_buffer_size must cover num_steps_per_env.")
        try:
            self.loss_type = LossType[amp_cfg["loss_type"]]
        except KeyError:
            raise ValueError(f"Unsupported AMP loss type: {amp_cfg['loss_type']}") from None
        self.amp_discriminator = AMPDiscriminator(
            disc_obs_dim=amp_cfg["disc_obs_dim"],
            disc_obs_steps=amp_cfg["disc_obs_steps"],
            obs_groups=amp_cfg["obs_groups"],
            disc_obs_stride=amp_cfg.get("disc_obs_stride", 1),
            loss_type=self.loss_type,
            device=self.device,
            **amp_cfg.get("amp_discriminator", {}),
        ).to(self.device)
        self.disc_optimizer = resolve_optimizer("adam")(
            [
                {
                    "params": self.amp_discriminator.disc_trunk.parameters(),
                    "weight_decay": amp_cfg["disc_trunk_weight_decay"],
                },
                {
                    "params": self.amp_discriminator.disc_linear.parameters(),
                    "weight_decay": amp_cfg["disc_linear_weight_decay"],
                },
            ],
            lr=amp_cfg["disc_learning_rate"],
        )
        self.disc_max_grad_norm = amp_cfg.get("disc_max_grad_norm", 1.0)
        self.demo_sampler = amp_cfg.get("demo_sampler")
        disc_sym = amp_cfg.get("disc_symmetry_func")
        self.disc_symmetry_func = resolve_callable(disc_sym) if disc_sym is not None else None
        self._disc_symmetry_env = None
        self.disc_obs_buffer = CircularBuffer(amp_cfg["disc_obs_buffer_size"], storage.num_envs, self.device)
        self.disc_cmd_buffer = CircularBuffer(amp_cfg["disc_obs_buffer_size"], storage.num_envs, self.device)
        self.disc_skip_buffer = CircularBuffer(amp_cfg["disc_obs_buffer_size"], storage.num_envs, self.device)
        self._stand_sum = torch.zeros((), device=self.device)
        self._stand_n = 0
        self._last_obs = None
        schedule_cfg = amp_cfg.get("entropy_coef_schedule")
        self.entropy_coef_schedule = None
        if schedule_cfg:
            cfg = dict(schedule_cfg)
            schedule_type = cfg.pop("schedule_type", "adaptive")
            if schedule_type in ("cosine", "linear", "decay"):
                if schedule_type in ("cosine", "linear"):
                    cfg.setdefault("mode", schedule_type)
                self.entropy_coef_schedule = DecayEntropyCoefSchedule(**cfg)
            elif schedule_type == "adaptive":
                self.entropy_coef_schedule = AdaptiveEntropyCoefSchedule(**cfg)
            else:
                raise ValueError(f"Unsupported entropy_coef_schedule type: {schedule_type!r}")
            self.entropy_coef = self.entropy_coef_schedule.entropy_coef()
        penalty_cfg = amp_cfg.get("grad_penalty_schedule")
        self.grad_penalty_schedule = None
        self.grad_penalty_scale = float(amp_cfg["grad_penalty_scale"])
        if penalty_cfg:
            cfg = dict(penalty_cfg)
            cfg.pop("schedule_type", None)
            self.grad_penalty_schedule = AdaptiveEntropyCoefSchedule(**cfg)
            self.grad_penalty_scale = self.grad_penalty_schedule.value
        self._clamp_action_std()

    @staticmethod
    def construct_algorithm(obs, env, cfg: dict, device: str) -> PPOAMP:
        cfg["algorithm"] = resolve_amp_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"]["amp_cfg"]["obs_groups"] = copy.deepcopy(cfg["obs_groups"])
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        command_name = alg.amp_cfg.get("command_name", "twist")
        alg.demo_sampler = env.unwrapped.command_manager.get_term(command_name).sample_amp_demo
        alg._disc_symmetry_env = env
        return alg

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        disc_obs = self.amp_discriminator.get_disc_obs(obs)
        if "final_obs" in extras:
            final_obs = extras["final_obs"]
            mask = dones.to(disc_obs.device).bool().reshape(-1, 1, 1)
            final_disc_obs = self.amp_discriminator.get_disc_obs(final_obs).to(disc_obs.device)
            disc_obs = torch.where(mask, final_disc_obs, disc_obs)
        self.style_rewards, self.disc_score = self.amp_discriminator.predict_style_reward(
            disc_obs, dt=self.amp_cfg["step_dt"]
        )
        # Standing is a task-pose target. It is not a style sample or a style reward.
        n = disc_obs.shape[0]
        style_skip = self._standing_flag(extras.get("amp_skip_style"), n)
        disc_skip = style_skip | self._standing_flag(extras.get("amp_skip_disc"), n)
        amp_cmd = extras.get("amp_cmd")
        if amp_cmd is None:
            raise KeyError("PPOAMP requires extras['amp_cmd'] aligned with disc_obs.")
        amp_cmd = amp_cmd.to(device=self.device, dtype=disc_obs.dtype)
        self.style_rewards = self.style_rewards.masked_fill(style_skip, 0.0)
        self.rewards_lerp = self.amp_discriminator.lerp_reward(rewards, self.style_rewards)
        self.disc_obs_buffer.append(disc_obs)
        self.disc_cmd_buffer.append(amp_cmd)
        self.disc_skip_buffer.append(disc_skip)
        self._stand_sum += disc_skip.sum()
        self._stand_n += int(disc_skip.numel())
        self._last_obs = obs.detach()
        # Episode extras keep the per-step AMP rewards. They are not also returned as losses.
        log_key = "episode" if "episode" in extras else "log"
        extras[log_key] = dict(extras.get(log_key, {}))
        extras[log_key].update(
            {
                "AMP/task_reward": rewards.mean().detach(),
                "AMP/style_reward": self.style_rewards.mean().detach(),
                "AMP/mixed_reward": self.rewards_lerp.mean().detach(),
            }
        )
        super().process_env_step(obs, self.rewards_lerp, dones, extras)

    def update(self) -> dict[str, float]:
        # Discriminator gradients do not depend on PPO gradients. Keeping its update separate
        # preserves the shared PPO/symmetry/RND implementation and the same rollout rewards.
        metrics = super().update()
        self._clamp_action_std()
        metrics.update(self._update_discriminator())
        needs_signal = isinstance(self.entropy_coef_schedule, AdaptiveEntropyCoefSchedule) or (
            self.grad_penalty_schedule is not None
        )
        signal = self._synced_disc_score(metrics["amp/disc_score"]) if needs_signal else 0.0
        if self.entropy_coef_schedule is not None:
            self.entropy_coef_schedule.update(signal)
            self.entropy_coef = self.entropy_coef_schedule.entropy_coef()
            metrics["amp/entropy_coef"] = float(self.entropy_coef)
        if self.grad_penalty_schedule is not None:
            self.grad_penalty_schedule.update(signal)
            self.grad_penalty_scale = self.grad_penalty_schedule.value
        if self._last_obs is not None and isinstance(self._raw_actor.mlp, MoeLayer):
            with torch.no_grad():
                stats = self._raw_actor.mlp.gate_stats(self._raw_actor.get_latent(self._last_obs))
            metrics.update({f"moe/actor/{key}": value for key, value in stats.items()})
        return metrics

    def _standing_flag(self, value, n: int) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device, dtype=torch.bool).reshape(-1)
        return torch.zeros(n, dtype=torch.bool, device=self.device)

    def _update_discriminator(self) -> dict[str, float]:
        batches = self.disc_obs_buffer.aligned_mini_batches(
            (self.disc_cmd_buffer, self.disc_skip_buffer),
            self.storage.num_transitions_per_env,
            self.num_mini_batches,
            self.num_learning_epochs,
        )
        totals = torch.zeros(4, device=self.device)
        updates = 0
        for policy_obs, pol_cmd, skip in batches:
            keep = ~skip.reshape(-1).bool()
            if int(keep.sum()) == 0:
                continue
            policy_obs = policy_obs[keep]
            pol_cmd = pol_cmd[keep]
            with torch.no_grad():
                demo_obs = self.demo_sampler(pol_cmd)
                if self.disc_symmetry_func is not None:
                    policy_obs = torch.cat(
                        (policy_obs, self.disc_symmetry_func(self._disc_symmetry_env, policy_obs)), dim=0
                    )
                    demo_obs = torch.cat(
                        (demo_obs, self.disc_symmetry_func(self._disc_symmetry_env, demo_obs)), dim=0
                    )
                policy_obs_norm = self.amp_discriminator.normalize_disc_obs(policy_obs)
                demo_obs_norm = self.amp_discriminator.normalize_disc_obs(demo_obs)
            batch_size = policy_obs.shape[0]
            policy_score = self.amp_discriminator(policy_obs_norm.reshape(batch_size, -1))
            demo_score = self.amp_discriminator(demo_obs_norm.reshape(batch_size, -1))
            if self.loss_type == LossType.GAN:
                loss = 0.5 * (
                    nn.functional.binary_cross_entropy_with_logits(policy_score, torch.zeros_like(policy_score))
                    + nn.functional.binary_cross_entropy_with_logits(demo_score, torch.ones_like(demo_score))
                )
            elif self.loss_type == LossType.LSGAN:
                loss = 0.5 * (
                    nn.functional.mse_loss(policy_score, -torch.ones_like(policy_score))
                    + nn.functional.mse_loss(demo_score, torch.ones_like(demo_score))
                )
            else:
                loss = policy_score.mean() - demo_score.mean()
            penalty = self.amp_discriminator.compute_grad_penalty(
                demo_obs_norm.reshape(batch_size, -1), self.grad_penalty_scale
            )
            self.disc_optimizer.zero_grad()
            (loss + penalty).backward()
            if self.is_multi_gpu:
                self._reduce_discriminator_gradients()
            nn.utils.clip_grad_norm_(self.amp_discriminator.parameters(), self.disc_max_grad_norm)
            self.disc_optimizer.step()
            # Fit the scale on raw policy and demonstration frames together.
            self.amp_discriminator.update_normalization(torch.cat((policy_obs, demo_obs), dim=0))
            totals += torch.stack((loss.detach(), penalty.detach(), policy_score.detach().mean(), demo_score.detach().mean()))
            updates += 1
        names = ("amp/disc_loss", "amp/disc_grad_penalty", "amp/disc_score", "amp/disc_demo_score")
        metrics = dict(zip(names, (totals / max(updates, 1)).tolist()))
        standing = (self._stand_sum / max(self._stand_n, 1)).item() if self._stand_n else 0.0
        self._stand_sum.zero_()
        self._stand_n = 0
        metrics["amp/standing_fraction"] = standing
        return metrics

    def train_mode(self) -> None:
        super().train_mode()
        self.amp_discriminator.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.amp_discriminator.eval()

    def save(self) -> dict:
        saved = dict(
            super().save(),
            amp_discriminator_state_dict=self.amp_discriminator.state_dict(),
            amp_discriminator_optimizer_state_dict=self.disc_optimizer.state_dict(),
        )
        if self.entropy_coef_schedule is not None:
            saved["entropy_coef_schedule"] = self.entropy_coef_schedule.state_dict()
        if self.grad_penalty_schedule is not None:
            saved["grad_penalty_schedule"] = self.grad_penalty_schedule.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("amp", False):
            self.amp_discriminator.load_state_dict(loaded_dict["amp_discriminator_state_dict"], strict=strict)
            if load_cfg is None or load_cfg.get("optimizer", False):
                self.disc_optimizer.load_state_dict(loaded_dict["amp_discriminator_optimizer_state_dict"])
        if self.entropy_coef_schedule is not None:
            if "entropy_coef_schedule" in loaded_dict:
                self.entropy_coef_schedule.load_state_dict(loaded_dict["entropy_coef_schedule"])
            elif isinstance(self.entropy_coef_schedule, DecayEntropyCoefSchedule) and "iter" in loaded_dict:
                self.entropy_coef_schedule.step = int(loaded_dict["iter"])
            self.entropy_coef = self.entropy_coef_schedule.entropy_coef()
        if self.grad_penalty_schedule is not None and "grad_penalty_schedule" in loaded_dict:
            self.grad_penalty_schedule.load_state_dict(loaded_dict["grad_penalty_schedule"])
            self.grad_penalty_scale = self.grad_penalty_schedule.value
        self._clamp_action_std()
        return load_iteration

    def broadcast_parameters(self) -> None:
        super().broadcast_parameters()
        state = [self.amp_discriminator.state_dict()]
        torch.distributed.broadcast_object_list(state, src=0)
        self.amp_discriminator.load_state_dict(state[0])

    def _synced_disc_score(self, score: float) -> float:
        signal = torch.tensor(score, device=self.device)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(signal, op=torch.distributed.ReduceOp.SUM)
            signal = signal / self.gpu_world_size
        return float(signal)

    def _clamp_action_std(self) -> None:
        """Keep the learned action std inside the distribution range.

        Forward-time clamping drops the gradient once the parameter leaves the
        range, so the parameter itself is clamped after every optimizer step.
        """
        distribution = getattr(self._raw_actor, "distribution", None)
        if distribution is None or not hasattr(distribution, "std_range"):
            return
        low, high = distribution.std_range
        with torch.no_grad():
            if getattr(distribution, "std_type", None) == "scalar" and hasattr(distribution, "std_param"):
                distribution.std_param.clamp_(low, high)
            elif getattr(distribution, "std_type", None) == "log" and hasattr(distribution, "log_std_param"):
                distribution.log_std_param.clamp_(math.log(low), math.log(high))

    def _reduce_discriminator_gradients(self) -> None:
        for parameter in self.amp_discriminator.parameters():
            if parameter.grad is not None:
                torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
                parameter.grad.div_(self.gpu_world_size)
