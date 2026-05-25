"""
flow_grpo/dense_reward.py
=========================
DenseGRPO: Dense Reward for Flow Matching Model Alignment
"DenseGRPO: From Sparse to Dense Reward for Flow Matching Model Alignment"  (ICLR 2026)

Public API
----------
ode_denoise_to_clean          – ODE denoise an intermediate latent to x̂_{t,0}
decode_latent_to_image        – VAE decode a clean latent to a [0,1] image tensor
compute_trajectory_latent_rewards – R^i_t for every step via ODE  (Eq. 9)
compute_dense_rewards         – ΔR^i_t = R^i_{t-1} − R^i_t          (Eq. 7)
compute_dense_advantages      – per-timestep group normalisation       (Eq. 10)
ExplorationSpaceCalibrator    – adaptive ψ(t) noise calibration        (Alg. 1)

Notation mapping  (paper → code)
---------------------------------
  paper t = T  →  code step_idx = 0  (most noisy)
  paper t = 1  →  code step_idx = T-1
  paper t = 0  →  code step_idx = T  (clean; `next_latents[:, -1]`)
  dense reward at paper-t ↔ code step_idx j = T − t

  ΔR^i_t  =  R^i_{t-1} − R^i_t
           = latent_rewards[:, j+1] − latent_rewards[:, j]   (j = T−t)
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _normalize_ode_step_cap(n_steps: Optional[Union[int, str]]) -> Optional[int]:
    if n_steps is None:
        return None
    if isinstance(n_steps, str):
        if n_steps.lower() in {"t", "full", "all", "none"}:
            return None
        return int(n_steps)
    return int(n_steps)

# ---------------------------------------------------------------------------
# 1.  Single ODE step (deterministic Euler, noise_level = 0)
# ---------------------------------------------------------------------------

def _ode_euler_step(
    scheduler,
    velocity: torch.Tensor,   # [B, C, H, W]  predicted by transformer
    timestep: torch.Tensor,   # [B]  current scheduler timestep
    sample: torch.Tensor,     # [B, C, H, W]  current latent x_t
) -> torch.Tensor:
    """
    One deterministic Euler ODE step from the flow-matching velocity field.

    The SDE sampler `sde_step_with_logprob` with noise_level=0 collapses to:
        x_{t+Δt} = x_t + v(x_t, t) · Δt
    (std_dev_t = 0 so all stochastic terms vanish).

    We compute the deterministic update directly instead of calling the
    log-probability kernel with zero noise, which would otherwise create
    divide-by-zero normal densities that are irrelevant for ODE denoising.
    """
    velocity = velocity.float()
    sample   = sample.float()
    timestep = torch.as_tensor(timestep, device=sample.device)
    if timestep.ndim == 0:
        timestep = timestep.expand(sample.shape[0])
    step_index = [scheduler.index_for_timestep(t) for t in timestep]
    prev_step_index = [step + 1 for step in step_index]
    sigma = scheduler.sigmas[step_index].to(sample.device, sample.dtype)
    sigma_prev = scheduler.sigmas[prev_step_index].to(sample.device, sample.dtype)
    dt = (sigma_prev - sigma).view(-1, *([1] * (sample.ndim - 1)))
    return sample + velocity * dt


# ---------------------------------------------------------------------------
# 2.  Multi-step ODE denoising: x_t  →  x̂_{t,0}
# ---------------------------------------------------------------------------

@torch.no_grad()
def ode_denoise_to_clean(
    latent_xt: torch.Tensor,              # [B, C, H, W]  noisy latent at step_idx
    step_idx: int,                         # 0-based; 0 = most noisy, T-1 = least noisy
    scheduler,                             # FlowMatchEulerDiscreteScheduler (already configured)
    transformer,                           # unwrapped SD3 / FLUX transformer
    prompt_embeds: torch.Tensor,           # [B, seq, d]
    pooled_prompt_embeds: torch.Tensor,    # [B, d_pool]
    use_cfg: bool = False,
    guidance_scale: float = 1.0,
    neg_prompt_embeds: Optional[torch.Tensor] = None,    # [B, seq, d]
    neg_pooled_embeds: Optional[torch.Tensor] = None,    # [B, d_pool]
    compute_dtype: torch.dtype = torch.float16,
    n_steps: Optional[int] = None,         # ← max ODE steps; None = all remaining (n=t)
) -> torch.Tensor:
    """
    Deterministically denoise x_t (at denoising step `step_idx`) to the
    predicted clean image latent x̂_{t,0}.

    Implements Eq. 8:
        x̂^i_{t,0} = ODE_n(x^i_t, c)

    with n = (T − step_idx) remaining ODE steps (i.e. n = t in paper notation
    when the paper counts steps t from T down to 0).

    Args
    ----
    latent_xt       : Intermediate noisy latent.
    step_idx        : Index into `scheduler.timesteps`; 0 = first/most-noisy step.
    scheduler       : Pre-configured diffusion scheduler sharing `timesteps`
                      with the SDE sampling loop in `pipeline_with_logprob`.
    transformer     : Flow-matching transformer (unwrapped for PEFT compat.).
    prompt_embeds   : Positive text conditioning [B, seq, d].
    pooled_prompt_embeds : Pooled text conditioning [B, d_pool].
    use_cfg         : Apply Classifier-Free Guidance.
    guidance_scale  : CFG scale (ignored when use_cfg=False).
    neg_*           : Negative conditioning tensors (required when use_cfg=True).
    compute_dtype   : Mixed-precision dtype for the transformer forward pass.

    Returns
    -------
    x̂_{t,0} : [B, C, H, W]  clean latent (float32)
    """
    x = latent_xt.clone().float()

    # timesteps[step_idx:] are the remaining steps to run
    all_remaining = scheduler.timesteps[step_idx:]
    # Limit to n_steps if specified (paper Fig. 6c: n=2 is a good tradeoff)
    n_steps = _normalize_ode_step_cap(n_steps)
    if n_steps is not None:
        all_remaining = all_remaining[:n_steps]
    remaining_timesteps = all_remaining

    for t in remaining_timesteps:
        t_batch = t.unsqueeze(0).expand(x.shape[0]).to(x.device)

        with torch.autocast(device_type=x.device.type, dtype=compute_dtype,
                            enabled=(compute_dtype != torch.float32)):
            if use_cfg and neg_prompt_embeds is not None:
                # Double the batch for CFG
                x_in    = torch.cat([x, x], dim=0)
                t_in    = torch.cat([t_batch, t_batch], dim=0)
                enc_in  = torch.cat([neg_prompt_embeds, prompt_embeds], dim=0)
                pool_in = torch.cat([neg_pooled_embeds, pooled_prompt_embeds], dim=0)

                noise_pred = transformer(
                    hidden_states=x_in,
                    timestep=t_in,
                    encoder_hidden_states=enc_in,
                    pooled_projections=pool_in,
                    return_dict=False,
                )[0]
                uncond, cond = noise_pred.chunk(2)
                noise_pred = uncond + guidance_scale * (cond - uncond)
            else:
                noise_pred = transformer(
                    hidden_states=x,
                    timestep=t_batch,
                    encoder_hidden_states=prompt_embeds,
                    pooled_projections=pooled_prompt_embeds,
                    return_dict=False,
                )[0]

        x = _ode_euler_step(scheduler, noise_pred.float(), t_batch, x)

    return x  # [B, C, H, W]  float32


# ---------------------------------------------------------------------------
# 3.  VAE decode: latent → normalised image
# ---------------------------------------------------------------------------

@torch.no_grad()
def decode_latent_to_image(
    latent: torch.Tensor,   # [B, C, H, W]
    vae,
) -> torch.Tensor:
    """
    Decode a (clean) flow-matching latent to a uint8-range image tensor.

    The SD3 VAE convention is:
        image = vae.decode( latent / scaling_factor + shift_factor )

    Returns
    -------
    image : [B, 3, H', W']  float32, range [0, 1]
    """
    latent = latent.to(vae.dtype)
    latent = (latent / vae.config.scaling_factor) + vae.config.shift_factor
    image  = vae.decode(latent, return_dict=False)[0]
    image  = (image * 0.5 + 0.5).clamp(0.0, 1.0)
    return image.float()


@torch.no_grad()
def decode_flux_packed_latent_to_image(
    pipeline,
    latent: torch.Tensor,   # [B, seq, C]
    height: int,
    width: int,
) -> torch.Tensor:
    """Decode a packed FLUX latent trajectory state to a [0, 1] image tensor."""
    latent = pipeline._unpack_latents(latent, height, width, pipeline.vae_scale_factor)
    return decode_latent_to_image(latent, pipeline.vae)


def apply_temporal_reward_mask(
    dense_rewards: torch.Tensor,
    mask_steps: int = 0,
) -> torch.Tensor:
    """
    Force early, high-noise dense rewards to zero.

    This is an optional VCDR-style guard for reward models that are unreliable
    on very early ODE projections. `mask_steps` counts from the first sampled
    denoising step, i.e. step 0 is the most noisy state.
    """
    if mask_steps <= 0:
        return dense_rewards
    masked = dense_rewards.clone()
    masked[:, : min(mask_steps, masked.shape[1])] = 0
    return masked


# ---------------------------------------------------------------------------
# 4.  Full trajectory latent reward computation   (Eq. 9)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_trajectory_latent_rewards(
    all_latents: torch.Tensor,              # [B, T+1, C, H, W]
    scheduler,
    transformer,
    vae,
    reward_fn: Callable,
    prompt_embeds: torch.Tensor,            # [B, seq, d]
    pooled_prompt_embeds: torch.Tensor,     # [B, d_pool]
    prompts: List[str],
    prompt_metadata: List[dict],
    use_cfg: bool = False,
    guidance_scale: float = 1.0,
    neg_prompt_embeds: Optional[torch.Tensor] = None,
    neg_pooled_embeds: Optional[torch.Tensor] = None,
    compute_dtype: torch.dtype = torch.float16,
    n_ode_steps: Optional[int] = None,      # ← None = n=t (paper's best); 2 is good tradeoff
) -> torch.Tensor:
    """
    Compute ODE-based latent rewards R^i_t for every step in one trajectory.

    Paper Eq. 9:  R^i_t  ≜  R^i_{t,0}  =  R( ODE_n(x^i_t, c), c )

    Layout of `all_latents`
    -----------------------
    all_latents[:, 0]   = x_T  (pure noise, paper's t = T)
    all_latents[:, j]   = x_{T−j}  (after j denoising steps)
    all_latents[:, T]   = x_0  (clean generated image, paper's t = 0)

    For the terminal step (j = T) no ODE is needed—the latent is already
    clean, so we decode and score it directly.

    Returns
    -------
    latent_rewards : [B, T+1]  float32
        latent_rewards[:, j]  = R( ODE(x_{T−j}) )   for j = 0 .. T−1
        latent_rewards[:, T]  = R( x_0 )              terminal reward
    """
    B, T_plus_1, C, H, W = all_latents.shape
    T      = T_plus_1 - 1
    device = all_latents.device

    latent_rewards = torch.zeros(B, T_plus_1, device=device, dtype=torch.float32)
    transformer.eval()

    # ------------------------------------------------------------------ #
    # Step T (paper t = 0): terminal reward — direct decode, no ODE      #
    # ------------------------------------------------------------------ #
    clean_latent = all_latents[:, T]                       # [B, C, H, W]
    clean_image  = decode_latent_to_image(clean_latent, vae)
    term_dict, _ = reward_fn(clean_image, prompts, prompt_metadata, only_strict=True)
    latent_rewards[:, T] = torch.as_tensor(
        term_dict["avg"], device=device, dtype=torch.float32
    )
    logger.debug("Step %d (terminal): reward mean = %.4f", T, latent_rewards[:, T].mean())

    # ------------------------------------------------------------------ #
    # Steps T−1 … 0: ODE-denoise each latent then score                  #
    # ------------------------------------------------------------------ #
    for j in range(T - 1, -1, -1):
        latent_j = all_latents[:, j]   # [B, C, H, W]

        clean_j = ode_denoise_to_clean(
            latent_xt=latent_j,
            step_idx=j,
            scheduler=scheduler,
            transformer=transformer,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            use_cfg=use_cfg,
            guidance_scale=guidance_scale,
            neg_prompt_embeds=neg_prompt_embeds,
            neg_pooled_embeds=neg_pooled_embeds,
            compute_dtype=compute_dtype,
            n_steps=n_ode_steps,             # ← pass through ODE step cap
        )   # [B, C, H, W]

        image_j = decode_latent_to_image(clean_j, vae)
        r_dict, _ = reward_fn(image_j, prompts, prompt_metadata, only_strict=True)
        latent_rewards[:, j] = torch.as_tensor(
            r_dict["avg"], device=device, dtype=torch.float32
        )
        logger.debug(
            "Step %d/%d: latent reward mean = %.4f", j, T,
            latent_rewards[:, j].mean().item()
        )

    return latent_rewards   # [B, T+1]


@torch.no_grad()
def ode_denoise_flux_to_clean(
    latent_xt: torch.Tensor,              # [B, seq, C]
    step_idx: int,
    scheduler,
    transformer,
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    image_ids: torch.Tensor,              # [seq, 3] or [B, seq, 3]
    text_ids: Optional[torch.Tensor] = None,
    guidance_scale: float = 1.0,
    compute_dtype: torch.dtype = torch.bfloat16,
    n_steps: Optional[int] = None,
) -> torch.Tensor:
    """Deterministically denoise a packed FLUX latent to its clean estimate."""
    x = latent_xt.clone().float()
    remaining_timesteps = scheduler.timesteps[step_idx:]
    n_steps = _normalize_ode_step_cap(n_steps)
    if n_steps is not None:
        remaining_timesteps = remaining_timesteps[:n_steps]

    if image_ids.ndim == 3:
        image_ids = image_ids[0]
    if text_ids is None:
        text_ids = torch.zeros(
            prompt_embeds.shape[1], 3, device=x.device, dtype=prompt_embeds.dtype
        )
    elif text_ids.ndim == 3:
        text_ids = text_ids[0]

    for t in remaining_timesteps:
        t_batch = t.expand(x.shape[0]).to(x.device)
        guidance = None
        if getattr(transformer.config, "guidance_embeds", False):
            guidance = torch.full(
                [x.shape[0]], guidance_scale, device=x.device, dtype=torch.float32
            )

        with torch.autocast(
            device_type=x.device.type,
            dtype=compute_dtype,
            enabled=(compute_dtype != torch.float32),
        ):
            velocity = transformer(
                hidden_states=x.to(prompt_embeds.dtype),
                timestep=t_batch.to(x.dtype) / 1000,
                guidance=guidance,
                pooled_projections=pooled_prompt_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids.to(device=x.device, dtype=prompt_embeds.dtype),
                img_ids=image_ids.to(device=x.device, dtype=prompt_embeds.dtype),
                return_dict=False,
            )[0]

        x = _ode_euler_step(scheduler, velocity.float(), t_batch, x)

    return x


@torch.no_grad()
def compute_flux_trajectory_latent_rewards(
    all_latents: torch.Tensor,              # [B, T+1, seq, C]
    pipeline,
    transformer,
    reward_fn: Callable,
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    image_ids: torch.Tensor,
    text_ids: Optional[torch.Tensor],
    prompts: List[str],
    prompt_metadata: List[dict],
    height: int,
    width: int,
    guidance_scale: float = 1.0,
    compute_dtype: torch.dtype = torch.bfloat16,
    n_ode_steps: Optional[int] = None,
) -> torch.Tensor:
    """Compute DenseGRPO latent rewards for packed FLUX trajectories."""
    B, T_plus_1, _seq, _channels = all_latents.shape
    T = T_plus_1 - 1
    device = all_latents.device

    latent_rewards = torch.zeros(B, T_plus_1, device=device, dtype=torch.float32)
    transformer.eval()

    clean_latent = all_latents[:, T]
    clean_image = decode_flux_packed_latent_to_image(pipeline, clean_latent, height, width)
    term_dict, _ = reward_fn(clean_image, prompts, prompt_metadata, only_strict=True)
    latent_rewards[:, T] = torch.as_tensor(
        term_dict["avg"], device=device, dtype=torch.float32
    )

    for j in range(T - 1, -1, -1):
        clean_j = ode_denoise_flux_to_clean(
            latent_xt=all_latents[:, j],
            step_idx=j,
            scheduler=pipeline.scheduler,
            transformer=transformer,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            image_ids=image_ids,
            text_ids=text_ids,
            guidance_scale=guidance_scale,
            compute_dtype=compute_dtype,
            n_steps=n_ode_steps,
        )
        image_j = decode_flux_packed_latent_to_image(pipeline, clean_j, height, width)
        r_dict, _ = reward_fn(image_j, prompts, prompt_metadata, only_strict=True)
        latent_rewards[:, j] = torch.as_tensor(
            r_dict["avg"], device=device, dtype=torch.float32
        )

    return latent_rewards


# ---------------------------------------------------------------------------
# 5.  Dense reward gains   ΔR^i_t = R^i_{t−1} − R^i_t   (Eq. 7)
# ---------------------------------------------------------------------------

def compute_dense_rewards(
    latent_rewards: torch.Tensor,   # [B, T+1]
) -> torch.Tensor:
    """
    Compute step-wise dense reward gains (paper Eq. 7).

    Paper:  ΔR^i_t  =  R^i_{t-1} − R^i_t    (reward gained at timestep t)

    Code mapping (j = code index of the BEFORE-step latent; paper t = T − j):
        dense_rewards[:, j]  =  latent_rewards[:, j+1] − latent_rewards[:, j]
                              =  R(ODE(x_{T−j−1})) − R(ODE(x_{T−j}))
                              =  reward gain when denoising step j executes

    Returns
    -------
    dense_rewards : [B, T]  (one entry per denoising step)
    """
    # latent_rewards[:, j+1] - latent_rewards[:, j]  for j = 0 .. T-1
    return latent_rewards[:, 1:] - latent_rewards[:, :-1]   # [B, T]


# ---------------------------------------------------------------------------
# 6.  Dense advantages with per-timestep group normalisation   (Eq. 10)
# ---------------------------------------------------------------------------

def compute_dense_advantages(
    dense_rewards: torch.Tensor,    # [B, T]  (B = N_prompts × G)
    group_size: Optional[int] = None, # G = samples per prompt, used only when group_ids is absent
    group_ids: Optional[Union[np.ndarray, torch.Tensor]] = None,
    adv_clip_max: float = 5.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Per-timestep group-relative advantage normalisation (paper Eq. 10).

    Paper:
        Â^i_t = (ΔR^i_t − mean_G{ΔR^i_t}) / std_G{ΔR^i_t}

    Unlike the sparse case (Eq. 2) where Â^i_t is **identical** for all t,
    here every denoising step has its **own** normalised advantage, enabling
    fine-grained credit assignment.

    `group_ids` should be provided when the sampler may shuffle repeated
    prompt samples. Passing tokenized prompt ids with shape [B, L] is enough.
    If `group_ids` is omitted, the function falls back to contiguous groups of
    size `group_size`, matching the simpler paper notation.

    Returns
    -------
    advantages : [B, T]
    """
    input_is_tensor = torch.is_tensor(dense_rewards)
    device = dense_rewards.device if input_is_tensor else None
    rewards_np = (
        dense_rewards.detach().float().cpu().numpy()
        if input_is_tensor
        else np.asarray(dense_rewards, dtype=np.float32)
    )

    if rewards_np.ndim != 2:
        raise ValueError(f"dense_rewards must be [B, T], got {rewards_np.shape}")

    B, T = rewards_np.shape
    adv_np = np.zeros_like(rewards_np, dtype=np.float32)

    if group_ids is not None:
        ids_np = (
            group_ids.detach().cpu().numpy()
            if torch.is_tensor(group_ids)
            else np.asarray(group_ids)
        )
        if ids_np.shape[0] != B:
            raise ValueError(
                f"group_ids first dimension {ids_np.shape[0]} must match B={B}"
            )
        ids_np = ids_np.reshape(B, -1)
        _, inverse = np.unique(ids_np, axis=0, return_inverse=True)
        group_indices = [np.where(inverse == group_idx)[0] for group_idx in np.unique(inverse)]
    else:
        if group_size is None:
            raise ValueError("Either group_ids or group_size must be provided")
        if B % group_size != 0:
            raise ValueError(
                f"Batch size B={B} must be divisible by group_size={group_size}"
            )
        group_indices = [
            np.arange(start, start + group_size)
            for start in range(0, B, group_size)
        ]

    for idx in group_indices:
        group_rewards = rewards_np[idx]           # [G, T]
        mean_t = group_rewards.mean(axis=0, keepdims=True)
        std_t = group_rewards.std(axis=0, keepdims=True)
        adv_np[idx] = (group_rewards - mean_t) / (std_t + eps)

    if adv_clip_max < float("inf"):
        adv_np = np.clip(adv_np, -adv_clip_max, adv_clip_max)

    adv = torch.as_tensor(adv_np, dtype=torch.float32)
    if input_is_tensor:
        adv = adv.to(device=device)
    return adv


# ---------------------------------------------------------------------------
# 7.  Exploration Space Calibrator   (Algorithm 1)
# ---------------------------------------------------------------------------

class ExplorationSpaceCalibrator:
    """
    Adaptive timestep-specific noise injection ψ(t) for the SDE sampler.

    Implements Algorithm 1 from DenseGRPO (Section 4.2).

    Intuition
    ---------
    * High noise level → more diverse trajectories, but can cause *all* samples
      to receive negative rewards at a timestep (no positive signal → stuck).
    * Low noise level → balanced rewards, but insufficient diversity.
    * Goal: use the *highest feasible* ψ(t) that still keeps rewards balanced.

    Algorithm 1 (per iteration):
        For each timestep t from T down to 1:
            n_pos = #{i : ΔR^i_t > 0}
            n_neg = #{i : ΔR^i_t < 0}
            if |n_pos − n_neg| < ε₁:
                ψ(t) ← ψ(t) + ε₂    # balanced → push diversity higher
            else:
                ψ(t) ← ψ(t) − ε₂    # imbalanced → pull back

    Paper defaults: ε₁ = 2, ε₂ = 0.01, initial ψ = 0.7.

    Index convention
    ----------------
    `self.psi[j]`  corresponds to code step index j  =  paper timestep T − j.
    j = 0  →  paper t = T  (most noisy)
    j = T-1 → paper t = 1  (last step before clean)

    Example usage
    -------------
    >>> cal = ExplorationSpaceCalibrator(num_steps=10)
    >>> cal.update(dense_rewards_np)          # dense_rewards_np: [N, 10]
    >>> noise_levels = cal.get_all_noise_levels()   # list[float] len=10
    """

    def __init__(
        self,
        num_steps: int,
        initial_psi: float = 0.7,
        eps1: float = 2.0,
        eps2: float = 0.01,
        psi_min: float = 0.05,
        psi_max: float = 2.0,
    ):
        self.num_steps = num_steps
        self.eps1      = eps1
        self.eps2      = eps2
        self.psi_min   = psi_min
        self.psi_max   = psi_max

        # ψ(t) as a float32 array, indexed by code step j
        self.psi = np.full(num_steps, fill_value=initial_psi, dtype=np.float32)

        logger.info(
            "ExplorationSpaceCalibrator | T=%d | ψ₀=%.3f | ε₁=%.1f | ε₂=%.4f | "
            "ψ∈[%.2f, %.2f]",
            num_steps, initial_psi, eps1, eps2, psi_min, psi_max,
        )

    # ------------------------------------------------------------------
    def update(self, dense_rewards: np.ndarray) -> None:
        """
        One Algorithm-1 update pass based on observed dense rewards.

        Parameters
        ----------
        dense_rewards : np.ndarray of shape [N, T]
            N = total trajectories collected in this epoch;
            dense_rewards[:, j] = ΔR at code step j.
        """
        N, T = dense_rewards.shape
        if T != self.num_steps:
            raise ValueError(
                f"Expected T={self.num_steps} steps, got {T}"
            )

        # Algorithm 1 lines 9-14: iterate from paper t=T down to t=1
        # In code: j from T-1 down to 0
        for j in range(T - 1, -1, -1):
            rewards_j = dense_rewards[:, j]
            n_pos = int((rewards_j > 0).sum())
            n_neg = int((rewards_j < 0).sum())

            if abs(n_pos - n_neg) < self.eps1:
                # Balanced: nudge towards more exploration
                self.psi[j] = min(self.psi[j] + self.eps2, self.psi_max)
            else:
                # Imbalanced: reduce noise for better reward balance
                self.psi[j] = max(self.psi[j] - self.eps2, self.psi_min)

        logger.debug(
            "ψ updated | mean=%.3f | min=%.3f | max=%.3f",
            self.psi.mean(), self.psi.min(), self.psi.max()
        )

    # ------------------------------------------------------------------
    def get_noise_level(self, step_idx: int) -> float:
        """Return ψ for code step `step_idx`."""
        return float(self.psi[step_idx])

    def get_all_noise_levels(self) -> List[float]:
        """Return ψ(t) as a plain Python list of length T."""
        return self.psi.tolist()

    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Persist ψ(t) array to a .npy file."""
        np.save(path, self.psi)
        logger.info("Saved ψ(t) → %s  (mean=%.3f)", path, float(self.psi.mean()))

    def load(self, path: str) -> None:
        """Load a previously calibrated ψ(t) from a .npy file."""
        loaded = np.load(path)
        if len(loaded) != self.num_steps:
            raise ValueError(
                f"Loaded ψ length {len(loaded)} ≠ num_steps {self.num_steps}"
            )
        self.psi = loaded.astype(np.float32)
        logger.info("Loaded ψ(t) ← %s  (values: %s)", path, self.psi)

    # ------------------------------------------------------------------
    def wandb_log_dict(self, prefix: str = "psi") -> Dict[str, float]:
        """Produce a flat dict suitable for `wandb.log`."""
        d = {f"{prefix}/step_{j:02d}": float(self.psi[j]) for j in range(self.num_steps)}
        d[f"{prefix}/mean"] = float(self.psi.mean())
        d[f"{prefix}/min"]  = float(self.psi.min())
        d[f"{prefix}/max"]  = float(self.psi.max())
        return d
