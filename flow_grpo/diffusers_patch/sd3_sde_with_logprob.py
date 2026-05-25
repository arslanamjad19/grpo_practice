# Copied from https://github.com/kvablack/ddpo-pytorch/blob/main/ddpo_pytorch/diffusers_patch/ddim_with_logprob.py
# We adapt it from flow to flow matching.

import math
from typing import Optional, Union
import torch

from diffusers.utils.torch_utils import randn_tensor
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler


def _noise_level_for_step(noise_level, step_index, reference: torch.Tensor):
    """Return scalar or timestep-specific psi(t), broadcastable to a latent batch."""
    is_schedule = False
    if callable(noise_level):
        values = [noise_level(int(idx)) for idx in step_index]
        noise_level = torch.as_tensor(values, device=reference.device, dtype=reference.dtype)
        is_schedule = True
    elif not torch.is_tensor(noise_level):
        if isinstance(noise_level, (list, tuple)):
            noise_level = torch.as_tensor(noise_level, device=reference.device, dtype=reference.dtype)
            is_schedule = noise_level.numel() > 1
        else:
            return torch.as_tensor(noise_level, device=reference.device, dtype=reference.dtype), is_schedule
    else:
        noise_level = noise_level.to(device=reference.device, dtype=reference.dtype)
        is_schedule = noise_level.numel() > 1

    if noise_level.ndim == 0 or noise_level.numel() == 1:
        return noise_level.reshape(()), False
    if noise_level.ndim > 1:
        return noise_level, False

    index = torch.as_tensor(step_index, device=reference.device, dtype=torch.long)
    flat_noise_level = noise_level.reshape(-1)
    if index.numel() > 0 and int(index.max()) < flat_noise_level.numel():
        # Treat 1-D vectors as timestep schedules. This is the DenseGRPO path.
        # Per-sample noise values should be passed already broadcastable
        # (e.g. [B, 1, 1, ...]) to avoid ambiguity when B == num_steps.
        selected = flat_noise_level[index]
    elif flat_noise_level.numel() == index.numel():
        selected = flat_noise_level
    else:
        raise ValueError(
            f"Cannot index noise_level with {flat_noise_level.numel()} values "
            f"for {index.numel()} samples and step indices {index.tolist()}"
        )
    return selected.view(-1, *([1] * (reference.ndim - 1))), is_schedule


def predict_x0_from_velocity(
    scheduler: FlowMatchEulerDiscreteScheduler,
    model_output: torch.FloatTensor,
    timestep: Union[float, torch.FloatTensor],
    sample: torch.FloatTensor,
) -> torch.FloatTensor:
    """Project a flow-matching state to its clean-data estimate x_0."""
    model_output = model_output.float()
    sample = sample.float()
    timestep = torch.as_tensor(timestep, device=sample.device)
    if timestep.ndim == 0:
        timestep = timestep.expand(sample.shape[0])
    step_index = [scheduler.index_for_timestep(t) for t in timestep]
    sigma = scheduler.sigmas[step_index].to(sample.device, sample.dtype)
    sigma = sigma.view(-1, *([1] * (sample.ndim - 1)))
    return sample - sigma * model_output

def sde_step_with_logprob(
    self: FlowMatchEulerDiscreteScheduler,
    model_output: torch.FloatTensor,
    timestep: Union[float, torch.FloatTensor],
    sample: torch.FloatTensor,
    noise_level: Union[float, torch.FloatTensor] = 0.7,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[torch.Generator] = None,
    sde_type: Optional[str] = 'sde',
    return_sqrt_dt: Optional[bool] = False,
):
    """
    Predict the sample from the previous timestep by reversing the SDE. This function propagates the flow
    process from the learned model outputs (most often the predicted velocity).

    Args:
        model_output (`torch.FloatTensor`):
            The direct output from learned flow model.
        timestep (`float`):
            The current discrete timestep in the diffusion chain.
        sample (`torch.FloatTensor`):
            A current instance of a sample created by the diffusion process.
        generator (`torch.Generator`, *optional*):
            A random number generator.
    """
    # bf16 can overflow here when compute prev_sample_mean, we must convert all variable to fp32
    model_output=model_output.float()
    sample=sample.float()
    if prev_sample is not None:
        prev_sample=prev_sample.float()

    step_index = [self.index_for_timestep(t) for t in timestep]
    prev_step_index = [step+1 for step in step_index]
    sigma = self.sigmas[step_index].view(-1, *([1] * (len(sample.shape) - 1)))
    sigma_prev = self.sigmas[prev_step_index].view(-1, *([1] * (len(sample.shape) - 1)))
    sigma_max = self.sigmas[1].item()
    dt = sigma_prev - sigma

    if sde_type == 'sde':
        # Flow-GRPO uses a uniform scalar "a" multiplied by sqrt(t / (1 - t)).
        # DenseGRPO calibrates a timestep-specific psi(t) and absorbs that
        # factor into psi(t), so vector/callable schedules are used directly.
        psi_t, is_schedule = _noise_level_for_step(noise_level, step_index, sample)
        if is_schedule:
            std_dev_t = psi_t
        else:
            std_dev_t = torch.sqrt(sigma / (1 - torch.where(sigma == 1, sigma_max, sigma))) * psi_t

        # our sde
        prev_sample_mean = sample*(1+std_dev_t**2/(2*sigma)*dt)+model_output*(1+std_dev_t**2*(1-sigma)/(2*sigma))*dt

        if prev_sample is None:
            variance_noise = randn_tensor(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype,
            )
            prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(-1*dt) * variance_noise

        scale = std_dev_t * torch.sqrt(-1 * dt)
        safe_scale = torch.clamp(scale, min=1e-12)
        log_prob = (
            -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (safe_scale**2))
            - torch.log(safe_scale)
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi, device=sample.device)))
        )
        log_prob = torch.where(scale <= 0, torch.zeros_like(log_prob), log_prob)
    
    elif sde_type == 'cps':
        psi_t, _ = _noise_level_for_step(noise_level, step_index, sample)
        std_dev_t = sigma_prev * torch.sin(psi_t * math.pi / 2) # sigma_t in paper
        pred_original_sample = sample - sigma * model_output # predicted x_0 in paper
        noise_estimate = sample + model_output * (1 - sigma) # predicted x_1 in paper
        prev_sample_mean = pred_original_sample * (1 - sigma_prev) + noise_estimate * torch.sqrt(sigma_prev**2 - std_dev_t**2)

        if prev_sample is None:
            variance_noise = randn_tensor(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype,
            )
            prev_sample = prev_sample_mean + std_dev_t * variance_noise

        # remove all constants
        log_prob = -((prev_sample.detach() - prev_sample_mean) ** 2)

    # mean along all but batch dimension
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    
    if return_sqrt_dt:
        return prev_sample, log_prob, prev_sample_mean, std_dev_t, torch.sqrt(-1*dt)
    return prev_sample, log_prob, prev_sample_mean, std_dev_t
