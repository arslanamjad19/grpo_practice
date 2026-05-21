#!/usr/bin/env python3
"""
Standalone calibration of ψ(t) per Algorithm 1 (DenseGRPO paper).
Run BEFORE training:
    python scripts/calibrate_psi.py --config config/grpo.py:densegrpo_pickscore_sd3
"""
import torch
from absl import app, flags
from accelerate import Accelerator
from ml_collections import config_flags
from diffusers import StableDiffusion3Pipeline
from flow_grpo.dense_reward import (
    ExplorationSpaceCalibrator,
    compute_trajectory_latent_rewards,
    compute_dense_rewards,
)
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
import flow_grpo.rewards
import tqdm

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/grpo.py", "Training configuration.")

def main(_):
    config = FLAGS.config
    accelerator = Accelerator(mixed_precision=config.mixed_precision)
    
    # Load pipeline (no LoRA for calibration)
    pipeline = StableDiffusion3Pipeline.from_pretrained(config.pretrained.model)
    pipeline.to(accelerator.device)
    pipeline.transformer.eval()
    pipeline.transformer.requires_grad_(False)

    reward_fn = getattr(flow_grpo.rewards, 'multi_score')(
        accelerator.device, config.reward_fn
    )

    if not hasattr(config, "dense_reward") or not getattr(config.dense_reward, "enabled", False):
        print("Dense reward is not enabled in config. Exiting.")
        return

    calibrator = ExplorationSpaceCalibrator(
        num_steps=config.sample.num_steps,
        initial_psi=config.dense_reward.psi_init,
        eps1=config.dense_reward.psi_eps1,
        eps2=config.dense_reward.psi_eps2,
        psi_min=config.dense_reward.psi_min,
        psi_max=config.dense_reward.psi_max,
    )

    # Simplified text embedding setup for calibration using dummy prompts if none provided
    # In a real run, this would be tied to train_sd3.py's TextPromptDataset.
    print(f"Calibrating for {config.dense_reward.calibration_iters} iterations...")
    
    # Simple encode prompt wrapper
    def encode(prompts):
        with torch.no_grad():
            prompt_embeds, pooled_prompt_embeds = flow_grpo.diffusers_patch.train_dreambooth_lora_sd3.encode_prompt(
                [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3],
                [pipeline.tokenizer, pipeline.tokenizer_2, pipeline.tokenizer_3],
                prompts, 128
            )
            return prompt_embeds.to(accelerator.device), pooled_prompt_embeds.to(accelerator.device)

    # Dummy batch of prompts
    prompts = ["A highly detailed photograph of a cat"] * config.sample.train_batch_size
    cal_embeds, cal_pooled = encode(prompts)
    neg_embeds, neg_pooled = encode([""] * config.sample.train_batch_size)

    for iteration in tqdm.trange(config.dense_reward.calibration_iters, desc="Calibrating ψ(t)"):
        with torch.no_grad():
            _, latents, _ = pipeline_with_logprob(
                pipeline,
                prompt_embeds=cal_embeds,
                pooled_prompt_embeds=cal_pooled,
                negative_prompt_embeds=neg_embeds,
                negative_pooled_prompt_embeds=neg_pooled,
                noise_level=calibrator.get_all_noise_levels(),
                num_inference_steps=config.sample.num_steps,
                output_type="pt",
            )
        
        latents_t = torch.stack(latents, dim=1)
        lat_rewards = compute_trajectory_latent_rewards(
            all_latents=latents_t,
            scheduler=pipeline.scheduler,
            transformer=pipeline.transformer,
            vae=pipeline.vae,
            reward_fn=reward_fn,
            prompt_embeds=cal_embeds.float(),
            pooled_prompt_embeds=cal_pooled.float(),
            prompts=prompts,
            prompt_metadata=[{}] * len(prompts),
            compute_dtype=pipeline.text_encoder.dtype,
            n_ode_steps=config.dense_reward.n_ode_steps,
        )
        dense_rw = compute_dense_rewards(lat_rewards)
        
        gathered = accelerator.gather(dense_rw).cpu().numpy()
        if accelerator.is_main_process:
            calibrator.update(gathered)

    if accelerator.is_main_process:
        calibrator.save(config.dense_reward.psi_save_path)
        print(f"Saved ψ(t) → {config.dense_reward.psi_save_path}")
        print(f"Final schedule: {calibrator.psi.tolist()}")

if __name__ == "__main__":
    app.run(main)
