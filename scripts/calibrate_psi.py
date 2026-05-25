#!/usr/bin/env python3
"""
Standalone calibration of ψ(t) per Algorithm 1 (DenseGRPO paper).
Run BEFORE training:
    python scripts/calibrate_psi.py --config config/grpo.py:densegrpo_pickscore_sd3
"""
import torch
import os
import json
from absl import app, flags
from accelerate import Accelerator
from ml_collections import config_flags
from diffusers import StableDiffusion3Pipeline
from torch.utils.data import Dataset, DataLoader
from flow_grpo.dense_reward import (
    ExplorationSpaceCalibrator,
    apply_temporal_reward_mask,
    compute_trajectory_latent_rewards,
    compute_dense_rewards,
)
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
import flow_grpo.rewards
import tqdm

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/grpo.py", "Training configuration.")


class TextPromptDataset(Dataset):
    def __init__(self, dataset, split="train"):
        with open(os.path.join(dataset, f"{split}.txt"), "r", encoding="utf-8") as f:
            self.prompts = [line.strip() for line in f]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {}}

    @staticmethod
    def collate_fn(examples):
        return [e["prompt"] for e in examples], [e["metadata"] for e in examples]


class GenevalPromptDataset(Dataset):
    def __init__(self, dataset, split="train"):
        with open(os.path.join(dataset, f"{split}_metadata.jsonl"), "r", encoding="utf-8") as f:
            self.metadatas = [json.loads(line) for line in f]
        self.prompts = [item["prompt"] for item in self.metadatas]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": self.metadatas[idx]}

    @staticmethod
    def collate_fn(examples):
        return [e["prompt"] for e in examples], [e["metadata"] for e in examples]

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

    print(f"Calibrating for {config.dense_reward.calibration_iters} iterations...")
    
    def encode(prompts):
        with torch.no_grad():
            prompt_embeds, pooled_prompt_embeds = encode_prompt(
                [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3],
                [pipeline.tokenizer, pipeline.tokenizer_2, pipeline.tokenizer_3],
                prompts, 128
            )
            return prompt_embeds.to(accelerator.device), pooled_prompt_embeds.to(accelerator.device)

    if config.prompt_fn == "geneval":
        dataset = GenevalPromptDataset(config.dataset, "train")
        collate_fn = GenevalPromptDataset.collate_fn
    else:
        dataset = TextPromptDataset(config.dataset, "train")
        collate_fn = TextPromptDataset.collate_fn
    dataloader = DataLoader(
        dataset,
        batch_size=config.sample.train_batch_size,
        shuffle=True,
        num_workers=1,
        collate_fn=collate_fn,
        drop_last=True,
    )
    data_iter = iter(dataloader)

    for iteration in tqdm.trange(config.dense_reward.calibration_iters, desc="Calibrating ψ(t)"):
        try:
            prompts, prompt_metadata = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            prompts, prompt_metadata = next(data_iter)

        cal_embeds, cal_pooled = encode(prompts)
        neg_embeds, neg_pooled = encode([""] * len(prompts))

        with torch.no_grad():
            _, latents, _ = pipeline_with_logprob(
                pipeline,
                prompt_embeds=cal_embeds,
                pooled_prompt_embeds=cal_pooled,
                negative_prompt_embeds=neg_embeds,
                negative_pooled_prompt_embeds=neg_pooled,
                noise_level_schedule=calibrator.get_all_noise_levels(),
                num_inference_steps=config.sample.num_steps,
                guidance_scale=config.sample.guidance_scale,
                height=config.resolution,
                width=config.resolution,
                output_type="pt",
            )
        
        latents_t = torch.stack(latents, dim=1)
        lat_rewards = compute_trajectory_latent_rewards(
            all_latents=latents_t,
            scheduler=pipeline.scheduler,
            transformer=pipeline.transformer,
            vae=pipeline.vae,
            reward_fn=reward_fn,
            prompt_embeds=cal_embeds,
            pooled_prompt_embeds=cal_pooled,
            prompts=prompts,
            prompt_metadata=prompt_metadata,
            use_cfg=config.train.cfg,
            guidance_scale=config.sample.guidance_scale,
            neg_prompt_embeds=neg_embeds,
            neg_pooled_embeds=neg_pooled,
            compute_dtype=pipeline.text_encoder.dtype,
            n_ode_steps=config.dense_reward.ode_num_steps,
        )
        dense_rw = apply_temporal_reward_mask(
            compute_dense_rewards(lat_rewards),
            mask_steps=getattr(config.dense_reward, "mask_steps", 0),
        )
        
        gathered = accelerator.gather(dense_rw).cpu().numpy()
        if accelerator.is_main_process:
            calibrator.update(gathered)
        psi_tensor = torch.tensor(
            calibrator.get_all_noise_levels()
            if accelerator.is_main_process
            else [0.0] * config.sample.num_steps,
            device=accelerator.device,
            dtype=torch.float32,
        )
        psi_tensor = accelerator.broadcast(psi_tensor, from_process=0)
        calibrator.psi = psi_tensor.cpu().numpy()

    if accelerator.is_main_process:
        calibrator.save(config.dense_reward.psi_save_path)
        print(f"Saved ψ(t) → {config.dense_reward.psi_save_path}")
        print(f"Final schedule: {calibrator.psi.tolist()}")

if __name__ == "__main__":
    app.run(main)
