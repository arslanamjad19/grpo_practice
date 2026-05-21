import re

with open("scripts/train_sd3.py", "r") as f:
    code = f.read()

# 1. Imports
code = code.replace(
    "from flow_grpo.dense_reward import compute_trajectory_latent_rewards, compute_dense_rewards",
    "from flow_grpo.dense_reward import (\n    compute_trajectory_latent_rewards,\n    compute_dense_rewards,\n    compute_dense_advantages,\n    ExplorationSpaceCalibrator,\n)"
)

# 2. Calibration phase
calib_code = """
    # ── DenseGRPO: Exploration Space Calibration (Algorithm 1) ──────────────────
    if getattr(config, "dense_reward", None) and config.dense_reward.enabled:
        calibrator = ExplorationSpaceCalibrator(
            num_steps=config.sample.num_steps,
            initial_psi=config.dense_reward.psi_init,
            eps1=config.dense_reward.psi_eps1,
            eps2=config.dense_reward.psi_eps2,
            psi_min=config.dense_reward.psi_min,
            psi_max=config.dense_reward.psi_max,
        )

        if os.path.exists(config.dense_reward.psi_save_path):
            calibrator.load(config.dense_reward.psi_save_path)
            logger.info("Loaded pre-calibrated ψ(t) from %s", config.dense_reward.psi_save_path)
        elif config.dense_reward.calibrate_psi:
            logger.info("Running exploration space calibration (%d iterations)…",
                        config.dense_reward.calibration_iters)

            pipeline.transformer.eval()
            for cal_iter in tqdm(
                range(config.dense_reward.calibration_iters),
                desc="Calibrating ψ(t)",
                disable=not accelerator.is_local_main_process,
            ):
                cal_prompts, cal_meta = next(train_iter)
                cal_embeds, cal_pooled = compute_text_embeddings(
                    cal_prompts, text_encoders, tokenizers,
                    max_sequence_length=128, device=accelerator.device,
                )

                with autocast():
                    with torch.no_grad():
                        _, cal_latents, _ = pipeline_with_logprob(
                            pipeline,
                            prompt_embeds=cal_embeds,
                            pooled_prompt_embeds=cal_pooled,
                            negative_prompt_embeds=sample_neg_prompt_embeds[:len(cal_embeds)],
                            negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds[:len(cal_pooled)],
                            num_inference_steps=config.sample.num_steps,
                            guidance_scale=config.sample.guidance_scale,
                            output_type="pt",
                            height=config.resolution,
                            width=config.resolution,
                            noise_level=calibrator.get_all_noise_levels(),
                        )

                cal_latents_stacked = torch.stack(cal_latents, dim=1)  # [B, T+1, C, H, W]

                cal_lat_rewards = compute_trajectory_latent_rewards(
                    all_latents=cal_latents_stacked,
                    scheduler=pipeline.scheduler,
                    transformer=unwrap_model(transformer, accelerator),
                    vae=pipeline.vae,
                    reward_fn=reward_fn,
                    prompt_embeds=cal_embeds.float(),
                    pooled_prompt_embeds=cal_pooled.float(),
                    prompts=cal_prompts,
                    prompt_metadata=cal_meta,
                    compute_dtype=inference_dtype,
                    n_ode_steps=config.dense_reward.n_ode_steps,
                )  # [B, T+1]

                cal_dense = compute_dense_rewards(cal_lat_rewards)  # [B, T]

                cal_dense_np = accelerator.gather(cal_dense).cpu().numpy()
                if accelerator.is_main_process:
                    calibrator.update(cal_dense_np)

            if accelerator.is_main_process:
                calibrator.save(config.dense_reward.psi_save_path)
            accelerator.wait_for_everyone()
            if not accelerator.is_main_process:
                calibrator.load(config.dense_reward.psi_save_path)

            logger.info("Calibration done. ψ(t): %s", calibrator.psi.tolist())

        noise_level_schedule = calibrator.get_all_noise_levels()
        logger.info("Using DenseGRPO noise_level schedule: %s", noise_level_schedule)
    else:
        calibrator = None
        logger.info("DenseGRPO disabled — using Flow-GRPO sparse reward.")

    while True:"""

code = code.replace("    while True:", calib_code, 1)

# 3. noise_level replacement
code = code.replace(
    "epoch_noise_level = resolve_noise_level(config, config.sample.num_steps, accelerator.device)",
    """if calibrator is not None:
            epoch_noise_level = calibrator.get_all_noise_levels()
        else:
            epoch_noise_level = resolve_noise_level(config, config.sample.num_steps, accelerator.device)"""
)

# 4. Advantages
re_adv = re.compile(r"(# per-prompt mean/std tracking\n\s*if config\.per_prompt_stat_tracking:.*?else:\n\s*advantages = normalize_rewards\(gathered_rewards\['avg'\]\))", re.DOTALL)

adv_replacement = """if calibrator is not None:
            advantages = compute_dense_advantages(
                dense_rewards=torch.as_tensor(gathered_rewards['avg']),
                group_size=config.sample.num_image_per_prompt,
                adv_clip_max=config.train.adv_clip_max if hasattr(config.train, 'adv_clip_max') else 10.0,
            ).cpu().numpy()

            if accelerator.is_main_process:
                calibrator.update(gathered_rewards['avg'])

            psi_tensor = torch.tensor(
                calibrator.get_all_noise_levels() if accelerator.is_main_process else [0]*config.sample.num_steps,
                device=accelerator.device, dtype=torch.float32
            )
            psi_tensor = accelerator.broadcast(psi_tensor, from_process=0)
            calibrator.psi = psi_tensor.cpu().numpy()

            if accelerator.is_main_process:
                wandb.log(calibrator.wandb_log_dict(prefix="psi"), step=global_step)
        else:
            \\1"""

code = re.sub(re_adv, adv_replacement.replace('\\1', r'\1'), code)

with open("scripts/train_sd3.py", "w") as f:
    f.write(code)

print("Modified scripts/train_sd3.py")
