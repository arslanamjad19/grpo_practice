#!/usr/bin/env python3
"""
dense_grpo.py — DenseGRPO vs Flow-GRPO Comparison Pipeline
============================================================
Generates images from both Flow-GRPO (terminal Best-of-N) and DenseGRPO
(dense step-wise Best-of-N) selection strategies, evaluates them on
Compositional Image Generation and Visual Text Rendering tasks, and
produces comparison visualizations analogous to Figures 4 & 5 of:

    "DenseGRPO: Aligning Flow Matching Models via Step-Wise Dense Rewards"
    (ICLR 2026)

Usage
-----
    # Demo with default prompts including "A photo of a black broccoli and a yellow cake"
    python dense_grpo.py --task demo --n_candidates 4

    # GenEval compositional image generation
    python dense_grpo.py --task geneval --num_prompts 10

    # OCR visual text rendering
    python dense_grpo.py --task ocr --num_prompts 10

    # Custom prompt(s)
    python dense_grpo.py --task custom --prompts "A photo of a black broccoli and a yellow cake"
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from diffusers import StableDiffusion3Pipeline

from flow_grpo.dense_reward import (
    ode_denoise_to_clean,
    decode_latent_to_image,
    compute_dense_rewards,
)
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob

# ═══════════════════════════════════════════════════════════════════════════
#  1.  PROMPT LOADING
# ═══════════════════════════════════════════════════════════════════════════

# Paper Figure 5 prompts (one per task)
DEMO_PROMPTS = [
    # Compositional Image Generation (GenEval-style)
    {
        "prompt": "A photo of a black broccoli and a yellow cake",
        "metadata": {
            "tag": "color_attr",
            "include": [
                {"class": "broccoli", "count": 1, "color": "black"},
                {"class": "cake", "count": 1, "color": "yellow"},
            ],
            "prompt": "A photo of a black broccoli and a yellow cake",
        },
        "task_type": "compositional",
    },
    {
        "prompt": "A red cube on top of a blue sphere",
        "metadata": {},
        "task_type": "compositional",
    },
    {
        "prompt": "Ladybug on top of a toadstool",
        "metadata": {},
        "task_type": "compositional",
    },
    # Visual Text Rendering (OCR-style)
    {
        "prompt": 'A modern library interior with sleek, wooden bookshelves and a row of computers along one wall. A sign above the computers reads "Search Catalog Here".',
        "metadata": {},
        "task_type": "text_rendering",
    },
    {
        "prompt": 'A realistic photograph of a wrist tattoo in cursive script reading "Fearless", with the skin slightly tanned and a subtle shadow under the text.',
        "metadata": {},
        "task_type": "text_rendering",
    },
]


def load_prompts(task: str, num_prompts: int = 5, custom_prompts: Optional[List[str]] = None):
    """Load evaluation prompts based on task type."""

    if task == "demo":
        return DEMO_PROMPTS[:num_prompts], "pickscore"

    elif task == "custom":
        if not custom_prompts:
            custom_prompts = ["A photo of a black broccoli and a yellow cake"]
        samples = []
        for p in custom_prompts:
            samples.append({"prompt": p, "metadata": {}, "task_type": "custom"})
        return samples, "pickscore"

    elif task == "geneval":
        path = "dataset/geneval/test_metadata.jsonl"
        if not os.path.exists(path):
            print(f"⚠  GenEval dataset not found at {path}, falling back to demo prompts.")
            return load_prompts("demo", num_prompts)
        samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    samples.append({
                        "prompt": item["prompt"],
                        "metadata": item,
                        "task_type": "compositional",
                    })
        return samples[:num_prompts], "pickscore"

    elif task == "ocr":
        path = "dataset/ocr/test.txt"
        if not os.path.exists(path):
            print(f"⚠  OCR dataset not found at {path}, falling back to demo prompts.")
            return load_prompts("demo", num_prompts)
        samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                prompt = line.strip()
                if prompt:
                    samples.append({
                        "prompt": prompt,
                        "metadata": {},
                        "task_type": "text_rendering",
                    })
        return samples[:num_prompts], "pickscore"

    else:
        return load_prompts("demo", num_prompts)


# ═══════════════════════════════════════════════════════════════════════════
#  2.  REWARD FUNCTION SETUP
# ═══════════════════════════════════════════════════════════════════════════

def setup_reward_fn(metric: str, device: str):
    """Initialize the reward function. Falls back to pickscore if needed."""
    from flow_grpo.rewards import multi_score

    reward_config = {metric: 1.0}

    try:
        reward_fn = multi_score(device, reward_config)
        # Quick smoke test (won't actually run GenEval since it needs server)
        print(f"✓ Reward function initialised: {metric}")
        return reward_fn, metric
    except Exception as e:
        print(f"⚠  Failed to init {metric} reward ({e}), falling back to pickscore.")
        reward_fn = multi_score(device, {"pickscore": 1.0})
        return reward_fn, "pickscore"


# ═══════════════════════════════════════════════════════════════════════════
#  3.  PROMPT ENCODING
# ═══════════════════════════════════════════════════════════════════════════

def encode_prompt(pipe, prompt: str, device: str, dtype: torch.dtype):
    """Encode a single prompt for SD3 (text_encoder_3 disabled)."""
    with torch.no_grad():
        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = pipe.encode_prompt(
            prompt=prompt,
            prompt_2=None,
            prompt_3=None,
            negative_prompt="",
            do_classifier_free_guidance=False,
            device=device,
        )
    return prompt_embeds.to(dtype), pooled_prompt_embeds.to(dtype)


# ═══════════════════════════════════════════════════════════════════════════
#  4.  FLOW-GRPO GENERATION  (Terminal Best-of-N)
# ═══════════════════════════════════════════════════════════════════════════

def flow_grpo_generate(
    pipe, reward_fn, metric: str,
    prompt: str, metadata: dict,
    N: int = 4, T: int = 10,
) -> dict:
    """
    Flow-GRPO inference: generate N candidates, select by terminal reward R(x₀).

    This is the standard approach — no dense reward computation.
    The candidate with the highest final-image reward is selected.
    """
    device = next(pipe.transformer.parameters()).device
    dtype = torch.float16

    prompt_embeds, pooled_embeds = encode_prompt(pipe, prompt, device, dtype)

    best_image = None
    best_reward = -float("inf")
    all_rewards = []

    for i in range(N):
        with torch.no_grad():
            images, latents, log_probs = pipeline_with_logprob(
                pipe,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_embeds,
                num_inference_steps=T,
                guidance_scale=1.0,
                output_type="pt",
                height=512, width=512,
                noise_level=0.0,  # pure ODE (no SDE noise) for clean baseline
            )

        # Decode final image
        final_img_tensor = images[0]  # [3, H, W]
        pil_image = Image.fromarray(
            (final_img_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        )

        # Score terminal image
        r_dict, _ = reward_fn(
            images[0:1] if isinstance(images, torch.Tensor) else torch.stack([final_img_tensor]),
            [prompt], [metadata], only_strict=False,
        )
        reward = float(r_dict[metric][0]) if metric in r_dict else float(r_dict["avg"][0])
        all_rewards.append(reward)

        if reward > best_reward:
            best_reward = reward
            best_image = pil_image

    return {
        "image": best_image,
        "reward": best_reward,
        "all_rewards": all_rewards,
        "method": "Flow-GRPO",
    }


# ═══════════════════════════════════════════════════════════════════════════
#  5.  DENSE-GRPO GENERATION  (Dense Best-of-N)
# ═══════════════════════════════════════════════════════════════════════════

def dense_grpo_generate(
    pipe, reward_fn, metric: str,
    prompt: str, metadata: dict,
    N: int = 4, T: int = 10, n_ode: int = 2,
) -> dict:
    """
    DenseGRPO inference: generate N candidates, compute step-wise dense
    rewards via ODE denoising, select by cumulative dense reward Σₜ ΔRᵢₜ.

    Paper Eq. 7:  ΔRᵢₜ = Rᵢ_{t-1} − Rᵢ_t
    Paper Eq. 9:  Rᵢ_t = R( ODE_n(xᵢ_t, c), c )
    Selection:    argmax_i  Σₜ ΔRᵢₜ
    """
    device = next(pipe.transformer.parameters()).device
    dtype = torch.float16

    prompt_embeds, pooled_embeds = encode_prompt(pipe, prompt, device, dtype)

    candidates = []
    for i in range(N):
        with torch.no_grad():
            images, latents, log_probs = pipeline_with_logprob(
                pipe,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_embeds,
                num_inference_steps=T,
                guidance_scale=1.0,
                output_type="pt",
                height=512, width=512,
                noise_level=0.0,
            )

        all_latents = torch.stack(latents, dim=1)  # [1, T+1, C, H, W]
        latent_rewards = []

        # Compute R^i_t at each step via ODE denoising (Eq. 9)
        for j in range(all_latents.shape[1]):
            latent_j = all_latents[:, j]

            if j == all_latents.shape[1] - 1:
                # Terminal step: latent is already clean
                x_clean = latent_j.float()
            else:
                # ODE denoise intermediate latent to predicted clean image
                x_clean = ode_denoise_to_clean(
                    latent_xt=latent_j.float(),
                    step_idx=j,
                    scheduler=pipe.scheduler,
                    transformer=pipe.transformer,
                    prompt_embeds=prompt_embeds.float(),
                    pooled_prompt_embeds=pooled_embeds.float(),
                    use_cfg=False,
                    compute_dtype=dtype,
                    n_steps=n_ode,
                )

            image_j = decode_latent_to_image(x_clean, pipe.vae)
            r_dict, _ = reward_fn(image_j, [prompt], [metadata], only_strict=False)
            r_val = float(r_dict[metric][0]) if metric in r_dict else float(r_dict["avg"][0])
            latent_rewards.append(r_val)

        # Compute dense rewards: ΔR_t = R_{t-1} - R_t  (Eq. 7)
        latent_rewards_tensor = torch.tensor(latent_rewards).unsqueeze(0)
        dense_rewards_tensor = compute_dense_rewards(latent_rewards_tensor)
        dense_rewards_list = dense_rewards_tensor[0].tolist()

        # Final PIL image
        final_image = Image.fromarray(
            (images[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        )

        candidates.append({
            "image": final_image,
            "terminal_reward": latent_rewards[-1],
            "latent_rewards": latent_rewards,
            "dense_rewards": dense_rewards_list,
            "cumulative_dense": sum(dense_rewards_list),
        })

    # Select by cumulative dense reward
    best_idx = max(range(N), key=lambda i: candidates[i]["cumulative_dense"])
    best = candidates[best_idx]

    return {
        "image": best["image"],
        "reward": best["terminal_reward"],
        "all_rewards": [c["terminal_reward"] for c in candidates],
        "dense_rewards": best["dense_rewards"],
        "latent_rewards": best["latent_rewards"],
        "all_candidates": candidates,
        "method": "DenseGRPO",
    }


# ═══════════════════════════════════════════════════════════════════════════
#  6.  VISUALIZATION: Side-by-Side Comparison Grid (Figure 5 style)
# ═══════════════════════════════════════════════════════════════════════════

def create_comparison_grid(
    results: List[dict], output_path: str, max_prompt_chars: int = 60,
):
    """
    Create a side-by-side comparison grid:
        Column 1: Flow-GRPO image
        Column 2: DenseGRPO image
        Row: one per prompt
    """
    n_prompts = len(results)
    fig_height = max(4.0 * n_prompts, 6.0)
    fig, axes = plt.subplots(n_prompts, 2, figsize=(12, fig_height))

    if n_prompts == 1:
        axes = axes[np.newaxis, :]

    # Color scheme
    colors = {"Flow-GRPO": "#9E9E9E", "DenseGRPO": "#FF6D00"}

    for row_idx, res in enumerate(results):
        prompt = res["prompt"]
        display_prompt = prompt[:max_prompt_chars] + "..." if len(prompt) > max_prompt_chars else prompt

        for col_idx, method in enumerate(["Flow-GRPO", "DenseGRPO"]):
            ax = axes[row_idx, col_idx]
            data = res[method]
            ax.imshow(data["image"])
            ax.set_xticks([])
            ax.set_yticks([])

            reward_val = data["reward"]
            ax.set_xlabel(f"Reward: {reward_val:.4f}", fontsize=10, fontweight="bold",
                          color=colors[method])

            # Coloured border
            for spine in ax.spines.values():
                spine.set_edgecolor(colors[method])
                spine.set_linewidth(3)

            if row_idx == 0:
                ax.set_title(method, fontsize=14, fontweight="bold",
                             color=colors[method], pad=10)

        # Prompt label on the left
        axes[row_idx, 0].set_ylabel(
            f"P{row_idx+1}",
            fontsize=12, fontweight="bold", rotation=0, labelpad=25, va="center",
        )
        # Full prompt as left-side annotation
        fig.text(
            0.01, 1.0 - (row_idx + 0.5) / n_prompts,
            display_prompt,
            fontsize=7, va="center", ha="left",
            fontstyle="italic", color="#555555",
            transform=fig.transFigure,
        )

    fig.suptitle(
        "Flow-GRPO vs DenseGRPO — Qualitative Comparison",
        fontsize=16, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Comparison grid saved → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  7.  VISUALIZATION: Score Comparison Bar Chart
# ═══════════════════════════════════════════════════════════════════════════

def create_score_bar_chart(results: List[dict], output_path: str):
    """Grouped bar chart: Flow-GRPO vs DenseGRPO reward per prompt."""
    n = len(results)
    x = np.arange(n)
    width = 0.35

    fg_scores = [r["Flow-GRPO"]["reward"] for r in results]
    dg_scores = [r["DenseGRPO"]["reward"] for r in results]

    fig, ax = plt.subplots(figsize=(max(8, n * 1.5), 5))

    bars1 = ax.bar(x - width / 2, fg_scores, width, label="Flow-GRPO",
                   color="#9E9E9E", edgecolor="#616161", linewidth=0.8)
    bars2 = ax.bar(x + width / 2, dg_scores, width, label="DenseGRPO",
                   color="#FF6D00", edgecolor="#E65100", linewidth=0.8)

    # Value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

    labels = [f"P{i+1}" for i in range(n)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Reward Score", fontsize=12, fontweight="bold")
    ax.set_title("Flow-GRPO vs DenseGRPO — Reward Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    # Summary annotation
    fg_mean = np.mean(fg_scores)
    dg_mean = np.mean(dg_scores)
    delta = dg_mean - fg_mean
    sign = "+" if delta >= 0 else ""
    ax.text(
        0.98, 0.02,
        f"Mean: Flow-GRPO={fg_mean:.4f}  |  DenseGRPO={dg_mean:.4f}  |  Δ={sign}{delta:.4f}",
        transform=ax.transAxes, fontsize=9, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF3E0", edgecolor="#FF6D00", alpha=0.8),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Score bar chart saved → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  8.  VISUALIZATION: Dense Reward Trajectories
# ═══════════════════════════════════════════════════════════════════════════

def create_trajectory_plot(results: List[dict], output_path: str):
    """Plot per-step latent reward trajectories for DenseGRPO candidates."""
    n_to_plot = min(len(results), 4)  # limit to 4 subplots

    fig, axes = plt.subplots(1, n_to_plot, figsize=(5 * n_to_plot, 4), squeeze=False)

    for idx in range(n_to_plot):
        ax = axes[0, idx]
        res = results[idx]
        prompt = res["prompt"]
        dense_data = res["DenseGRPO"]

        if "all_candidates" in dense_data:
            for ci, cand in enumerate(dense_data["all_candidates"]):
                lr = cand["latent_rewards"]
                steps = list(range(len(lr)))
                is_best = (ci == max(
                    range(len(dense_data["all_candidates"])),
                    key=lambda k: dense_data["all_candidates"][k]["cumulative_dense"]
                ))
                ax.plot(
                    steps, lr,
                    linewidth=3 if is_best else 1,
                    alpha=1.0 if is_best else 0.4,
                    color="#FF6D00" if is_best else "#BDBDBD",
                    label=f"Cand {ci+1}" + (" ★" if is_best else ""),
                )
        elif "latent_rewards" in dense_data:
            lr = dense_data["latent_rewards"]
            ax.plot(range(len(lr)), lr, color="#FF6D00", linewidth=2, label="Selected")

        ax.set_xlabel("Denoising Step", fontsize=10)
        ax.set_ylabel("Latent Reward R(ODE(xₜ))", fontsize=10)
        short_prompt = prompt[:35] + "..." if len(prompt) > 35 else prompt
        ax.set_title(f"P{idx+1}: {short_prompt}", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("DenseGRPO — Latent Reward Trajectories", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Trajectory plot saved → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  9.  RESULTS SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

def print_results_table(results: List[dict], metric: str):
    """Print a formatted comparison table to console."""

    print("\n" + "=" * 80)
    print("  DenseGRPO vs Flow-GRPO — Evaluation Results")
    print("=" * 80)
    print(f"  Metric: {metric}   |   Prompts: {len(results)}")
    print("-" * 80)
    print(f"  {'#':<4} {'Flow-GRPO':>12} {'DenseGRPO':>12} {'Δ':>10}   Prompt")
    print("-" * 80)

    fg_scores = []
    dg_scores = []
    for i, res in enumerate(results):
        fg = res["Flow-GRPO"]["reward"]
        dg = res["DenseGRPO"]["reward"]
        delta = dg - fg
        sign = "+" if delta >= 0 else ""
        short_p = res["prompt"][:45] + "..." if len(res["prompt"]) > 45 else res["prompt"]
        print(f"  P{i+1:<3} {fg:>12.4f} {dg:>12.4f} {sign}{delta:>9.4f}   {short_p}")
        fg_scores.append(fg)
        dg_scores.append(dg)

    print("-" * 80)
    fg_mean = np.mean(fg_scores)
    dg_mean = np.mean(dg_scores)
    delta_mean = dg_mean - fg_mean
    sign = "+" if delta_mean >= 0 else ""
    print(f"  {'Mean':<4} {fg_mean:>12.4f} {dg_mean:>12.4f} {sign}{delta_mean:>9.4f}")
    print("=" * 80)

    return {"flow_grpo_mean": fg_mean, "dense_grpo_mean": dg_mean}


def save_results_json(results: List[dict], summary: dict, output_path: str):
    """Save all results in machine-readable JSON."""
    out = {
        "summary": summary,
        "per_prompt": [],
    }
    for res in results:
        entry = {
            "prompt": res["prompt"],
            "flow_grpo_reward": res["Flow-GRPO"]["reward"],
            "flow_grpo_all_rewards": res["Flow-GRPO"]["all_rewards"],
            "dense_grpo_reward": res["DenseGRPO"]["reward"],
            "dense_grpo_all_rewards": res["DenseGRPO"]["all_rewards"],
        }
        if "dense_rewards" in res["DenseGRPO"]:
            entry["dense_grpo_dense_rewards"] = res["DenseGRPO"]["dense_rewards"]
        if "latent_rewards" in res["DenseGRPO"]:
            entry["dense_grpo_latent_rewards"] = res["DenseGRPO"]["latent_rewards"]
        out["per_prompt"].append(entry)

    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  ✓ Results JSON saved → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  10.  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def run_comparison(
    pipe, reward_fn, metric: str,
    samples: List[dict],
    N: int = 4, T: int = 10, n_ode: int = 2,
    output_dir: str = "outputs/comparison",
):
    """Run the full Flow-GRPO vs DenseGRPO comparison pipeline."""

    os.makedirs(output_dir, exist_ok=True)
    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    results = []

    for idx, sample in enumerate(samples):
        prompt = sample["prompt"]
        metadata = sample["metadata"]

        print(f"\n{'─' * 70}")
        print(f"  Prompt {idx+1}/{len(samples)}: {prompt[:70]}{'...' if len(prompt)>70 else ''}")
        print(f"{'─' * 70}")

        # ── Flow-GRPO: Terminal Best-of-N ──
        print(f"  [Flow-GRPO] Generating {N} candidates (terminal Best-of-N)...")
        t0 = time.time()
        fg_result = flow_grpo_generate(
            pipe, reward_fn, metric, prompt, metadata, N=N, T=T,
        )
        t_fg = time.time() - t0
        print(f"  [Flow-GRPO] Best reward: {fg_result['reward']:.4f}  ({t_fg:.1f}s)")

        # Save Flow-GRPO image
        fg_path = os.path.join(img_dir, f"flowgrpo_prompt_{idx}.png")
        fg_result["image"].save(fg_path)

        # ── DenseGRPO: Dense Best-of-N ──
        print(f"  [DenseGRPO] Generating {N} candidates (dense Best-of-N, n_ode={n_ode})...")
        t0 = time.time()
        dg_result = dense_grpo_generate(
            pipe, reward_fn, metric, prompt, metadata, N=N, T=T, n_ode=n_ode,
        )
        t_dg = time.time() - t0
        print(f"  [DenseGRPO] Best reward: {dg_result['reward']:.4f}  ({t_dg:.1f}s)")

        # Save DenseGRPO image
        dg_path = os.path.join(img_dir, f"densegrpo_prompt_{idx}.png")
        dg_result["image"].save(dg_path)

        results.append({
            "prompt": prompt,
            "metadata": metadata,
            "Flow-GRPO": fg_result,
            "DenseGRPO": dg_result,
        })

        # Free VRAM between prompts
        torch.cuda.empty_cache()

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  11.  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="DenseGRPO vs Flow-GRPO Comparison Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python dense_grpo.py --task demo
  python dense_grpo.py --task geneval --num_prompts 10
  python dense_grpo.py --task ocr --num_prompts 5
  python dense_grpo.py --task custom --prompts "A photo of a black broccoli and a yellow cake"
        """,
    )
    parser.add_argument("--task", type=str, default="demo",
                        choices=["demo", "geneval", "ocr", "custom"],
                        help="Evaluation task (default: demo)")
    parser.add_argument("--num_prompts", type=int, default=5,
                        help="Number of prompts to evaluate (default: 5)")
    parser.add_argument("--n_candidates", type=int, default=4,
                        help="N candidates for Best-of-N selection (default: 4)")
    parser.add_argument("--n_ode", type=int, default=2,
                        help="ODE denoising steps for DenseGRPO (default: 2, paper Fig.6c)")
    parser.add_argument("--T", type=int, default=10,
                        help="Number of denoising steps (default: 10, paper Section 5.1)")
    parser.add_argument("--prompts", type=str, nargs="+", default=None,
                        help="Custom prompt(s) for --task custom")
    parser.add_argument("--output_dir", type=str, default="outputs/comparison",
                        help="Output directory (default: outputs/comparison)")
    parser.add_argument("--model", type=str, default="stabilityai/stable-diffusion-3.5-medium",
                        help="Pretrained SD3 model ID")

    args, unknown = parser.parse_known_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'═' * 70}")
    print(f"  DenseGRPO vs Flow-GRPO Comparison Pipeline")
    print(f"{'═' * 70}")
    print(f"  Task:         {args.task}")
    print(f"  Model:        {args.model}")
    print(f"  Device:       {device}")
    print(f"  Candidates:   N={args.n_candidates}")
    print(f"  Steps:        T={args.T}, n_ode={args.n_ode}")
    print(f"  Output:       {args.output_dir}")
    print(f"{'═' * 70}\n")

    # ── Load prompts ──
    samples, metric = load_prompts(args.task, args.num_prompts, args.prompts)
    print(f"✓ Loaded {len(samples)} prompts for task '{args.task}'")
    for i, s in enumerate(samples):
        print(f"  P{i+1}: {s['prompt'][:70]}{'...' if len(s['prompt'])>70 else ''}")

    # ── Load pipeline ──
    print(f"\n⏳ Loading SD3 pipeline...")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        text_encoder_3=None,
        tokenizer_3=None,
    ).to(device)
    print(f"✓ Pipeline loaded  |  VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ── Setup reward function ──
    reward_fn, metric = setup_reward_fn(metric, device)

    # ── Run comparison ──
    results = run_comparison(
        pipe, reward_fn, metric, samples,
        N=args.n_candidates, T=args.T, n_ode=args.n_ode,
        output_dir=args.output_dir,
    )

    # ── Print results table ──
    summary = print_results_table(results, metric)

    # ── Generate visualizations ──
    print("\n⏳ Generating visualizations...")
    create_comparison_grid(
        results,
        os.path.join(args.output_dir, "comparison_grid.png"),
    )
    create_score_bar_chart(
        results,
        os.path.join(args.output_dir, "score_comparison.png"),
    )
    create_trajectory_plot(
        results,
        os.path.join(args.output_dir, "dense_reward_trajectories.png"),
    )

    # ── Save JSON results ──
    save_results_json(
        results, summary,
        os.path.join(args.output_dir, "results.json"),
    )

    print(f"\n{'═' * 70}")
    print(f"  ✅ Comparison complete! All outputs saved to: {args.output_dir}/")
    print(f"{'═' * 70}")
    print(f"  📊 comparison_grid.png          — Side-by-side images")
    print(f"  📈 score_comparison.png          — Reward bar chart")
    print(f"  📉 dense_reward_trajectories.png — Per-step reward curves")
    print(f"  📋 results.json                  — Machine-readable scores")
    print(f"  🖼  images/                       — Individual generated images")
    print(f"{'═' * 70}\n")


if __name__ == "__main__":
    main()