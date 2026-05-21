#!/usr/bin/env python3
"""
Evaluate checkpoints at regular training steps and plot PickScore / GenEval curves.
Reproduces Figure 4 of DenseGRPO (ICLR 2026).
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import json
from pathlib import Path
from peft import PeftModel
from diffusers import StableDiffusion3Pipeline
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
from flow_grpo.rewards import multi_score
from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt

TASK_CONFIGS = {
    "pickscore": {
        "checkpoints_densegrpo": "outputs/densegrpo_pickscore/checkpoints/",
        "checkpoints_flowgrpo":  "outputs/flowgrpo_pickscore/checkpoints/",
        "eval_steps": list(range(0, 4001, 500)),
        "metric": "pickscore",
        "y_label": "PickScore",
        "reward_fn_config": {"pickscore": 1.0},
        "data_path": "dataset/pickscore/test.txt",
        "data_format": "txt",
    },
    "geneval": {
        "checkpoints_densegrpo": "outputs/densegrpo_geneval/checkpoints/",
        "checkpoints_flowgrpo":  "outputs/flowgrpo_geneval/checkpoints/",
        "eval_steps": list(range(0, 4501, 500)),
        "metric": "geneval",
        "y_label": "GenEval Score",
        "reward_fn_config": {"geneval": 1.0},
        "data_path": "dataset/geneval/test_metadata.jsonl",
        "data_format": "jsonl",
    },
    "ocr": {
        "checkpoints_densegrpo": "outputs/densegrpo_ocr/checkpoints/",
        "checkpoints_flowgrpo":  "outputs/flowgrpo_ocr/checkpoints/",
        "eval_steps": list(range(0, 4501, 500)),
        "metric": "ocr",
        "y_label": "OCR Accuracy",
        "reward_fn_config": {"ocr": 1.0},
        "data_path": "dataset/ocr/test.txt",
        "data_format": "txt",
    },
}

def load_dataset(path, fmt):
    """Loads the dataset into a list of dicts `{'prompt': str, 'metadata': dict}`"""
    samples = []
    if not os.path.exists(path):
        print(f"Warning: Dataset file not found at {path}. Using fallback dummy data.")
        return [
            {"prompt": "A cat wearing a top hat.", "metadata": {}},
            {"prompt": "A blue apple.", "metadata": {}}
        ]

    if fmt == "txt":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                prompt = line.strip()
                if prompt:
                    samples.append({"prompt": prompt, "metadata": {}})
    elif fmt == "jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    samples.append({"prompt": item["prompt"], "metadata": item})
    return samples

def load_pipeline_at_step(base_model, lora_ckpt_path, device):
    """Load SD3 with LoRA weights from a training checkpoint."""
    pipe = StableDiffusion3Pipeline.from_pretrained(
        base_model, torch_dtype=torch.float16,
    )
    if lora_ckpt_path and Path(lora_ckpt_path).exists():
        pipe.transformer = PeftModel.from_pretrained(
            pipe.transformer, lora_ckpt_path
        )
    pipe.to(device)
    return pipe

def get_text_embeddings(pipe, prompts):
    text_encoders = [pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3]
    tokenizers = [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3]
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds = encode_prompt(
            text_encoders, tokenizers, prompts, 128
        )
    return prompt_embeds.to(pipe.device), pooled_prompt_embeds.to(pipe.device)

def run_eval_on_testset(pipe, test_samples, reward_fn, metric, n_eval_steps=40, device="cuda"):
    """Run inference + reward scoring on the test set."""
    # Chunk samples to avoid OOM
    batch_size = 4
    all_scores = []
    
    neg_embeds, neg_pooled = get_text_embeddings(pipe, [""] * batch_size)
    
    with torch.no_grad():
        for i in range(0, len(test_samples), batch_size):
            batch_samples = test_samples[i:i+batch_size]
            actual_bs = len(batch_samples)
            
            batch_prompts = [s["prompt"] for s in batch_samples]
            batch_metadata = [s["metadata"] for s in batch_samples]
            
            prompt_embeds, pooled_embeds = get_text_embeddings(pipe, batch_prompts)
            
            images, _, _ = pipeline_with_logprob(
                pipe,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_embeds,
                negative_prompt_embeds=neg_embeds[:actual_bs],
                negative_pooled_prompt_embeds=neg_pooled[:actual_bs],
                num_inference_steps=n_eval_steps,
                guidance_scale=1.0, # no CFG, matches training setup
                noise_level=0,      # test-time uses 0 noise
                output_type="pt",
            )
            
            # evaluate
            rewards, _ = reward_fn(images, batch_prompts, batch_metadata, only_strict=False)
            scores = rewards[metric]
            all_scores.extend(scores)
            
    return np.mean(all_scores)

def plot_learning_curves(results, metric_name, ylabel):
    fig, ax = plt.subplots(figsize=(8, 6))

    for method, run_data in results.items():
        steps = sorted(run_data.keys())
        scores = [run_data[s] for s in steps]
        
        marker = 'o' if 'Dense' in method else 's'
        color = 'blue' if 'Dense' in method else 'red'
        label = "DenseGRPO (ours)" if 'Dense' in method else "Flow-GRPO"
        
        ax.plot(steps, scores, marker=marker, color=color, label=label, linewidth=2, markersize=8)

    ax.set_xlabel("Training Steps", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(f"{ylabel} vs Training steps", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.7)
    
    out_file = f"eval_{metric_name}_comparison.png"
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {out_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, choices=["pickscore", "geneval", "ocr"], required=True)
    parser.add_argument("--base_model", type=str, default="stabilityai/stable-diffusion-3.5-medium")
    args = parser.parse_args()

    task_config = TASK_CONFIGS[args.task]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Enable TF32 for speed
    torch.backends.cuda.matmul.allow_tf32 = True

    # Load dataset
    test_samples = load_dataset(task_config["data_path"], task_config["data_format"])
    print(f"Loaded {len(test_samples)} prompts for {args.task} evaluation.")

    # Initialize Reward Model
    reward_fn = multi_score(device, task_config["reward_fn_config"])

    results = {"DenseGRPO": {}, "Flow-GRPO": {}}

    for method, path_key in [("DenseGRPO", "checkpoints_densegrpo"), ("Flow-GRPO", "checkpoints_flowgrpo")]:
        ckpt_dir = task_config[path_key]
        print(f"\\n=== Evaluating {method} from {ckpt_dir} ===")
        
        for step in task_config["eval_steps"]:
            lora_path = os.path.join(ckpt_dir, f"checkpoint-{step}", "lora")
            # For step 0, we can run without LoRA
            if step > 0 and not os.path.exists(lora_path):
                print(f"Skipping {method} step {step} (checkpoint missing)")
                continue
                
            print(f"  Step {step}...")
            pipe = load_pipeline_at_step(args.base_model, lora_path if step > 0 else None, device)
            score = run_eval_on_testset(
                pipe, test_samples, reward_fn, 
                metric=task_config["metric"], n_eval_steps=40, device=device
            )
            print(f"  -> Score: {score:.4f}")
            results[method][step] = score
            
            # Free memory
            del pipe
            import gc
            gc.collect()
            torch.cuda.empty_cache()

    if results["DenseGRPO"] or results["Flow-GRPO"]:
        plot_learning_curves(results, args.task, task_config["y_label"])
    else:
        print("No evaluations were run. Ensure checkpoints exist in the outputs directory.")

