import argparse
import os
import random
import time
from typing import Tuple, Optional

import numpy as np
import torch
from diffusers import FluxPipeline
from PIL import Image

from pref_eval_llm import PreferenceEvaluator, PreferenceConfig


def build_pipeline(model_id: str, dtype: torch.dtype) -> FluxPipeline:
    pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe.enable_model_cpu_offload()
    return pipe


def generate_image(pipe: FluxPipeline, seed: int, height: int, width: int, steps: int) -> "Image.Image":
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    image = pipe(
        prompt="",
        height=height,
        width=width,
        guidance_scale=0.0,
        num_inference_steps=steps,
        generator=generator,
    ).images[0]
    return image


def compute_loss(
    image: "Image.Image",
    target_mean: float,
    reg_weight: float,
    pref_eval: Optional[PreferenceEvaluator] = None,
) -> float:
    # Base toy task loss on image mean
    arr = np.asarray(image).astype(np.float32) / 255.0
    mean_val = float(arr.mean())
    task_loss = (mean_val - float(target_mean)) ** 2

    # Preference regularizer: encourage higher log-prob of choosing generated image
    pref_penalty = 0.0
    if pref_eval is not None and reg_weight != 0.0:
        final_log_prob = pref_eval.compute_final_log_prob(image)
        # If model cannot provide logprobs, final_log_prob may be -inf; penalize heavily
        if final_log_prob == float("-inf"):
            pref_penalty = 10.0  # large penalty when undecidable/unavailable
        else:
            # We minimize loss, so subtract log-prob to encourage preference
            pref_penalty = -float(final_log_prob)
    return task_loss + reg_weight * pref_penalty


def evaluate_seed(
    pipe: FluxPipeline,
    seed: int,
    height: int,
    width: int,
    steps: int,
    target_mean: float,
    reg_weight: float,
    pref_eval: Optional[PreferenceEvaluator],
) -> Tuple[float, "Image.Image"]:
    image = generate_image(pipe=pipe, seed=seed, height=height, width=width, steps=steps)
    loss = compute_loss(
        image=image,
        target_mean=target_mean,
        reg_weight=reg_weight,
        pref_eval=pref_eval,
    )
    return loss, image


def optimize(
    model_id: str,
    height: int,
    width: int,
    steps: int,
    seed_init: int,
    max_iters: int,
    candidates_per_iter: int,
    tol: float,
    patience: int,
    target_mean: float,
    reg_weight: float,
    save_best_path: str,
    llm_base_url: Optional[str],
    llm_api_key: Optional[str],
    llm_model: Optional[str],
    ref_a: str,
    ref_b: str,
    ref_c: str,
) -> None:
    dtype = torch.bfloat16
    pipe = build_pipeline(model_id=model_id, dtype=dtype)

    pref_eval: Optional[PreferenceEvaluator] = None
    if reg_weight != 0.0 and llm_base_url and llm_api_key and llm_model:
        config = PreferenceConfig(
            base_url=llm_base_url,
            api_key=llm_api_key,
            model=llm_model,
        )
        pref_eval = PreferenceEvaluator(config=config, ref_image_paths=[ref_a, ref_b, ref_c])
    elif reg_weight != 0.0:
        print("[warn] reg_weight != 0 but LLM endpoint not fully configured; skipping preference regularizer.")

    os.makedirs(os.path.dirname(save_best_path) or ".", exist_ok=True)

    best_seed = int(seed_init)
    best_loss, best_image = evaluate_seed(
        pipe=pipe,
        seed=best_seed,
        height=height,
        width=width,
        steps=steps,
        target_mean=target_mean,
        reg_weight=reg_weight,
        pref_eval=pref_eval,
    )
    best_image.save(save_best_path)
    print(f"[init] seed={best_seed} loss={best_loss:.6f} -> saved {save_best_path}")

    no_improve_rounds = 0
    start_time = time.time()

    for iteration in range(1, max_iters + 1):
        candidate_seeds = set()
        while len(candidate_seeds) < max(1, candidates_per_iter):
            offset = random.randint(-100000, 100000)
            candidate_seeds.add(best_seed + offset)

        improved = False
        for cand_seed in candidate_seeds:
            cand_loss, cand_img = evaluate_seed(
                pipe=pipe,
                seed=cand_seed,
                height=height,
                width=width,
                steps=steps,
                target_mean=target_mean,
                reg_weight=reg_weight,
                pref_eval=pref_eval,
            )
            print(f"[iter {iteration}] seed={cand_seed} loss={cand_loss:.6f}")
            if cand_loss + tol < best_loss:
                best_loss = cand_loss
                best_seed = cand_seed
                best_image = cand_img
                best_image.save(save_best_path)
                print(
                    f"  -> improved: best_seed={best_seed} best_loss={best_loss:.6f} (saved)"
                )
                improved = True

        if improved:
            no_improve_rounds = 0
        else:
            no_improve_rounds += 1

        if no_improve_rounds >= patience:
            print(
                f"Early stop: no improvement for {no_improve_rounds} rounds (patience={patience})."
            )
            break

    elapsed = time.time() - start_time
    print(
        f"Done. Best seed={best_seed} best loss={best_loss:.6f}. Elapsed {elapsed:.1f}s. Saved {save_best_path}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct optimization over random seed with LLM preference regularizer.")
    parser.add_argument("--model-id", type=str, default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num-inference-steps", type=int, default=30)

    parser.add_argument("--seed-init", type=int, default=30)
    parser.add_argument("--max-iters", type=int, default=20)
    parser.add_argument("--candidates-per-iter", type=int, default=3)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)

    parser.add_argument("--target-mean", type=float, default=0.5)
    parser.add_argument("--reg-weight", type=float, default=0.5)

    # LLM endpoint (OpenAI-compatible)
    parser.add_argument("--llm-base-url", type=str, default="")
    parser.add_argument("--llm-api-key", type=str, default="")
    parser.add_argument("--llm-model", type=str, default="")

    # Reference images
    parser.add_argument("--ref-a", type=str, default="/data/wenjie_jacky_mo/flux/outputs/425.jpg")
    parser.add_argument("--ref-b", type=str, default="/data/wenjie_jacky_mo/flux/outputs/375.jpg")
    parser.add_argument("--ref-c", type=str, default="/data/wenjie_jacky_mo/flux/outputs/371.jpg")

    parser.add_argument(
        "--save-best-path", type=str, default="/data/wenjie_jacky_mo/finetune_flux/best_opt.png"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    optimize(
        model_id=args.model_id,
        height=args.height,
        width=args.width,
        steps=args.num_inference_steps,
        seed_init=args.seed_init,
        max_iters=args.max_iters,
        candidates_per_iter=args.candidates_per_iter,
        tol=args.tol,
        patience=args.patience,
        target_mean=args.target_mean,
        reg_weight=args.reg_weight,
        save_best_path=args.save_best_path,
        llm_base_url=args.llm_base_url or None,
        llm_api_key=args.llm_api_key or None,
        llm_model=args.llm_model or None,
        ref_a=args.ref_a,
        ref_b=args.ref_b,
        ref_c=args.ref_c,
    ) 