import argparse
import math
import os
import sys
import time
from typing import Optional, Tuple, List, Callable

import numpy as np
import torch
from diffusers import FluxPipeline
from PIL import Image

from pref_eval_llm import PreferenceEvaluator, PreferenceConfig


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===== LoRA utilities =====
class LoRALinear(torch.nn.Module):
    """LoRA-wrapped Linear layer: y = x W^T + x (B^T A^T) * (alpha/r) + bias

    Only A and B are trainable; base linear is frozen.
    """

    def __init__(self, base_linear: torch.nn.Linear, rank: int, alpha: float):
        super().__init__()
        if not isinstance(base_linear, torch.nn.Linear):
            raise TypeError("LoRALinear expects a nn.Linear as base")
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.bias = None
        if base_linear.bias is not None:
            # keep bias as a non-trainable parameter attached to this module
            self.bias = torch.nn.Parameter(base_linear.bias.detach().clone(), requires_grad=False)
        # freeze base weight
        self.base_weight = torch.nn.Parameter(base_linear.weight.detach().clone(), requires_grad=False)
        self.rank = int(max(1, rank))
        self.alpha = float(alpha)
        # LoRA params: A: [out, r], B: [r, in]
        # init A to zeros and B to zeros as in common LoRA practice (or small init)
        # use small init for better exploration when using NES
        std = 1e-4
        self.lora_A = torch.nn.Parameter(torch.zeros((self.out_features, self.rank)))
        self.lora_B = torch.nn.Parameter(torch.zeros((self.rank, self.in_features)))
        torch.nn.init.normal_(self.lora_A, mean=0.0, std=std)
        torch.nn.init.normal_(self.lora_B, mean=0.0, std=std)
        # scaling
        self.scaling = float(self.alpha / max(1, self.rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [*, in_features]
        y_base = torch.nn.functional.linear(x, self.base_weight, self.bias)
        # deltaW = A @ B; F.linear applies weight.t() internally, so use weights (out, in)
        delta = torch.nn.functional.linear(x, self.lora_B, None)
        delta = torch.nn.functional.linear(delta, self.lora_A, None)
        return y_base + self.scaling * delta


def _replace_linear_with_lora(module: torch.nn.Module, rank: int, alpha: float) -> None:
    """Recursively replace all nn.Linear with LoRALinear in a module in-place."""
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            # create LoRA-wrapped layer, move to same device/dtype
            lora_layer = LoRALinear(child, rank=rank, alpha=alpha)
            # match dtype/device of existing layer
            lora_layer = lora_layer.to(device=child.weight.device, dtype=child.weight.dtype)
            setattr(module, name, lora_layer)
        else:
            _replace_linear_with_lora(child, rank, alpha)


def inject_lora_into_transformer(transformer: torch.nn.Module, rank: int, alpha: float) -> None:
    _replace_linear_with_lora(transformer, rank=rank, alpha=alpha)


def get_lora_parameters(transformer: torch.nn.Module) -> List[torch.nn.Parameter]:
    params: List[torch.nn.Parameter] = []
    for m in transformer.modules():
        if isinstance(m, LoRALinear):
            params.append(m.lora_A)
            params.append(m.lora_B)
    return params


def params_to_vector(params: List[torch.nn.Parameter]) -> torch.Tensor:
    if len(params) == 0:
        return torch.empty(0)
    return torch.cat([p.detach().reshape(-1).float() for p in params])


def vector_to_params(vec: torch.Tensor, params: List[torch.nn.Parameter]) -> None:
    with torch.no_grad():
        offset = 0
        for p in params:
            numel = p.numel()
            new_data = vec[offset : offset + numel].view_as(p).to(p.dtype).to(p.device)
            p.copy_(new_data)
            offset += numel


# ===== existing pipeline helpers =====

def build_pipeline(model_id: str, dtype: torch.dtype, device: torch.device) -> FluxPipeline:
    pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe.enable_model_cpu_offload()
    # The pipe may offload to CPU automatically; decoding will still run.
    return pipe


def infer_latent_shape(pipe: FluxPipeline, height: int, width: int) -> Tuple[int, int, int, int]:
    # Flux uses token embeddings with hidden size 64 for image tokens in dev config.
    # Use 64 channels for the latent feature dim to match the x_embedder expectation.
    in_ch = 64
    # Downscale factor for latent spatial size. FLUX dev uses 8 for 256px; keep 8 by default.
    scale = 8
    latent_h = math.ceil(height / scale)
    latent_w = math.ceil(width / scale)
    return (1, int(in_ch), int(latent_h), int(latent_w))


def decode_with_latents(
    pipe: FluxPipeline,
    latents: torch.Tensor,
    height: int,
    width: int,
    steps: int,
    prompt: str,
    guidance_scale: float,
) -> Image.Image:
    # Ensure packed latents and corresponding image ids are used
    batch_size = latents.shape[0]
    vae_scale = getattr(pipe, "vae_scale_factor", 8)
    height_eff = 2 * (int(height) // (vae_scale * 2))
    width_eff = 2 * (int(width) // (vae_scale * 2))

    out = pipe(
        prompt=prompt,
        height=height,
        width=width,
        guidance_scale=float(guidance_scale),
        num_inference_steps=steps,
        latents=latents,
    )
    image = out.images[0]
    return image


def image_mean_loss(image: Image.Image, target_mean: float) -> torch.Tensor:
    arr = torch.from_numpy(np.asarray(image).copy()).float() / 255.0
    mean_val = arr.mean()
    return (mean_val - float(target_mean)) ** 2


def nes_gradient(
    pipe: FluxPipeline,
    latents: torch.Tensor,
    height: int,
    width: int,
    steps: int,
    compute_reward: Callable[[Image.Image], float],
    sigma: float,
    samples: int,
    prompt: str,
    guidance_scale: float,
) -> torch.Tensor:
    # NES estimator for grad of expected reward wrt latents
    device = latents.device
    grad_est = torch.zeros_like(latents, device=device)
    epsilons: List[torch.Tensor] = []
    rewards: List[float] = []

    # Baseline at current latents
    base_img = decode_with_latents(pipe, latents, height, width, steps, prompt, guidance_scale)
    base_r = float(compute_reward(base_img))

    for _ in range(max(1, samples)):
        eps = torch.randn_like(latents, device=device)
        latents_pos = latents + sigma * eps
        img_pos = decode_with_latents(pipe, latents_pos, height, width, steps, prompt, guidance_scale)
        r_pos = float(compute_reward(img_pos))
        epsilons.append(eps)
        rewards.append(r_pos)

    baseline = float(np.mean(rewards + [base_r]))
    for eps, r in zip(epsilons, rewards):
        advantage = float(r - baseline)
        grad_est += advantage * eps

    grad_est /= float(max(1, samples))
    grad_est /= float(max(1e-8, sigma))
    return grad_est


def nes_gradient_params(
    pipe: FluxPipeline,
    height: int,
    width: int,
    steps: int,
    compute_reward: Callable[[Image.Image], float],
    sigma: float,
    samples: int,
    lora_params: List[torch.nn.Parameter],
    decode_with: Callable[[], Image.Image],
) -> torch.Tensor:
    """NES estimator for gradient wrt a flat vector of LoRA params.

    Returns a flat float32 tensor of the same size as concatenated lora params.
    """
    if len(lora_params) == 0:
        return torch.empty(0)
    device = lora_params[0].device
    with torch.no_grad():
        theta = params_to_vector(lora_params).to(device=device)

    rewards: List[float] = []
    eps_list: List[torch.Tensor] = []

    # Baseline reward at current theta
    base_img = decode_with()
    base_r = float(compute_reward(base_img))

    for _ in range(max(1, samples)):
        eps = torch.randn_like(theta, device=device)
        # apply theta + sigma * eps
        vec_pos = theta + float(sigma) * eps
        vector_to_params(vec_pos, lora_params)
        img_pos = decode_with()
        r_pos = float(compute_reward(img_pos))
        rewards.append(r_pos)
        eps_list.append(eps)

    # restore original theta
    vector_to_params(theta, lora_params)

    baseline = float(np.mean(rewards + [base_r]))
    grad_vec = torch.zeros_like(theta, device=device)
    for eps, r in zip(eps_list, rewards):
        advantage = float(r - baseline)
        grad_vec += advantage * eps
    grad_vec /= float(max(1, samples))
    grad_vec /= float(max(1e-8, sigma))
    return grad_vec


def optimize_latents(
    model_id: str,
    height: int,
    width: int,
    steps: int,
    iters: int,
    lr: float,
    seed: int,
    target_mean: float,
    reg_weight: float,
    llm_base_url: str,
    llm_api_key: str,
    llm_model: str,
    ref_a: str,
    ref_b: str,
    ref_c: str,
    nes_sigma: float,
    nes_samples: int,
    save_every: int,
    save_dir: str,
    save_all_steps: bool,
    log_file: Optional[str],
    use_lora: bool = False,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    prompt: str = "",
    guidance_scale: float = 5.0,
) -> None:
    device = get_device()
    dtype = torch.bfloat16
    pipe = build_pipeline(model_id=model_id, dtype=dtype, device=device)

    # Optionally inject LoRA into transformer and collect parameters
    lora_params: List[torch.nn.Parameter] = []
    if use_lora:
        inject_lora_into_transformer(pipe.transformer, rank=int(lora_rank), alpha=float(lora_alpha))
        # ensure LoRA params are on the correct device/dtype
        pipe.transformer.to(device)
        lora_params = get_lora_parameters(pipe.transformer)
        if len(lora_params) == 0:
            print("[warn] use_lora=True but no LoRA params found; continuing without LoRA updates.")
            use_lora = False

    # Build preference evaluator
    pref_eval: Optional[PreferenceEvaluator] = None
    if reg_weight != 0.0:
        if not (llm_base_url and llm_api_key and llm_model):
            print("[error] reg_weight>0 requires --llm-base-url, --llm-api-key, --llm-model")
            sys.exit(1)
        pref_eval = PreferenceEvaluator(
            PreferenceConfig(base_url=llm_base_url, api_key=llm_api_key, model=llm_model),
            ref_image_paths=[ref_a, ref_b, ref_c],
        )

    torch.manual_seed(int(seed))
    # Initialize packed latents with correct shape expected by Flux transformer:
    # (batch, image_seq_len, in_channels), where in_channels = transformer.config.in_channels (e.g., 64).
    vae_scale = getattr(pipe, "vae_scale_factor", 8)
    height_eff = 2 * (int(height) // (vae_scale * 2))
    width_eff = 2 * (int(width) // (vae_scale * 2))
    in_channels = int(getattr(pipe.transformer.config, "in_channels", 64))
    num_channels_latents = max(1, in_channels // 4)
    latents_4d = torch.randn((1, num_channels_latents, height_eff, width_eff), device=device, dtype=dtype, requires_grad=(not use_lora))
    packed = pipe._pack_latents(latents_4d, 1, num_channels_latents, height_eff, width_eff)
    latents = torch.nn.Parameter(packed)  # make it a leaf parameter for the optimizer or constant when LoRA

    optimizer = None
    if not use_lora:
        optimizer = torch.optim.Adam([latents], lr=lr)

    os.makedirs(save_dir, exist_ok=True)
    best_img: Optional[Image.Image] = None
    best_loss: Optional[float] = None

    # Save and report initial image (step_0000) from random noise
    img0 = decode_with_latents(pipe, latents, height, width, steps, prompt, guidance_scale)
    init_path = os.path.join(save_dir, "step_0000.png")
    img0.save(init_path)

    # Prepare logging
    log_path = log_file if (log_file and len(log_file) > 0) else os.path.join(save_dir, "metrics.tsv")
    if not os.path.exists(os.path.dirname(log_path)) and os.path.dirname(log_path) != "":
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as f:
        f.write("step\ttask_loss\tpref_logprob\ttotal_loss\telapsed_sec\n")
    # Log step 0 metrics
    task0 = float(image_mean_loss(img0, target_mean))
    pref0 = float(pref_eval.compute_final_log_prob(img0)) if (pref_eval is not None and reg_weight != 0.0) else 0.0
    total0 = task0 - float(reg_weight) * pref0
    with open(log_path, "a") as f:
        f.write(f"0\t{task0:.6f}\t{pref0:.6f}\t{total0:.6f}\t0.0\n")
    print(f"[start] From random noise (seed={seed}) -> {init_path}")

    start_time = time.time()

    for t in range(1, iters + 1):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        # Define reward: higher is better
        def reward_fn(image: Image.Image) -> float:
            task = float(image_mean_loss(image, target_mean=target_mean))
            pref = 0.0
            if pref_eval is not None and reg_weight != 0.0:
                pref = float(pref_eval.compute_final_log_prob(image))
            # reward = -task + reg_weight * pref
            return -task + float(reg_weight) * pref

        if not use_lora:
            # NES gradient of reward wrt latents
            g_nes = nes_gradient(
                pipe=pipe,
                latents=latents.detach(),
                height=height,
                width=width,
                steps=steps,
                compute_reward=reward_fn,
                sigma=nes_sigma,
                samples=nes_samples,
                prompt=prompt,
                guidance_scale=guidance_scale,
            )
            # We minimize loss = -reward, so grad(loss) = -grad(reward)
            latents.grad = (-g_nes).to(latents.dtype)
            optimizer.step()

            # Clamp latents to reasonable range to avoid explosion
            with torch.no_grad():
                latents.clamp_(-10.0, 10.0)
        else:
            # NES gradient wrt LoRA parameters (flat vector), then manual update
            def decode_call() -> Image.Image:
                return decode_with_latents(pipe, latents, height, width, steps, prompt, guidance_scale)

            grad_vec = nes_gradient_params(
                pipe=pipe,
                height=height,
                width=width,
                steps=steps,
                compute_reward=reward_fn,
                sigma=nes_sigma,
                samples=nes_samples,
                lora_params=lora_params,
                decode_with=decode_call,
            )
            # gradient ascent on reward -> theta += lr * grad
            if grad_vec.numel() > 0:
                with torch.no_grad():
                    theta = params_to_vector(lora_params).to(device=grad_vec.device)
                    theta_new = theta + float(lr) * grad_vec
                    vector_to_params(theta_new, lora_params)

        # Track and save
        with torch.no_grad():
            img_cur = decode_with_latents(pipe, latents, height, width, steps, prompt, guidance_scale)
            task_val = float(image_mean_loss(img_cur, target_mean))
            pref_val = 0.0
            if pref_eval is not None and reg_weight != 0.0:
                pref_val = float(pref_eval.compute_final_log_prob(img_cur))
            total_loss = (task_val - float(reg_weight) * pref_val)

        if best_loss is None or total_loss < best_loss:
            best_loss = total_loss
            best_img = img_cur

        # Save strategy
        if save_all_steps or t % save_every == 0 or t == iters:
            out_path = os.path.join(save_dir, f"step_{t:04d}.png")
            img_cur.save(out_path)
            if best_img is not None:
                best_path = os.path.join(save_dir, "best.png")
                best_img.save(best_path)

        # Progress log every iteration with ETA and write to TSV
        elapsed = time.time() - start_time
        iters_done = t
        iters_total = iters
        avg_time = elapsed / max(1, iters_done)
        eta = avg_time * (iters_total - iters_done)
        print(
            f"iter {t}/{iters} | task={task_val:.6f} pref_logp={pref_val:.6f} total={total_loss:.6f} | "
            f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
        )
        with open(log_path, "a") as f:
            f.write(f"{t}\t{task_val:.6f}\t{pref_val:.6f}\t{total_loss:.6f}\t{elapsed:.1f}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hybrid white-box latent optimization with LLM preference (NES).")
    p.add_argument("--model-id", type=str, default="black-forest-labs/FLUX.1-dev")
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--num-inference-steps", type=int, default=30)
    p.add_argument("--prompt", type=str, default="", help="Text prompt for conditioning")
    p.add_argument("--guidance-scale", type=float, default=5.0, help="Classifier-free guidance scale")

    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-1)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--target-mean", type=float, default=0.5)
    p.add_argument("--reg-weight", type=float, default=0.5)

    p.add_argument("--llm-base-url", type=str, default="")
    p.add_argument("--llm-api-key", type=str, default="")
    p.add_argument("--llm-model", type=str, default="/data/wenjie_jacky_mo/models/Qwen2.5-VL-72B-Instruct")

    p.add_argument("--ref-a", type=str, default="/data/wenjie_jacky_mo/flux/outputs/425.jpg")
    p.add_argument("--ref-b", type=str, default="/data/wenjie_jacky_mo/flux/outputs/375.jpg")
    p.add_argument("--ref-c", type=str, default="/data/wenjie_jacky_mo/flux/outputs/371.jpg")

    p.add_argument("--nes-sigma", type=float, default=0.05)
    p.add_argument("--nes-samples", type=int, default=4)

    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--save-dir", type=str, default="/data/wenjie_jacky_mo/finetune_flux/latent_opt")
    p.add_argument("--save-all-steps", action="store_true", help="Save output image at every iteration.")
    p.add_argument("--log-file", type=str, default="", help="TSV path to save per-step metrics; default is save_dir/metrics.tsv")

    # LoRA options
    p.add_argument("--use-lora", action="store_true", help="Enable LoRA parameter-efficient updates (optimize LoRA instead of latents)")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    optimize_latents(
        model_id=args.model_id,
        height=args.height,
        width=args.width,
        steps=args.num_inference_steps,
        iters=args.iters,
        lr=args.lr,
        seed=args.seed,
        target_mean=args.target_mean,
        reg_weight=args.reg_weight,
        llm_base_url=args.llm_base_url,
        llm_api_key=args.llm_api_key,
        llm_model=args.llm_model,
        ref_a=args.ref_a,
        ref_b=args.ref_b,
        ref_c=args.ref_c,
        nes_sigma=args.nes_sigma,
        nes_samples=args.nes_samples,
        save_every=args.save_every,
        save_dir=args.save_dir,
        save_all_steps=args.save_all_steps,
        log_file=args.log_file,
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        prompt=args.prompt,
        guidance_scale=args.guidance_scale,
    ) 