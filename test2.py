import torch
from diffusers import FluxPipeline


def main():
    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-dev",
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_model_cpu_offload()

    # Unconditional generation: empty prompt and guidance_scale=0.0
    image = pipe(
        prompt="",
        height=1024,
        width=1024,
        guidance_scale=0.0,
        num_inference_steps=50,
        generator=torch.Generator(device="cpu").manual_seed(99),
    ).images[0]

    image.save("test2.png")


if __name__ == "__main__":
    main() 