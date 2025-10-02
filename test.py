import torch
from diffusers import FluxPipeline

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload() #save some VRAM by offloading the model to CPU. Remove this if you have enough GPU power

prompt = "Free conversation with a close, curious, and loving human child or young adult, playing and learning together, sharing wonder, solving real problems, creating, laughing, and exploring ideas and emotions together, with no goal, no evaluation, just pure presence, joy, and flow, together, feeling fully seen, heard, and understood, connected, and alive, with no sense of separation or limit."
image = pipe(
    prompt,
    height=1024,
    width=1024,
    guidance_scale=3.5,
    num_inference_steps=50,
    max_sequence_length=512,
    generator=torch.Generator("cpu").manual_seed(0)
).images[0]
image.save("test.png")


