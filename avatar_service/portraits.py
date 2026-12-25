"""Draws portraits of people who do not exist (Z-Image-Turbo, Apache 2.0), as faces for new characters.
Runs in WSL in venv-studio:  portraits.py <models> <out folder> <prompts.json: {name: prompt}> [pictures of each]"""
import gc, json, os, sys, torch
from diffusers import GGUFQuantizationConfig, ZImagePipeline, ZImageTransformer2DModel

m, out, prompts, n = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3], encoding="utf8")), int((sys.argv[4:] or [4])[0])
os.makedirs(out, exist_ok=True)
W, H = map(int, os.environ.get("SIZE", "1024x1024").split("x"))
p = ZImagePipeline.from_pretrained(m + "/zimage", transformer=None, torch_dtype=torch.bfloat16)
p.text_encoder.to("cuda")
with torch.no_grad():
    emb = {k: p.encode_prompt(v, device="cuda", do_classifier_free_guidance=False)[0] for k, v in prompts.items()}
p.text_encoder = None
gc.collect(); torch.cuda.empty_cache()
p.transformer = ZImageTransformer2DModel.from_single_file(
    m + "/zimage-gguf/z_image_turbo-Q8_0.gguf", config=m + "/zimage", subfolder="transformer",
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16)
p.to("cuda")
for k, e in emb.items():
    for i in range(n):
        p(prompt_embeds=e, height=H, width=W, num_inference_steps=9, guidance_scale=0.0,
          generator=torch.Generator("cuda").manual_seed(100 + i)).images[0].save(f"{out}/{k}_{i}.png")
        print(k, i, round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB", flush=True)
