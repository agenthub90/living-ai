"""Draws the room and the clothes around a portrait that was framed too closely (Z-Image-Turbo, Apache 2.0); the
person stays exactly as she was. Only for faces from portraits.py: people who do not exist.
Runs in WSL in venv-studio:  outpaint.py <models> <out folder> <wanted.json: {name: [picture, face x, y, w, h, words, height of the face or nothing]}>"""
import gc, json, os, sys, torch
import numpy as np
from PIL import Image, ImageFilter
from diffusers import GGUFQuantizationConfig, ZImageInpaintPipeline, ZImageTransformer2DModel

m, out, wanted = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3], encoding="utf8"))
SIDE, FACE, EDGE = 1536, float(os.environ.get("FACE", .47)), 40        # FACE: its height in the picture; EDGE: pixels that melt together
os.makedirs(out, exist_ok=True)
p = ZImageInpaintPipeline.from_pretrained(m + "/zimage", transformer=None, torch_dtype=torch.bfloat16)
p.text_encoder.to("cuda")
with torch.no_grad():
    emb = {k: p.encode_prompt(v[5], device="cuda", do_classifier_free_guidance=False)[0] for k, v in wanted.items()}
p.text_encoder = None
gc.collect(); torch.cuda.empty_cache()
p.transformer = ZImageTransformer2DModel.from_single_file(
    m + "/zimage-gguf/z_image_turbo-Q8_0.gguf", config=m + "/zimage", subfolder="transformer",
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16)
p.to("cuda")
for name, (path, x, y, w, h, _, *own) in wanted.items():
    if os.path.exists(f"{out}/{name}.png"):
        continue
    im = Image.open(path).convert("RGB")
    k = SIDE * (own[0] if own else FACE) / h              # its own size, where the clothes below should not be drawn
    small = np.asarray(im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS))
    left, top = round(SIDE / 2 - (x + w / 2) * k), round(SIDE * .455 - (y + h / 2) * k)
    # what is there, and a blurred continuation of its edges for the drawing to start from
    yy, xx = np.arange(SIDE) - top, np.arange(SIDE) - left
    full = small[np.clip(yy, 0, small.shape[0] - 1)][:, np.clip(xx, 0, small.shape[1] - 1)]
    into = np.minimum(np.minimum(yy, small.shape[0] - 1 - yy)[:, None], np.minimum(xx, small.shape[1] - 1 - xx)[None])
    into = np.where(into > 10_000, 0, into)
    soft = np.asarray(Image.fromarray(full).filter(ImageFilter.GaussianBlur(30)))
    start = np.where(into[..., None] >= 0, full, soft)
    mask = Image.fromarray(((into < EDGE) * 255).astype(np.uint8))
    new = p(prompt_embeds=emb[name], image=Image.fromarray(start), mask_image=mask, strength=1.0, height=SIDE, width=SIDE,
            num_inference_steps=9, guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(int(os.environ.get("SEED", 7)))).images[0]
    a = np.clip(into / EDGE, 0, 1)[..., None]            # the portrait's own pixels, melting into the new ones at its edge
    Image.fromarray((np.asarray(new) * (1 - a) + full * a).round().astype(np.uint8)).save(f"{out}/{name}.part.png")
    os.replace(f"{out}/{name}.part.png", f"{out}/{name}.png")
    print(name, "scale %.2f" % k, "at", left, top, round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB", flush=True)
