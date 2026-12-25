"""Draws the room around a character's picture, for screens that are wider or higher than she is (Z-Image-Turbo with its control
model for filling in, alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.0, both Apache 2.0); the picture itself stays as it is. Only
for faces from portraits.py: people who do not exist.
Runs in WSL in venv-studio:  room.py <models> <picture> <out folder> <words> <seed ...>   -> <seed>.png, the picture at AT in it
The control model is what makes the room go on from her picture: it is shown the picture while it draws. Without it (the plain
filling-in of the library, which only puts her pixels back after every step) each try had a wall where her window should go on."""
import gc, sys, torch
import numpy as np
from PIL import Image, ImageFilter
from diffusers import GGUFQuantizationConfig, ZImageControlNetInpaintPipeline, ZImageControlNetModel, ZImageTransformer2DModel
from diffusers.pipelines.z_image import pipeline_z_image_controlnet_inpaint as lib

SIDE, LEFT, TOP, W, H = 896, 832, 128, 2560, 1024                    # the picture, where it stands, all of the room (all on the model's grid of 16)
FEATHER, REACH, STRENGTH = 16, 220, 1.0                                             # pixels: where the two are laid over each other; how far her picture's tone goes on
m, path, out, words = sys.argv[1:5]
seeds = [int(s) for s in sys.argv[5:] if s.isdigit()]
small = np.asarray(Image.open(path).convert("RGB").resize((SIDE, SIDE), Image.LANCZOS))
yy, xx = np.arange(H) - TOP, np.arange(W) - LEFT
full = small[np.clip(yy, 0, SIDE - 1)][:, np.clip(xx, 0, SIDE - 1)].astype(np.float32)
into = np.minimum(np.minimum(yy[:, None], xx[None]), (SIDE - 1 - xx)[None])         # how deep in her picture; her lower edge is the screen's
soft = np.asarray(Image.fromarray(full.astype(np.uint8)).filter(ImageFilter.GaussianBlur(30)))
start = np.where(into[..., None] >= 0, full, soft).astype(np.uint8)
# Only what is outside her picture is drawn: the room goes on from the real pixels, and nothing of hers is drawn a second time.
# (It once was, a strip of 36 pixels, and the two were laid over each other: every line in that strip was seen twice.)
mask = Image.fromarray(((into < 0) * 255).astype(np.uint8))


def blur(x, s):
    k = torch.arange(-3 * s, 3 * s + 1, dtype=torch.float32)
    k = torch.exp(-k * k / (2 * s * s)); k /= k.sum()
    x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (len(k) // 2,) * 2 + (0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(x.shape[1], 1, 1, 1), groups=x.shape[1])
    return torch.nn.functional.conv2d(torch.nn.functional.pad(x, (0, 0) + (len(k) // 2,) * 2, mode="replicate"), k.view(1, 1, -1, 1).repeat(x.shape[1], 1, 1, 1), groups=x.shape[1])


def join(new):
    """The drawn room and her picture as one: what the drawing made a little lighter or darker than her picture at its edge is taken
    back, less and less further away from it; over the last pixels of the picture the two melt, where they show the same thing."""
    band = torch.from_numpy(((into >= 0) & (into < 24)).astype(np.float32))[None, None]
    d = torch.from_numpy(full - new).permute(2, 0, 1)[None] * band
    q = torch.nn.functional.avg_pool2d
    near = blur(q(d, 8), 6) / blur(q(band, 8), 6).clamp_min(1e-3)
    near = torch.nn.functional.interpolate(near, size=(H, W), mode="bilinear")[0].permute(1, 2, 0).numpy()
    out = new + near * np.exp(np.minimum(into, 0) / REACH)[..., None]
    a = np.clip(into / FEATHER, 0, 1)[..., None]
    return np.clip(out * (1 - a) + full * a, 0, 255)


if len(sys.argv) > 5 and sys.argv[5] == "join":                      # again from what was drawn before, without the graphics card
    for s in sys.argv[6:]:
        Image.fromarray(join(np.load(f"{out}/{s}.npy").astype(np.float32)).round().astype(np.uint8)).save(f"{out}/{s}.png")
    sys.exit()
tr = ZImageTransformer2DModel.from_single_file(
    m + "/zimage-gguf/z_image_turbo-Q8_0.gguf", config=m + "/zimage", subfolder="transformer",
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16)
ctl = ZImageControlNetModel.from_single_file(m + "/zimage-control/Z-Image-Turbo-Fun-Controlnet-Union-2.1-2601-8steps.safetensors", torch_dtype=torch.bfloat16)
p = ZImageControlNetInpaintPipeline.from_pretrained(m + "/zimage", transformer=tr, controlnet=ctl, torch_dtype=torch.bfloat16)
p.text_encoder.to("cuda")
with torch.no_grad():
    emb = p.encode_prompt(words, device="cuda", do_classifier_free_guidance=False)[0]
p.text_encoder = None
gc.collect(); torch.cuda.empty_cache()
p.to("cuda")
# No drawing of lines to follow, only the picture to go on from: the place of the control picture is left empty (zeros, after the
# library has shifted them). The library has no word for that, so the first thing it encodes in each run is replaced.
real, n = lib.retrieve_latents, [0]


def latents(x, *a, **k):
    n[0] += 1
    y = real(x, *a, **k)
    return torch.full_like(y, p.vae.config.shift_factor) if n[0] == 1 else y


lib.retrieve_latents = latents
STRENGTH = float(next((x[9:] for x in sys.argv[5:] if x.startswith("strength=")), STRENGTH))
for s in seeds:
    n[0] = 0
    new = np.asarray(p(prompt_embeds=emb, image=Image.fromarray(start), mask_image=mask, control_image=Image.fromarray(start), height=H, width=W,
                       controlnet_conditioning_scale=STRENGTH, num_inference_steps=8, guidance_scale=0.0,
                       generator=torch.Generator("cuda").manual_seed(s)).images[0])
    np.save(f"{out}/{s}.npy", new)
    Image.fromarray(join(new.astype(np.float32)).round().astype(np.uint8)).save(f"{out}/{s}.png")
    off = np.abs(new.astype(np.float32) - full)[(into >= 0) & (into < 24)].mean()
    print("seed", s, "her edge came back %.1f off" % off, round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB", flush=True)
