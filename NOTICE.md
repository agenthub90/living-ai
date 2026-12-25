# What is downloaded from others

This repository holds only Living AI's own code, the character's portrait and her prepared movement. The installer downloads everything below from its own source, at a fixed revision (`setup/models.json`, `setup/install.ps1`, `setup/engine.sh`). Each comes under its own licence; read it at the source before any use beyond personal.

| What for | What | Source | Licence |
|---|---|---|---|
| Drawing her face | SoulX-FlashHead 1.3B Lite (weights) | huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B | code Apache 2.0; **the weights' licence is "other" and does not grant commercial use: personal use only** |
| Hearing the sound for her mouth | wav2vec2-base-960h | huggingface.co/facebook/wav2vec2-base-960h | Apache 2.0 |
| Her voice | BlueV3 ONNX | huggingface.co/notmax123/BlueV3-onnx | OpenRAIL-M (the licence files come with the download) |
| Hebrew vowels for the voice | RenikudPlus | huggingface.co/notmax123/RenikudPlus | see the model's page |
| Hearing Hebrew | zipformer2 streaming (ivrit-ai), run by sherpa-onnx | huggingface.co/ivrit-ai/zipformer2-66m-streaming-he | see the model's page |
| Sharp pictures | NVIDIA Video Super Resolution (`nvidia-vfx`) | pypi.nvidia.com | NVIDIA's terms |
| The light way of drawing (optional) | Wav2Lip weights and HuBERT, converted on your PC | github.com/honwee/mynah, huggingface.co/facebook/hubert-large-ls960-ft | see each source |
| Linux for the engine | Ubuntu 24.04 for WSL | cloud-images.ubuntu.com | Ubuntu's terms |
| Python and packages | uv, PyTorch, ONNX Runtime, aiortc, PyAV (FFmpeg), OpenCV and others | PyPI, github.com/astral-sh/uv | each its own |

In this repository itself:

- `assets/silero_vad.onnx`: Silero VAD, MIT.
- `assets/yunet.onnx`: YuNet face detection from OpenCV Zoo, MIT.
- `site/files/*.woff2`: the fonts Assistant and Frank Ruhl Libre, SIL Open Font License 1.1.
- `assets/characters/noa.*`: a face generated with Z-Image-Turbo (Apache 2.0) and movement generated from it. Noa is not a real person.
