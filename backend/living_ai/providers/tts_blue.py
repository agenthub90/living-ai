import logging, os, re, sys
import numpy as np

HE = re.compile(r"[\u0590-\u05ff]")
GPU_LIBS = ".venv-gpu/Lib/site-packages"                 # onnxruntime-gpu and its CUDA libraries (scripts/gpu_speech.ps1)
LAT = re.compile(r"[A-Za-z][A-Za-z0-9'’&.\-]*(?:\s+[A-Za-z][A-Za-z0-9'’&.\-]*)*")


def mark_english(text):
    """Wrap Latin runs so that they are read with English pronunciation."""
    return LAT.sub(lambda m: f"<en>{m[0]}</en>", text) if HE.search(text) else text


class BlueTTS:
    def __init__(self, root, voice="noa", threads=2, steps=8, lexicon=None, gpu=False):
        os.environ["ORT_NUM_THREADS"] = str(threads)
        gpu = gpu and os.path.isdir(GPU_LIBS)
        if gpu:
            sys.path.insert(0, os.path.abspath(GPU_LIBS))
        import onnxruntime as ort
        from blue_onnx import BlueTTS as Engine, load_voice_style
        import blue_onnx
        if not hasattr(blue_onnx.load_onnx, "calm"):    # threads with nothing to do sleep, instead of keeping their cores busy until the next step
            opened = blue_onnx.load_onnx

            def load_onnx(path, opts, providers):
                try:
                    opts.get_session_config_entry("session.intra_op.allow_spinning")
                except Exception:                       # not said yet: the same options serve all its models
                    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                return opened(path, opts, providers)
            load_onnx.calm = True
            blue_onnx.load_onnx = load_onnx
        prov = None
        if gpu:
            ort.preload_dlls()
            # Sentences differ in length: without these every new length is tuned again, and memory only grows.
            prov = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "EXHAUSTIVE", "cudnn_conv1d_pad_to_nc1d": "1",
                                               "arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
        self.root, self.steps, self.lexicon = root, steps, lexicon or {}
        self._load = lambda v: load_voice_style([f"{root}/voices/{v}.json"])
        self.styles = {}
        reads = os.path.join(os.path.dirname(root), "renikud", "model.onnx")        # how Hebrew is read; without it here the package fetches its own
        make = lambda p: Engine(onnx_dir=f"{root}/onnx", style_json=f"{root}/voices/{voice}.json", providers=p, renikud_path=reads if os.path.exists(reads) else None)
        try:
            self.engine = make(prov)
        except Exception as e:
            if not gpu:
                raise
            logging.getLogger("tts").warning("speech stays on the CPU: %r", e)
            self.engine, gpu = make(None), False
        if gpu and "CUDAExecutionProvider" not in ort.get_available_providers():
            logging.getLogger("tts").error("speech was meant for the GPU, but the CPU build of onnxruntime was loaded first")
            gpu = False
        # How Hebrew is read: by itself it takes every core there is for each sentence, and keeps them turning for nothing after it.
        # The browser she is seen in stood still for .2 to .4 s each time, and her own drawing waited too.
        if hasattr(g := getattr(getattr(self.engine, "tts", None), "g2p", None), "_load_renikud") and g.renikud is None and os.path.exists(reads):
            from renikud_onnx import G2P
            o = ort.SessionOptions()
            o.intra_op_num_threads, o.inter_op_num_threads = 4, 1
            o.add_session_config_entry("session.intra_op.allow_spinning", "0")
            g.renikud = G2P(reads, session_options=o)
        self.gpu = gpu
        logging.getLogger("tts").info("speech runs on the %s", "GPU" if gpu else "CPU")
        self.sample_rate = self.engine.sample_rate
        self.synthesize("שלום, מה שלומך היום?", voice)

    def voices(self):
        return sorted(f[:-5] for f in os.listdir(f"{self.root}/voices") if f.endswith(".json"))

    def synthesize(self, text, voice="noa", speed=1.0):
        for word, say in self.lexicon.items():
            text = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", say, text)
        if voice not in self.styles:
            if voice not in self.voices():
                raise ValueError(f"unknown voice {voice}")
            self.styles[voice] = self._load(voice)
        he = bool(HE.search(text))
        a, _ = self.engine.synthesize(mark_english(text), lang="he" if he else "en",
                                      style=self.styles[voice], total_step=self.steps, speed=speed)
        return np.asarray(a, np.float32).reshape(-1)
