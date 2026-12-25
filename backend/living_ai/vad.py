import numpy as np


class SileroVAD:
    """Speech probability for each 32 ms (512 samples at 16 kHz)."""
    SIZE = 512

    def __init__(self, path="assets/silero_vad.onnx"):
        import onnxruntime as ort                    # not at the top: speech chooses first between the CPU and the GPU build
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        self.s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)

    def __call__(self, x):
        p, self.h, self.c = self.s.run(None, {"input": np.concatenate([self.ctx, x])[None], "h": self.h, "c": self.c})
        self.ctx = x[-64:].copy()
        return float(np.ravel(p)[0])
