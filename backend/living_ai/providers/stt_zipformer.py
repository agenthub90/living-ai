import numpy as np
import sherpa_onnx


class ZipformerSTT:
    """Streaming Hebrew recogniser (ivrit-ai/zipformer2-66m-streaming-he), CPU only."""

    def __init__(self, root, threads=2):
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=f"{root}/tokens.txt", encoder=f"{root}/encoder.int8.onnx",
            decoder=f"{root}/decoder.int8.onnx", joiner=f"{root}/joiner.int8.onnx", num_threads=threads)
        self.reset()

    def reset(self):
        self.s = self.rec.create_stream()

    def _run(self):
        while self.rec.is_ready(self.s):
            self.rec.decode_stream(self.s)
        return self.rec.get_result(self.s).strip()

    def feed(self, pcm):
        self.s.accept_waveform(16000, pcm)
        return self._run()

    def finish(self):
        self.s.accept_waveform(16000, np.zeros(16000 * 3 // 2, np.float32))
        self.s.input_finished()
        t = self._run()
        self.reset()
        return t
