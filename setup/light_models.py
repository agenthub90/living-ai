"""The two models of the light way of drawing, made on this computer out of what their makers publish: nobody has them in this form.
Runs in an environment of its own that is thrown away afterwards (install.ps1): torch for the processor, transformers, onnx.
light_models.py <folder with mynah.tar.gz, wav2lipls-256.pth and hubert/> <out>"""
import os, sys, tarfile
import onnx, torch
from onnxconverter_common import float16

SRC, OUT, N = sys.argv[1], sys.argv[2], 12
os.makedirs(OUT, exist_ok=True)


def half(f, name):
    onnx.save(float16.convert_float_to_float16(onnx.load(f), keep_io_types=True), f"{OUT}/{name}.part")
    os.remove(f)
    os.replace(f"{OUT}/{name}.part", f"{OUT}/{name}.onnx")


def mouth():
    with tarfile.open(f"{SRC}/mynah.tar.gz") as t:                          # one file of theirs, the drawing of the network
        inside = next(m for m in t.getmembers() if m.name.endswith("workers/avatar/wav2lipls/models/human.py"))
        code = t.extractfile(inside).read().decode()
    os.environ["WAV2LIPLS_FACE_SIZE"] = "192"                               # the file is called 256 and is of the 192 network
    space = {"__name__": "human"}
    exec(compile(code, "human.py", "exec"), space)
    w = torch.load(f"{SRC}/wav2lipls-256.pth", map_location="cpu", weights_only=True)
    m = space["Human"](sr=False)
    m.load_state_dict({k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in w.get("state_dict", w).items()})
    m.eval()

    class Twelve(torch.nn.Module):                                          # its memory is emptied every twelve pictures anyway
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, sound, face):
            f = self.m.face_encoder(self.m.conv_in(face))
            h = c = torch.zeros(2, 1, 512)
            a = []
            for i in range(N):
                x, h, c = self.m.audioBlocks(sound[i:i + 1], h, c)
                a.append(x)
            return self.m.conv_out(self.m.face_decoder(f[:-1], self.m.fusionBlocks(torch.cat(a), f[-1])))
    torch.onnx.export(Twelve(), (torch.randn(N, 10, 1024), torch.rand(N, 6, 192, 192)), f"{OUT}/mouth.full", input_names=["sound", "face"],
                      output_names=["picture"], opset_version=17, dynamo=False)
    half(f"{OUT}/mouth.full", "mouth")


def hear():
    from transformers import HubertModel
    m = HubertModel.from_pretrained(f"{SRC}/hubert", attn_implementation="eager").eval()

    class Ears(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x).last_hidden_state
    torch.onnx.export(Ears(), (torch.randn(1, 29520),), f"{OUT}/hear.full", input_names=["wave"], output_names=["feat"],
                      dynamic_axes={"wave": {1: "n"}, "feat": {1: "t"}}, opset_version=17, dynamo=False)
    half(f"{OUT}/hear.full", "hear")


for make in (mouth, hear):
    if not os.path.exists(f"{OUT}/{make.__name__}.onnx"):
        make()
        print(make.__name__, "made", flush=True)
