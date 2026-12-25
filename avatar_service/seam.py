"""Makes one chunk of drawn pictures go on from the one before without a jump."""
import cv2
import numpy as np


def seam(new, old, frames, over=9):
    """Every chunk draws the last moment of the one before once more, a little elsewhere and in a little other light: shown one after
    the other the head jumped once a second. new, old: that moment in both. The frames begin where the old one was and get to their own
    place over the first `over`. All of them HWC, bytes; changes `frames`."""
    n, k = 256, new.shape[0] / 256
    small = [cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA) for x in (old, new)]
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(*(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in small), None)
    f = cv2.GaussianBlur(f, (0, 0), 4)
    y, x = np.mgrid[:n, :n].astype(np.float32)
    light = small[0].astype(np.float32) - cv2.remap(small[1], x + f[..., 0], y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    size, soft = new.shape[1::-1], cv2.GaussianBlur(light, (0, 0), 8)
    f, light, grain = cv2.resize(f, size) * k, cv2.resize(soft, size), cv2.resize(light - soft, size)
    y, x = np.mgrid[:size[1], :size[0]].astype(np.float32)
    for i in range(min(over, len(frames))):
        t = (i + 1) / (over + 1)
        w = 1 - t * t * (3 - 2 * t)
        q = cv2.remap(frames[i], x + f[..., 0] * w, y + f[..., 1] * w, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        frames[i] = (q + light * w + grain * max(0, 1 - (i + 1) / 5)).clip(0, 255).round().astype(np.uint8)
    return float(np.abs(f).mean())
