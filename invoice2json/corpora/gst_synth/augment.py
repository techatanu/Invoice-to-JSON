"""Make a clean render look like a phone photo / cheap scan.

Applied in order: lower resolution, slight perspective, rotation, uneven lighting,
paper tint, blur, sensor noise, JPEG compression. The parameters used are
returned so preprocessing (e.g. deskew) can be checked against them.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

WHITE = (255, 255, 255)


def scan_like(img: Image.Image, seed: int) -> tuple[Image.Image, dict]:
    rng = np.random.default_rng(seed)
    p = {
        "scale": float(rng.uniform(0.6, 0.85)),
        "perspective": float(rng.uniform(0.0, 0.02)),
        "angle": float(rng.uniform(-4, 4)),
        "shadow": float(rng.uniform(0.7, 0.95)),
        "blur_sigma": float(rng.uniform(0.4, 1.1)),
        "noise_sigma": float(rng.uniform(3, 9)),
        "jpeg_quality": int(rng.integers(55, 81)),
    }
    a = np.asarray(img.convert("RGB"))
    a = cv2.resize(a, None, fx=p["scale"], fy=p["scale"], interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]

    # perspective: nudge each corner inward by up to p["perspective"] of the size
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(0, p["perspective"], (4, 2)) * [w, h]
    signs = np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    dst = (src + jitter * signs).astype(np.float32)
    a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (w, h),
                            borderMode=cv2.BORDER_CONSTANT, borderValue=WHITE)

    # rotation about the centre, canvas grown so nothing is cut off
    m = cv2.getRotationMatrix2D((w / 2, h / 2), p["angle"], 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    a = cv2.warpAffine(a, m, (nw, nh), borderMode=cv2.BORDER_CONSTANT, borderValue=WHITE)

    # uneven lighting: linear gradient from 1.0 down to p["shadow"] in a random direction
    theta = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float32)
    ramp = xx * np.cos(theta) + yy * np.sin(theta)
    ramp = (ramp - ramp.min()) / (np.ptp(ramp) + 1e-6)
    light = 1.0 - (1.0 - p["shadow"]) * ramp
    tint = np.float32([1.0, 0.98, 0.93])  # yellowish paper (RGB)
    f = a.astype(np.float32) * light[..., None] * tint

    f = cv2.GaussianBlur(f, (0, 0), p["blur_sigma"])
    f += rng.normal(0, p["noise_sigma"], f.shape)
    a = np.clip(f, 0, 255).astype(np.uint8)

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, p["jpeg_quality"]])
    assert ok
    a = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return Image.fromarray(a), p
