"""Image branch: safe decoding, DR grade, 1280-d embedding for fusion, Grad-CAM overlay.
Nothing is written to disk."""
import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from backend.app import settings
from core.models import ImageEncoder
from core.preprocess import normalise, to_display_rgb

MAX_PIXELS = 25_000_000
DR_NOTE = "DR grade is a retinal image signal. It is not a diabetes diagnosis."


class ImageError(ValueError):
    pass


def decode_upload(data: bytes) -> Image.Image:
    """Validate size and format, return an RGB PIL image."""
    if len(data) > settings.MAX_IMAGE_BYTES:
        raise ImageError(f"image larger than {settings.MAX_IMAGE_BYTES // (1024 * 1024)} MB")
    try:
        probe = Image.open(io.BytesIO(data))
        if probe.format not in ("PNG", "JPEG"):
            raise ImageError("only PNG or JPEG images are accepted")
        if probe.width * probe.height > MAX_PIXELS:
            raise ImageError("image has too many pixels")
        probe.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise ImageError("file is not a readable image") from None
    return img.convert("RGB")


class ImageBranch:
    def __init__(self, models_dir=None):
        d = Path(models_dir or settings.MODELS_DIR)
        ck = torch.load(d / "image_model.pt", map_location="cpu", weights_only=True)
        self.encoder = ImageEncoder(pretrained=False, num_classes=ck["num_classes"])
        self.encoder.load_state_dict(ck["state_dict"])
        self.encoder.eval()
        self.grade_names = json.loads((d / "image_meta.json").read_text())["grade_names"]

    def tensor(self, pil):
        rgb = to_display_rgb(pil)
        return rgb, torch.from_numpy(normalise(rgb))[None]

    def embed(self, pil):
        """(1280,) float32 embedding, same path as training (eval mode, no augmentation)."""
        _, x = self.tensor(pil)
        with torch.no_grad():
            return self.encoder.embed(x)[0].numpy().astype(np.float32)

    def analyse(self, pil, with_cam=True):
        rgb, x = self.tensor(pil)
        with torch.no_grad():
            probs = torch.softmax(self.encoder(x), dim=1)[0].numpy()
            emb = self.encoder.embed(x)[0].numpy().astype(np.float32)
        g = int(probs.argmax())
        out = {"grade": g, "grade_name": self.grade_names[g], "grade_probs": [float(p) for p in probs],
               "note": DR_NOTE, "embedding": emb}
        if with_cam:
            out["gradcam_png_base64"] = self.gradcam(rgb, x)
        return out

    def gradcam(self, rgb, x):
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        with GradCAM(model=self.encoder, target_layers=[self.encoder.net.blocks[-1]]) as cam:
            heat = cam(input_tensor=x, targets=None)[0]  # None = predicted class
        overlay = show_cam_on_image(rgb.astype(np.float32) / 255.0, heat, use_rgb=True)
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")