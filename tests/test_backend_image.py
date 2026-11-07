import base64
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import settings  # noqa: E402
from backend.app.image import ImageBranch, ImageError, decode_upload  # noqa: E402

branch = ImageBranch()


def _png_bytes(size=300):
    yy, xx = np.mgrid[:size, :size]
    img = np.zeros((size, size, 3), np.uint8)
    img[(yy - size // 2) ** 2 + (xx - size // 2) ** 2 < (size * 0.4) ** 2] = (180, 90, 60)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def test_analyse_synthetic_image():
    out = branch.analyse(decode_upload(_png_bytes()))
    assert out["embedding"].shape == (1280,) and np.isfinite(out["embedding"]).all()
    assert out["grade"] in range(5) and abs(sum(out["grade_probs"]) - 1) < 1e-4
    assert "not a diabetes diagnosis" in out["note"]
    png = Image.open(io.BytesIO(base64.b64decode(out["gradcam_png_base64"])))
    assert png.format == "PNG" and png.size == (224, 224)


def test_rejects_garbage_and_oversize():
    with pytest.raises(ImageError):
        decode_upload(b"this is not an image")
    with pytest.raises(ImageError):
        decode_upload(b"0" * (settings.MAX_IMAGE_BYTES + 1))


def test_rejects_other_formats():
    buf = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buf, format="GIF")
    with pytest.raises(ImageError):
        decode_upload(buf.getvalue())


def test_embedding_matches_training():
    folder = ROOT / "data/raw/aptos/train_images"
    if not folder.exists():
        pytest.skip("APTOS images are not on this machine")
    z = np.load(ROOT / "models/aptos_embeddings.npz")
    ids, emb = z["ids"], z["embeddings"]
    for i in list(range(0, len(ids), max(len(ids) // 5, 1)))[:5]:
        f = next((folder / f"{ids[i]}{e}" for e in (".png", ".jpg", ".jpeg") if (folder / f"{ids[i]}{e}").exists()))
        got = branch.embed(decode_upload(f.read_bytes()))
        assert np.allclose(got, emb[i], atol=1e-2), (ids[i], np.abs(got - emb[i]).max())