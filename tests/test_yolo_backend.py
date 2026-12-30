"""Tests unitaires et API pour l'intégration du pipeline YOLO (industrie/)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from api.schemas import PredictionResponse
from src.yolo_backend import get_yolo_status, run_yolo_pipeline


def _png_bytes(size: tuple[int, int] = (200, 200), color=(240, 240, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._arr = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def __len__(self) -> int:
        return len(self._arr)


class _FakeModel:
    def __init__(self, result) -> None:
        self._result = result

    def predict(self, **kwargs):
        return [self._result]


class _FakeBoxes:
    def __init__(self, xyxy, conf=None, cls=None) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.xyxy)


def _make_product_result(boxes: list[list[float]]):
    if not boxes:
        return SimpleNamespace(boxes=None)
    return SimpleNamespace(boxes=_FakeBoxes(xyxy=_FakeTensor(np.array(boxes, dtype=np.float32))))


def _make_defect_result(confs: list[float], clss: list[int], masks: list[np.ndarray] | None = None):
    if not confs:
        return SimpleNamespace(boxes=None, masks=None)
    boxes = _FakeBoxes(
        xyxy=_FakeTensor(np.array([[10, 10, 80, 80]] * len(confs), dtype=np.float32)),
        conf=_FakeTensor(np.array(confs, dtype=np.float32)),
        cls=_FakeTensor(np.array(clss, dtype=np.int64)),
    )
    mask_obj = SimpleNamespace(data=_FakeTensor(np.stack(masks, axis=0))) if masks is not None else None
    return SimpleNamespace(boxes=boxes, masks=mask_obj)


def test_yolo_pipeline_defective_with_mask():
    raw_mask = np.zeros((64, 64), dtype=np.float32)
    raw_mask[16:48, 16:48] = 1.0

    prod_model = _FakeModel(_make_product_result([[10, 10, 190, 190]]))
    defect_model = _FakeModel(_make_defect_result([0.42, 0.87], [1, 2], [raw_mask, raw_mask]))

    label, score, defect_type, mask_img, overlay_img = run_yolo_pipeline(
        _png_bytes((200, 200)),
        product_model=prod_model,
        defect_model=defect_model,
    )

    assert label == 1
    assert score == pytest.approx(0.87, abs=1e-5)
    assert defect_type == "contamination"
    assert mask_img.shape == (200, 200, 3)
    assert set(np.unique(mask_img).tolist()) == {0, 255}
    assert overlay_img.shape == (200, 200, 3)
    # Le canal rouge (BGR index 2) doit être dominant sur la zone masquée
    fg = mask_img[..., 0] > 0
    assert overlay_img[fg, 2].mean() > overlay_img[fg, 0].mean()


def test_yolo_pipeline_healthy_no_defect():
    prod_model = _FakeModel(_make_product_result([[10, 10, 190, 190]]))
    defect_model = _FakeModel(_make_defect_result([], []))

    label, score, defect_type, mask_img, overlay_img = run_yolo_pipeline(
        _png_bytes((160, 160)),
        product_model=prod_model,
        defect_model=defect_model,
    )

    assert label == 0
    assert score == 0.0
    assert defect_type == "good"
    assert mask_img.max() == 0
    assert overlay_img.shape == (160, 160, 3)


def test_yolo_pipeline_direct_mode_no_product_model():
    raw_mask = np.zeros((32, 32), dtype=np.float32)
    raw_mask[8:24, 8:24] = 1.0
    defect_model = _FakeModel(_make_defect_result([0.76], [0], [raw_mask]))

    label, score, defect_type, mask_img, _ = run_yolo_pipeline(
        _png_bytes((120, 120)),
        direct=True,
        defect_model=defect_model,
    )

    assert label == 1
    assert score == pytest.approx(0.76, abs=1e-5)
    assert defect_type == "broken_large"
    assert mask_img.max() == 255


def test_yolo_pipeline_missing_weights_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="defect_seg"):
        run_yolo_pipeline(
            _png_bytes(),
            defect_weights=tmp_path / "missing_best.pt",
            direct=True,
        )


def test_get_yolo_status_reports_keys(tmp_path):
    status = get_yolo_status(
        product_weights=tmp_path / "prod.pt",
        defect_weights=tmp_path / "defect.pt",
    )
    assert status["available"] is False
    assert status["product_weights_exists"] is False
    assert status["defect_weights_exists"] is False


def test_api_predict_yolo_returns_same_schema(monkeypatch):
    mask = np.zeros((100, 100, 3), dtype=np.uint8)
    mask[20:60, 20:60] = 255
    overlay = np.full((100, 100, 3), 120, dtype=np.uint8)

    def fake_yolo(image_bytes):
        return 1, 0.81, "broken_small", mask, overlay

    monkeypatch.setattr("api.predictor.run_yolo_pipeline", fake_yolo)

    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert "models" in health_resp.json()
    assert "yolo" in health_resp.json()["models"]

    resp = client.post(
        "/predict?model=yolo",
        files={"image": ("test.png", _png_bytes((100, 100)), "image/png")},
    )
    assert resp.status_code == 200
    parsed = PredictionResponse(**resp.json())
    assert parsed.status == "defective"
    assert parsed.anomaly_score == pytest.approx(0.81, abs=1e-5)
    assert parsed.defect_type == "broken_small"
    assert parsed.mask is not None
    assert parsed.image is not None


def test_api_predict_invalid_model_param():
    client = TestClient(app)
    resp = client.post(
        "/predict?model=unknown",
        files={"image": ("test.png", _png_bytes((100, 100)), "image/png")},
    )
    assert resp.status_code == 422


def test_api_predict_yolo_unavailable_returns_503(monkeypatch):
    def fake_missing(image_bytes):
        raise FileNotFoundError("Poids YOLO (defect_seg) introuvables")

    monkeypatch.setattr("api.predictor.run_yolo_pipeline", fake_missing)

    client = TestClient(app)
    resp = client.post(
        "/predict?model=yolo",
        files={"image": ("test.png", _png_bytes((100, 100)), "image/png")},
    )
    assert resp.status_code == 503
