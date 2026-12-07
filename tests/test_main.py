"""main.py 自动检测与保存行为测试。"""
import os
import queue
import threading

import numpy as np
import pytest

import main


def test_model_path_lives_next_to_main():
    expected = os.path.join(
        os.path.dirname(os.path.abspath(main.__file__)), "best.pt"
    )
    assert main.MODEL_PATH == expected


def test_init_inference_returns_none_without_model():
    assert main.init_inference("/nonexistent/best.pt") is None


@pytest.mark.skipif(
    not os.path.exists(main.MODEL_PATH), reason="best.pt not available"
)
def test_init_inference_loads_model_when_present():
    inference_mod, model, id_colors = main.init_inference(main.MODEL_PATH)
    assert hasattr(inference_mod, "process_frame")
    assert len(model.names) > 0
    assert isinstance(id_colors, dict)


def _run_worker(tmp_path, monkeypatch, save_overlay_flag):
    """真实调用 save 函数，在 tmp 目录下跑一轮 worker（一帧 + 哨兵）。"""
    monkeypatch.chdir(tmp_path)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    depth = np.zeros((4, 4), dtype=np.uint16)
    overlay = np.zeros((4, 4, 3), dtype=np.uint8)
    q = queue.Queue()
    q.put((rgb, depth, overlay, "TS"))
    q.put(None)
    main._save_worker(q, threading.Event(), save_overlay_flag)
    return tmp_path / "dataset"


def test_save_worker_writes_overlay_when_enabled(tmp_path, monkeypatch):
    ds = _run_worker(tmp_path, monkeypatch, True)
    assert (ds / "rgb" / "TS.png").exists()
    assert (ds / "depth" / "TS.png").exists()
    assert (ds / "overlay" / "TS.png").exists()


def test_save_worker_skips_overlay_when_disabled(tmp_path, monkeypatch):
    ds = _run_worker(tmp_path, monkeypatch, False)
    assert (ds / "rgb" / "TS.png").exists()
    assert (ds / "depth" / "TS.png").exists()
    assert not (ds / "overlay" / "TS.png").exists()
