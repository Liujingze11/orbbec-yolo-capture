"""
RGB-D 数据持久化：保存 RGB 图、深度图、标注叠加图。
"""
import os
import time
import cv2
import numpy as np


def save_rgbd(rgb, depth, save_dir="dataset"):
    """
    保存 RGB 彩色图和原始深度图（uint16）。

    参数:
        rgb: BGR 彩色图 (numpy array)
        depth: 原始深度图 (numpy array, uint16)
        save_dir: 输出根目录

    返回:
        timestamp: 时间戳字符串，供 overlay 复用作为文件名
    """
    os.makedirs(save_dir, exist_ok=True)
    rgb_dir = os.path.join(save_dir, "rgb")
    depth_dir = os.path.join(save_dir, "depth")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    ts = time.strftime("%Y%m%d_%H%M%S_") + f"{int(time.time() * 1000) % 1000:03d}"

    cv2.imwrite(f"{save_dir}/rgb/{ts}.png", rgb)
    cv2.imwrite(f"{save_dir}/depth/{ts}.png", depth)

    print(f"[SAVE] {ts}")
    return ts


def save_overlay(overlay, timestamp, save_dir="dataset"):
    """
    保存标注叠加图，与 rgb/depth 同名。
    """
    overlay_dir = os.path.join(save_dir, "overlay")
    os.makedirs(overlay_dir, exist_ok=True)
    path = f"{overlay_dir}/{timestamp}.png"
    cv2.imwrite(path, overlay)
    print(f"[SAVE] overlay -> {path}")
    return path
