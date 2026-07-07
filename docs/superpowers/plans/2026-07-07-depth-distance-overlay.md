# 深度图距离叠加显示 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 YOLO 检测框下方叠加相机到目标的距离标签（框中心深度值，单位米）。

**Architecture:** 单文件修改。将 depth 数组提取上移到检测循环之前，然后在标签绘制代码块内新增 ~10 行：取框中心点深度值，3×3 邻域中位数兜底，绿色小号文字显示在检测框下方。

**Tech Stack:** Python 3.10, OpenCV, NumPy（无新依赖）

## Global Constraints

- 不改动深度图存储逻辑
- 不新增 UI 交互控件
- 距离显示格式：`1.23m`（米，两位小数），颜色绿色 `(0, 255, 0)`
- 零值兜底：3×3 邻域中位数

---

### Task 1: 将 depth 数组提取上移到检测循环之前

**Files:**
- Modify: `yolo_infer_mask_orbbec.py:490-495` → 移动到 line 355 之后、line 360 之前

**Interfaces:**
- Produces: `depth` (np.ndarray, float32, shape=(H, W)) — 在 YOLO 检测循环之前即可用

**问题：** 当前代码在 line 490-495 提取 `depth` 数组（`np.frombuffer` + reshape + `depth_scale` 换算），但这部分在检测绘制代码（lines 364-449）**之后**，导致绘制标签时无法访问深度值。

**解决：** 将 line 490-495 的 depth 提取逻辑前置到 frame 可用性检查之后、color_image 提取附近。

- [ ] **Step 1: 移动 depth 提取代码**

将 lines 490-495 的内容：

```python
depth = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
depth = depth.reshape(
    (depth_frame.get_height(), depth_frame.get_width())
)

depth = depth.astype(np.float32) * depth_frame.get_depth_scale()
```

移动到 line 355（`if not color_frame or not depth_frame: continue`）之后。

完整修改后的片段应为：

```python
color_frame = frames.get_color_frame()
depth_frame = frames.get_depth_frame()

if not color_frame or not depth_frame:
    continue

# ⭐ 提前提取 depth（供 YOLO 标签使用）
depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
depth_data = depth_data.reshape(
    (depth_frame.get_height(), depth_frame.get_width())
)
depth = depth_data.astype(np.float32) * depth_frame.get_depth_scale()

# =========================
# RGB
# =========================
color_image = frame_to_bgr_image(color_frame)
```

- [ ] **Step 2: 删除原始位置的 depth 提取代码（lines 490-495）并修复保存逻辑**

原始 lines 490-495：

```python
depth = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
depth = depth.reshape(
    (depth_frame.get_height(), depth_frame.get_width())
)
depth = depth.astype(np.float32) * depth_frame.get_depth_scale()
```

这段需要**完全删除**（已在 Step 1 前置），同时删除保存块中多余的 `depth_raw = depth.copy()` 行。保存部分改为直接使用已定义的 `depth_raw` 变量：

```python
if (auto_mode and now - last_save_time >= save_interval) or (key == ord('s')):
    last_save_time = now

    rgb = color_image.copy()
    overlay_out = overlay.copy()
    depth_scale = depth_frame.get_depth_scale()

    ts = save_rgbd(rgb, depth_raw, intrinsics, depth_scale)
    # depth_raw 已在前面定义为 uint16（Step 1），无需再次 copy
```

注意：`save_rgbd` 内部对 depth 参数执行 `.astype(np.uint16)`，所以传入 uint16 的 `depth_raw` 是安全的。

- [ ] **Step 3: 运行脚本验证 depth 提取无误**

运行：`python yolo_infer_mask_orbbec.py`
预期：程序正常启动，无报错，RGB-D 保存功能正常

- [ ] **Step 4: Commit**

```bash
git add yolo_infer_mask_orbbec.py
git commit -m "refactor: move depth extraction before YOLO detection loop"
```

---

### Task 2: 在检测标签下方叠加距离信息

**Files:**
- Modify: `yolo_infer_mask_orbbec.py:437-443`（在现有标签 `putText` 之后）

**Interfaces:**
- Consumes: `depth` (np.ndarray, float32, shape=(H,W)) — 来自 Task 1
- Consumes: `x1, y1, x2, y2` (int) — 检测框坐标，已在当前循环体内

- [ ] **Step 1: 在标签绘制后新增距离计算和显示代码**

在 line 443（彩色标签 `cv2.putText` 后）紧接插入：

```python
                # 距离标签（框中心点深度）
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                dist = depth[cy, cx]
                if dist == 0.0:
                    # 3×3 邻域中位数兜底
                    y0, y1d = max(cy-1, 0), min(cy+2, depth.shape[0])
                    x0, x1d = max(cx-1, 0), min(cx+2, depth.shape[1])
                    patch = depth[y0:y1d, x0:x1d]
                    nonzero = patch[patch > 0]
                    if len(nonzero) > 0:
                        dist = np.median(nonzero)
                if dist > 0:
                    dist_label = f"  {dist:.2f}m"
                    cv2.putText(
                        overlay, dist_label,
                        (x1, y1 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 4,
                        cv2.LINE_AA
                    )
                    cv2.putText(
                        overlay, dist_label,
                        (x1, y1 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2,
                        cv2.LINE_AA
                    )
```

- [ ] **Step 2: 运行脚本验证效果**

运行：`python yolo_infer_mask_orbbec.py`
预期：
- 每个检测框下方出现绿色 `1.23m` 距离标签
- 字号比主标签明显小
- 距离值随目标移动实时变化
- 深度为零的像素（罕见）不显示距离标签

- [ ] **Step 3: Commit**

```bash
git add yolo_infer_mask_orbbec.py
git commit -m "feat: add depth distance overlay on YOLO detection boxes"
```
