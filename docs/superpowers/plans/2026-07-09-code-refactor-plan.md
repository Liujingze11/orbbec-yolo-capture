# Code Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 `yolo_infer_mask_orbbec.py`（660行）按单一职责拆分到 `orbbec_infer/` 包的6个模块中，功能行为100%不变。

**Architecture:** 采用细粒度分层：camera（硬件层）、inference（推理+可视化）、display（UI叠加）、save（持久化）、utils（格式转换）、main（胶水调度）。main 是唯一调度者，模块间无循环依赖，状态全在 main。

**Tech Stack:** Python 3.10+, pyorbbecsdk, ultralytics YOLO, OpenCV, NumPy

## Global Constraints

- 所有 CLI 参数 (`-m`, `-i`, `-f`) 及默认值不变
- 所有键盘绑定 (`M/↑/↓/S/Q/ESC`) 不变
- 输出目录结构 `dataset/rgb/`, `dataset/depth/`, `dataset/overlay/` 不变
- 文件命名格式 `YYYYMMDD_HHMMSS_mmm.png` 不变
- 启动方式变为 `python run.py`（原 `python yolo_infer_mask_orbbec.py`）
- 顺手修正：`save_rgbd()` 删除无用参数 `intrinsics` 和 `depth_scale`、去掉重复的 `astype(np.uint16)`、`np.random.seed(42)` 移至文件顶部

---

### Task 1: 创建包目录结构

**Files:**
- Create: `orbbec_infer/__init__.py`

- [ ] **Step 1: 创建目录和空的 __init__.py**

```bash
mkdir -p orbbec_infer
touch orbbec_infer/__init__.py
```

- [ ] **Step 2: 验证目录结构**

```bash
ls -la orbbec_infer/
```

Expected: 看到 `__init__.py` 文件。

- [ ] **Step 3: Commit**

```bash
git add orbbec_infer/
git commit -m "chore: create orbbec_infer package skeleton"
```

---

### Task 2: 创建 camera.py — 相机硬件层

**Files:**
- Create: `orbbec_infer/camera.py`

**Interfaces:**
- Produces:
  - `ensure_network_config(camera_ip="192.168.1.10", host_ip="192.168.1.100", prefix=24) -> bool`
  - `create_net_device(ip="192.168.1.10", port=8090) -> device | None`
  - `get_stream_config(pipeline, pid=None) -> config | None`
  - `get_intrinsics(pipeline) -> dict | None`
  - `setup_camera(camera_ip="192.168.1.10", camera_port=8090) -> (pipeline, intrinsics, camera_fps)`

- [ ] **Step 1: 编写 camera.py**

从 `yolo_infer_mask_orbbec.py` 原样提取以下内容并组合：

```python
"""
Orbbec Gemini 435Le/335Le 相机硬件层：网络配置、设备连接、流配置、内参。
"""
import json
import os
import time
import subprocess

from pyorbbecsdk import (
    Context, Pipeline, Config,
    OBSensorType, OBAlignMode, OBFormat,
)

# =========================
# 常量
# =========================
GEMINI_435LE_PRODUCT_ID = 0x0815
GEMINI_335LE_PRODUCT_ID = 0x080E
DEFAULT_CAMERA_IP = "192.168.1.10"
DEFAULT_CAMERA_PORT = 8090


# =========================
# 内参获取
# =========================
def get_intrinsics(pipeline):
    """
    获取 RGB 和 Depth 相机内参，程序运行期间只调用一次。
    返回 dict 或 None。
    """
    try:
        param = pipeline.get_camera_param()
        rgb = param.rgb_intrinsic
        depth = param.depth_intrinsic
        print(f"[INFO] RGB Intrinsics: fx={rgb.fx}, fy={rgb.fy}, "
              f"cx={rgb.cx}, cy={rgb.cy}, "
              f"width={rgb.width}, height={rgb.height}")
        print(f"[INFO] Depth Intrinsics: fx={depth.fx}, fy={depth.fy}, "
              f"cx={depth.cx}, cy={depth.cy}, "
              f"width={depth.width}, height={depth.height}")
        return {
            "rgb": {
                "fx": rgb.fx, "fy": rgb.fy,
                "cx": rgb.cx, "cy": rgb.cy,
                "width": rgb.width, "height": rgb.height,
            },
            "depth": {
                "fx": depth.fx, "fy": depth.fy,
                "cx": depth.cx, "cy": depth.cy,
                "width": depth.width, "height": depth.height,
            },
        }
    except Exception as e:
        print("[WARN] failed to get intrinsics:", e)
        return None


# =========================
# 自动配置网口 IP
# =========================
def ensure_network_config(
    camera_ip="192.168.1.10",
    host_ip="192.168.1.100",
    prefix=24,
):
    """
    自动检测哪个网口插了线（carrier=1），如果没有目标网段的 IP 就配上。
    解决相机插在 USB 网卡上但网卡没配 IP 导致连不上的问题。
    """
    # 1. 快速检查：相机是否已经可达
    ret = subprocess.run(
        ["ping", "-c", "1", "-W", "1", camera_ip],
        capture_output=True,
    )
    if ret.returncode == 0:
        print(f"[NET] ✅ Camera {camera_ip} already reachable.")
        return True

    print(f"[NET] Camera {camera_ip} not reachable, auto-configuring network...")

    # 2. 扫描所有网络接口，找出有 carrier（插了网线）的
    subnet_prefix = ".".join(host_ip.split(".")[:3]) + "."
    interfaces = []

    for iface in os.listdir("/sys/class/net"):
        if iface == "lo" or not (
            iface.startswith("en") or iface.startswith("eth")
        ):
            continue

        carrier_file = f"/sys/class/net/{iface}/carrier"
        try:
            with open(carrier_file, "r") as f:
                carrier = int(f.read().strip())
        except (IOError, ValueError):
            continue

        result = subprocess.run(
            ["ip", "-o", "-4", "addr", "show", iface],
            capture_output=True,
            text=True,
        )
        ips = []
        for line in result.stdout.splitlines():
            parts = line.split()
            for p in parts:
                if "/" in p and p[0].isdigit():
                    ips.append(p)

        interfaces.append({"name": iface, "carrier": carrier, "ips": ips})

    # 3. 已有接口在目标网段且 carrier=1
    for iface in interfaces:
        for ip in iface["ips"]:
            if ip.startswith(subnet_prefix) and iface["carrier"] == 1:
                print(f"[NET] ✅ {iface['name']} already has {ip} "
                      f"with carrier UP.")
                return True

    # 4. 找到目标接口：有 carrier 但没有同网段 IP
    target_iface = None
    for iface in interfaces:
        if iface["carrier"] == 1:
            has_subnet_ip = any(
                ip.startswith(subnet_prefix) for ip in iface["ips"]
            )
            if not has_subnet_ip:
                target_iface = iface["name"]
                break

    # 5. 把无 carrier 接口上已有的同网段 IP 迁移过来
    if target_iface is None:
        for iface in interfaces:
            for ip in iface["ips"]:
                if ip.startswith(subnet_prefix) and iface["carrier"] == 0:
                    print(
                        f"[NET] {iface['name']} has {ip} but NO cable. "
                        f"Removing it and reassigning..."
                    )
                    subprocess.run(
                        ["sudo", "ip", "addr", "del", ip, "dev", iface["name"]],
                        capture_output=True,
                    )
                    for if2 in interfaces:
                        if if2["carrier"] == 1:
                            target_iface = if2["name"]
                            break
                    break

    # 6. 取第一个有 carrier 的接口
    if target_iface is None:
        for iface in interfaces:
            if iface["carrier"] == 1:
                target_iface = iface["name"]
                break

    if target_iface is None:
        print("[NET] ❌ No Ethernet interface with cable plugged in!")
        print("[NET]    Please check the camera cable connection.")
        return False

    # 7. 删除其他接口上冲突的 IP
    ip_with_prefix = f"{host_ip}/{prefix}"
    for iface in interfaces:
        if iface["name"] == target_iface:
            continue
        for ip in iface["ips"]:
            if ip.startswith(host_ip.split("/")[0]):
                print(
                    f"[NET] Removing conflicting IP {ip} "
                    f"from {iface['name']}..."
                )
                subprocess.run(
                    ["sudo", "ip", "addr", "del", ip, "dev", iface["name"]],
                    capture_output=True,
                )

    # 8. 配置 IP
    print(f"[NET] Configuring {target_iface} with {ip_with_prefix}...")
    ret = subprocess.run(
        ["sudo", "ip", "addr", "add", ip_with_prefix, "dev", target_iface],
        capture_output=True,
        text=True,
    )
    if ret.returncode != 0:
        print(f"[NET] ❌ Failed (need sudo): {ret.stderr.strip()}")
        print(
            f"[NET]    Run manually: "
            f"sudo ip addr add {ip_with_prefix} dev {target_iface}"
        )
        return False

    # 9. 验证连通性
    time.sleep(1)
    ret = subprocess.run(
        ["ping", "-c", "2", "-W", "2", camera_ip],
        capture_output=True,
    )
    if ret.returncode == 0:
        print(f"[NET] ✅ Success! {target_iface} configured, "
              f"camera reachable.")
        return True
    else:
        print(f"[NET] ⚠️  IP configured but camera still not reachable.")
        print(f"[NET]    Check if camera is powered on and IP is {camera_ip}")
        return False


# =========================
# 创建网络设备
# =========================
def create_net_device(ip=DEFAULT_CAMERA_IP, port=DEFAULT_CAMERA_PORT):
    """通过以太网连接 Gemini 435Le/335Le"""
    ctx = Context()
    print(f"[INFO] Connecting to Gemini 435Le at {ip}:{port}...")
    device = ctx.create_net_device(ip, port)
    if device is None:
        print("[ERROR] Failed to create net device.")
        print("  Check: 1) Camera powered on  2) IP correct")
        print(f"         Try: ping {ip}")
        return None
    info = device.get_device_info()
    print(
        f"[INFO] Connected: {info.get_name()}, "
        f"PID=0x{info.get_pid():04X}, SN={info.get_serial_number()}"
    )
    return device


# =========================
# 获取流配置（HW D2C）
# =========================
def get_stream_config(pipeline, pid=None):
    """
    获取硬件 D2C（Depth-to-Color）对齐的流配置。
    """
    config = Config()
    profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    SUPPORTED_PIDS = {GEMINI_435LE_PRODUCT_ID, GEMINI_335LE_PRODUCT_ID}

    preferred_formats = (
        [OBFormat.MJPG, OBFormat.RGB]
        if pid in SUPPORTED_PIDS
        else [OBFormat.RGB, OBFormat.MJPG]
    )

    for color_format in preferred_formats:
        for i in range(len(profile_list)):
            color_profile = profile_list[i]

            if color_profile.get_format() != color_format:
                continue

            depth_profile_list = pipeline.get_d2c_depth_profile_list(
                color_profile, OBAlignMode.HW_MODE
            )

            if len(depth_profile_list) == 0:
                continue

            depth_profile = depth_profile_list[0]
            print(
                f"[INFO] Using color: "
                f"{color_profile.get_width()}x{color_profile.get_height()} "
                f"@{color_profile.get_fps()}fps, format={color_format}"
            )
            print(
                f"[INFO] Using depth: "
                f"{depth_profile.get_width()}x{depth_profile.get_height()} "
                f"@{depth_profile.get_fps()}fps, "
                f"format={depth_profile.get_format()}"
            )

            config.enable_stream(color_profile)
            config.enable_stream(depth_profile)
            config.set_align_mode(OBAlignMode.HW_MODE)
            return config

    # 兜底：取第一个可用的 color profile
    if len(profile_list) > 0:
        color_profile = profile_list[0]
        depth_profile_list = pipeline.get_d2c_depth_profile_list(
            color_profile, OBAlignMode.HW_MODE
        )
        if len(depth_profile_list) > 0:
            depth_profile = depth_profile_list[0]
            print(
                f"[WARN] Fallback: color={color_profile.get_format()}, "
                f"depth={depth_profile.get_format()}"
            )
            config.enable_stream(color_profile)
            config.enable_stream(depth_profile)
            config.set_align_mode(OBAlignMode.HW_MODE)
            return config

    print("[ERROR] No valid stream config found.")
    return None


# =========================
# 一键启动相机
# =========================
def setup_camera(camera_ip=DEFAULT_CAMERA_IP, camera_port=DEFAULT_CAMERA_PORT):
    """
    高层组合函数：网络检查 → 创建设备 → 创建 Pipeline →
    启用帧同步 → 获取流配置 → 启动 → 读取帧率上限 → 获取内参。

    返回 (pipeline, intrinsics, camera_fps)。
    失败时任一环节打印错误并返回 (None, None, None)。
    """
    # 1. 网络
    if not ensure_network_config(camera_ip):
        print("[ERROR] Network setup failed. Cannot reach camera.")
        return None, None, None

    # 2. 设备
    device = create_net_device(camera_ip, camera_port)
    if device is None:
        return None, None, None

    pid = device.get_device_info().get_pid()

    # 3. Pipeline
    pipeline = Pipeline(device)
    try:
        pipeline.enable_frame_sync()
    except Exception as e:
        print("frame sync error:", e)

    # 4. 流配置
    config = get_stream_config(pipeline, pid=pid)
    if config is None:
        print("Failed to get stream config")
        return None, None, None

    pipeline.start(config)

    # 5. 读取相机帧率上限
    camera_fps = 30
    try:
        enabled_profiles = config.get_enabled_stream_profile_list()
        for i in range(len(enabled_profiles)):
            profile = enabled_profiles[i]
            if hasattr(profile, "as_video_stream_profile"):
                vsp = profile.as_video_stream_profile()
                if vsp is not None and vsp.get_type() == OBSensorType.COLOR_SENSOR:
                    fps = vsp.get_fps()
                    if fps and fps > 0:
                        camera_fps = fps
                    break
    except Exception:
        pass

    # 6. 内参
    intrinsics = get_intrinsics(pipeline)
    if intrinsics:
        print(f"[INFO] Intrinsics: {json.dumps(intrinsics, indent=2)}")

    return pipeline, intrinsics, camera_fps
```

- [ ] **Step 2: 验证 Python 语法**

```bash
python -c "import ast; ast.parse(open('orbbec_infer/camera.py').read()); print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add orbbec_infer/camera.py
git commit -m "feat: add camera.py — network, device, stream, intrinsics"
```

---

### Task 3: 移动 utils.py 到包内

**Files:**
- Move: `utils.py` → `orbbec_infer/utils.py`

- [ ] **Step 1: 移动文件**

```bash
git mv utils.py orbbec_infer/utils.py
```

- [ ] **Step 2: 验证语法**

```bash
python -c "import ast; ast.parse(open('orbbec_infer/utils.py').read()); print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git commit -m "refactor: move utils.py into orbbec_infer package"
```

---

### Task 4: 创建 save.py — 数据持久化

**Files:**
- Create: `orbbec_infer/save.py`

**Interfaces:**
- Produces:
  - `save_rgbd(rgb, depth, save_dir="dataset") -> timestamp`
  - `save_overlay(overlay, timestamp, save_dir="dataset") -> path`

> **注意：** 按设计文档顺手修正项 #1 和 #2：删除无用参数 `intrinsics` 和 `depth_scale`，去掉重复的 `astype(np.uint16)`。

- [ ] **Step 1: 编写 save.py**

```python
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
```

- [ ] **Step 2: 验证语法**

```bash
python -c "import ast; ast.parse(open('orbbec_infer/save.py').read()); print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add orbbec_infer/save.py
git commit -m "feat: add save.py — RGB-D data persistence"
```

---

### Task 5: 创建 display.py — UI 叠加层

**Files:**
- Create: `orbbec_infer/display.py`

**Interfaces:**
- Produces:
  - `draw_progress_bar(overlay, mode, elapsed, target, camera_fps) -> None`
  - `draw_status_text(overlay, status_text) -> None`
  - `draw_hint_bar(overlay) -> None`

- [ ] **Step 1: 编写 display.py**

```python
"""
UI 叠加层：进度条、状态文字、快捷键提示。
所有函数原地修改传入的 overlay 图像。
"""
import cv2


def draw_progress_bar(overlay, mode, elapsed, target, camera_fps=30):
    """
    在 overlay 左上角绘制采集进度条。

    参数:
        overlay: 目标图像 (原地修改)
        mode: "time" | "fps" | "manual"
        elapsed: 当前周期已过秒数
        target: time 模式下为 save_interval(秒),
                fps 模式下为 target_fps(Hz)
        camera_fps: 相机最大帧率，用于判断 (max) 标签
    """
    bar_w, bar_h = 400, 24
    bar_x, bar_y = 10, 10

    if mode == "time":
        interval = target  # target 就是 save_interval 秒数
        remaining = max(0, interval - elapsed)
        fill = (
            min(bar_w, int((elapsed / interval) * bar_w))
            if interval > 0
            else bar_w
        )
        bar_color = (0, 200, 0)
        max_s = "(max)" if target >= 60 else ""
        status = f"TIME  {target}s{max_s}  |  Next: {remaining:.1f}s"

    elif mode == "fps":
        interval = 1.0 / target  # target 就是 target_fps
        remaining = max(0, interval - elapsed)
        fill = (
            min(bar_w, int((elapsed / interval) * bar_w))
            if interval > 0
            else bar_w
        )
        bar_color = (200, 100, 0)
        max_s = "(max)" if target >= camera_fps else ""
        status = f"FPS  {target}hz{max_s}  |  Next: {remaining:.2f}s"

    else:  # manual
        fill = 0
        bar_color = (200, 200, 200)
        status = "MANUAL  |  Press S to save"

    cv2.rectangle(
        overlay, (bar_x, bar_y),
        (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1,
    )
    if fill > 0:
        cv2.rectangle(
            overlay, (bar_x, bar_y),
            (bar_x + fill, bar_y + bar_h), bar_color, -1,
        )
    cv2.rectangle(
        overlay, (bar_x, bar_y),
        (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1,
    )

    draw_status_text(overlay, status)


def draw_status_text(overlay, text):
    """在进度条右侧绘制状态文字（白色 + 黑色描边）。"""
    cv2.putText(
        overlay, text, (420, 29),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (0, 0, 0), 4, cv2.LINE_AA,
    )
    cv2.putText(
        overlay, text, (420, 29),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (255, 255, 255), 2, cv2.LINE_AA,
    )


def draw_hint_bar(overlay):
    """在图像底部绘制快捷键提示条。"""
    hint = "[M]ode  [Up/Down]Param  [S]Save  [Q]Quit"
    cv2.putText(
        overlay, hint,
        (10, overlay.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (0, 0, 0), 3, cv2.LINE_AA,
    )
    cv2.putText(
        overlay, hint,
        (10, overlay.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (200, 200, 200), 1, cv2.LINE_AA,
    )
```

- [ ] **Step 2: 验证语法**

```bash
python -c "import ast; ast.parse(open('orbbec_infer/display.py').read()); print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add orbbec_infer/display.py
git commit -m "feat: add display.py — progress bar, status, hints overlay"
```

---

### Task 6: 创建 inference.py — YOLO 推理 + 可视化渲染

**Files:**
- Create: `orbbec_infer/inference.py`

**Interfaces:**
- Produces:
  - `create_model(model_path="best.pt") -> YOLO`
  - `generate_id_colors(max_ids=1000) -> dict`
  - `process_frame(model, color_image, depth, id_colors) -> overlay`

> **注意：** 按设计文档顺手修正项 #3：`np.random.seed(42)` 移至本文件顶部。

- [ ] **Step 1: 编写 inference.py**

```python
"""
YOLO 实例分割 + BotSORT 跟踪 + 可视化渲染。
"""
import cv2
import numpy as np
from ultralytics import YOLO

np.random.seed(42)


def create_model(model_path="best.pt"):
    """加载 YOLO 模型。"""
    return YOLO(model_path)


def generate_id_colors(max_ids=1000):
    """为每个 track ID 预生成随机颜色。"""
    return {
        i: np.random.randint(0, 255, size=3).tolist()
        for i in range(max_ids)
    }


def process_frame(model, color_image, depth, id_colors):
    """
    对一帧图像执行 YOLO 推理 + 跟踪 + 可视化渲染。

    参数:
        model: YOLO 模型实例
        color_image: BGR 彩色图 (numpy array)
        depth: 深度图 (float32, 单位 mm)
        id_colors: track ID → RGB 颜色映射

    返回:
        overlay: 带检测框、mask、标签、距离的标注图 (BGR)
    """
    overlay = color_image.copy()
    results = model.track(
        color_image, persist=True, tracker="botsort.yaml", conf=0.6
    )[0]

    masks = results.masks
    boxes = results.boxes
    edge_thresh = 5
    img_h, img_w = color_image.shape[:2]
    combined_mask = np.zeros((img_h, img_w, 3), dtype=np.uint8)

    if masks is not None and boxes is not None and boxes.id is not None:
        track_ids = boxes.id.cpu().numpy().astype(int)
        cls_ids = (
            boxes.cls.cpu().numpy().astype(int)
            if boxes.cls is not None
            else np.zeros_like(track_ids)
        )
        box_xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        mask_data = masks.data.cpu().numpy()

        class_names = model.names if hasattr(model, "names") else results.names

        for track_id, cls_id, mask_flat, score, (x1, y1, x2, y2) in zip(
            track_ids, cls_ids, mask_data, scores, box_xyxy
        ):
            if track_id >= len(id_colors):
                continue

            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            if x1 < edge_thresh or x2 > img_w - edge_thresh:
                continue

            color = id_colors[track_id]

            # ---- mask 渲染 ----
            mask = cv2.resize(
                mask_flat, (img_w, img_h), interpolation=cv2.INTER_NEAREST
            )
            binary_mask = (mask > 0.5).astype(np.uint8)
            colored_mask = np.zeros((img_h, img_w, 3), dtype=np.uint8)
            colored_mask[:, :, 0] = binary_mask * color[2]  # BGR
            colored_mask[:, :, 1] = binary_mask * color[1]
            colored_mask[:, :, 2] = binary_mask * color[0]
            combined_mask = cv2.max(combined_mask, colored_mask)

            # ---- 边界框 ----
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

            # ---- 类别标签 ----
            cls_name = (
                class_names.get(cls_id, f"cls_{cls_id}")
                if isinstance(class_names, dict)
                else (
                    class_names[cls_id]
                    if cls_id < len(class_names)
                    else f"cls_{cls_id}"
                )
            )
            label = f"{cls_name} {score:.2f}"

            cv2.putText(
                overlay, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 3, cv2.LINE_AA,
            )
            cv2.putText(
                overlay, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                color, 2, cv2.LINE_AA,
            )

            # ---- 距离标签（框中心点深度） ----
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            dist = depth[cy, cx]
            if dist == 0.0:
                y0, y1d = max(cy - 1, 0), min(cy + 2, depth.shape[0])
                x0, x1d = max(cx - 1, 0), min(cx + 2, depth.shape[1])
                patch = depth[y0:y1d, x0:x1d]
                nonzero = patch[patch > 0]
                if len(nonzero) > 0:
                    dist = np.median(nonzero)
            if dist > 0:
                dist_label = f"  {dist / 1000:.2f}m"
                cv2.putText(
                    overlay, dist_label, (x1, y1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 4, cv2.LINE_AA,
                )
                cv2.putText(
                    overlay, dist_label, (x1, y1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA,
                )

        # ---- mask 叠加 ----
        if combined_mask.shape[:2] != overlay.shape[:2]:
            combined_mask = cv2.resize(
                combined_mask, (overlay.shape[1], overlay.shape[0])
            )
        overlay = cv2.addWeighted(overlay, 0.6, combined_mask, 0.4, 0)

    return overlay
```

- [ ] **Step 2: 验证语法**

```bash
python -c "import ast; ast.parse(open('orbbec_infer/inference.py').read()); print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add orbbec_infer/inference.py
git commit -m "feat: add inference.py — YOLO tracking, mask/box/label rendering"
```

---

### Task 7: 创建 main.py — 胶水层 + 主循环

**Files:**
- Create: `orbbec_infer/main.py`

**Interfaces:**
- Consumes:
  - `camera.setup_camera() -> (pipeline, intrinsics, camera_fps)`
  - `inference.create_model(model_path) -> YOLO`
  - `inference.generate_id_colors(max_ids) -> dict`
  - `inference.process_frame(model, color_image, depth, id_colors) -> overlay`
  - `display.draw_progress_bar(overlay, mode, elapsed, target, camera_fps)`
  - `display.draw_hint_bar(overlay)`
  - `save.save_rgbd(rgb, depth, save_dir) -> timestamp`
  - `save.save_overlay(overlay, timestamp, save_dir) -> path`
  - `utils.frame_to_bgr_image(color_frame) -> color_image`
- Produces:
  - `main()` — 主入口函数

- [ ] **Step 1: 编写 main.py**

```python
"""
主入口：CLI 参数解析、模式管理、键盘控制、主循环调度。
"""
import time
import argparse
import cv2
import numpy as np

from orbbec_infer import camera, inference, display, save, utils


def main():
    # ---- 相机启动 ----
    pipeline, intrinsics, camera_fps = camera.setup_camera()
    if pipeline is None:
        return

    print(f"[INFO] Camera FPS cap: {camera_fps}")

    # ---- YOLO 模型 ----
    model = inference.create_model("best.pt")
    id_colors = inference.generate_id_colors()

    # ---- CLI 参数 ----
    parser = argparse.ArgumentParser(
        description="YOLO + Orbbec RGB-D Recorder"
    )
    parser.add_argument(
        "-m", "--mode", choices=["time", "fps", "manual"],
        default="time", help="Capture mode (default: time)",
    )
    parser.add_argument(
        "-i", "--interval", type=int, default=2,
        help="Time interval in seconds for 'time' mode (1-60, default: 2)",
    )
    parser.add_argument(
        "-f", "--fps", type=int, default=5, dest="target_fps",
        help="Target capture frequency in Hz for 'fps' mode (1-30, default: 5)",
    )
    args = parser.parse_args()

    mode = args.mode
    save_interval = max(1, min(60, args.interval))
    target_fps = max(1, min(30, args.target_fps))

    if mode == "fps" and target_fps > camera_fps:
        print(
            f"[INFO] Target FPS ({target_fps}) "
            f"capped to camera max: {camera_fps}hz"
        )
        target_fps = camera_fps

    last_save_time = time.time()

    # ---- 启动提示 ----
    print("\n===== RGB-D Recorder =====")
    print(f"Mode: {mode.upper()} (press M to cycle)")
    print("M       : cycle mode (time -> fps -> manual)")
    print("UP/DOWN : adjust interval (+/- 1s or 1hz)")
    print("S       : manual save (works in all modes)")
    print("Q / ESC : Quit")
    print("==========================\n")

    while True:
        # ---- 取帧 ----
        frames = pipeline.wait_for_frames(1000)
        if frames is None:
            continue

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue

        # ---- 深度数据 ----
        depth_raw = np.frombuffer(
            depth_frame.get_data(), dtype=np.uint16
        )
        depth_raw = depth_raw.reshape(
            (depth_frame.get_height(), depth_frame.get_width())
        )
        depth = depth_raw.astype(np.float32) * depth_frame.get_depth_scale()

        # ---- RGB 转 BGR ----
        color_image = utils.frame_to_bgr_image(color_frame)
        if color_image is None:
            continue

        # ---- YOLO 推理 + 可视化 ----
        overlay = inference.process_frame(
            model, color_image, depth, id_colors
        )

        # ---- UI 叠加 ----
        now = time.time()
        elapsed = now - last_save_time

        if mode == "time":
            target = save_interval
        elif mode == "fps":
            target = target_fps
        else:
            target = 0

        display.draw_progress_bar(overlay, mode, elapsed, target, camera_fps)
        display.draw_hint_bar(overlay)

        # ---- 显示 ----
        cv2.imshow("tracking", overlay)

        # ---- 键盘 ----
        key = cv2.waitKey(1) & 0xFF

        # 检测窗口关闭（点 X）
        try:
            if cv2.getWindowProperty("tracking", cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

        # Q / ESC 退出
        if key == ord("q") or key == 27:
            break

        # M — 循环切换模式
        elif key == ord("m"):
            if mode == "time":
                mode = "fps"
            elif mode == "fps":
                mode = "manual"
            else:
                mode = "time"
            print(f"[MODE] {mode.upper()}")
            last_save_time = now

        # ↑ / + — 参数 +1
        elif key == 82 or key == 43:
            if mode == "time":
                save_interval = min(60, save_interval + 1)
                max_tag = " (max)" if save_interval >= 60 else ""
                print(f"[INTERVAL] {save_interval}s{max_tag}")
            elif mode == "fps":
                target_fps = min(camera_fps, target_fps + 1)
                max_tag = " (max)" if target_fps >= camera_fps else ""
                print(f"[FPS] {target_fps}hz{max_tag}")

        # ↓ / - — 参数 -1
        elif key == 84 or key == 45:
            if mode == "time":
                save_interval = max(1, save_interval - 1)
                print(f"[INTERVAL] {save_interval}s")
            elif mode == "fps":
                target_fps = max(1, target_fps - 1)
                print(f"[FPS] {target_fps}hz")

        # ---- 保存判断 ----
        should_save = False
        if mode == "time":
            should_save = now - last_save_time >= save_interval
        elif mode == "fps":
            interval = 1.0 / target_fps
            should_save = now - last_save_time >= interval

        if should_save or key == ord("s"):
            last_save_time = now
            ts = save.save_rgbd(color_image.copy(), depth_raw)
            save.save_overlay(overlay.copy(), ts)

    pipeline.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 验证语法**

```bash
python -c "import ast; ast.parse(open('orbbec_infer/main.py').read()); print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add orbbec_infer/main.py
git commit -m "feat: add main.py — CLI, mode mgmt, keyboard, main loop"
```

---

### Task 8: 创建 run.py 入口 + 删除旧文件

**Files:**
- Create: `run.py`
- Delete: `yolo_infer_mask_orbbec.py`

- [ ] **Step 1: 编写 run.py**

```python
from orbbec_infer.main import main; main()
```

- [ ] **Step 2: 删除旧主文件**

```bash
git rm yolo_infer_mask_orbbec.py
```

- [ ] **Step 3: 验证最终目录结构**

```bash
echo "=== 包内文件 ===" && ls -la orbbec_infer/ && echo "=== 根目录 ===" && ls *.py *.pt 2>/dev/null
```

Expected: `orbbec_infer/` 下有 `__init__.py`, `camera.py`, `inference.py`, `display.py`, `save.py`, `utils.py`, `main.py`；根目录有 `run.py` 和 `best.pt`；`yolo_infer_mask_orbbec.py` 已删除。

- [ ] **Step 4: 验证导入链路**

```bash
python -c "from orbbec_infer.main import main; print('Import OK')"
```

Expected: `Import OK`（注意：此环境没有 pyorbbecsdk/ultralytics，只要 Python 没有语法错误即可，ImportError 可以忽略）。

- [ ] **Step 5: Commit**

```bash
git add run.py
git commit -m "refactor: add run.py entry point, remove old monolithic file"
```

---

### Task 9: 最终验证

- [ ] **Step 1: 对比旧文件确认无遗漏**

```bash
echo "旧文件函数列表:" && grep -n "^def \|^# ==\|^# -" yolo_infer_mask_orbbec.py 2>/dev/null || echo "(已删除)" && echo "---" && echo "新文件函数列表:" && grep -rn "^def \|^class " orbbec_infer/
```

Expected: 旧文件已删除或所有函数都已迁移到新模块中。

- [ ] **Step 2: 检查有无对旧路径的残留引用**

```bash
grep -r "yolo_infer_mask_orbbec" . --include="*.py" --include="*.md" 2>/dev/null | grep -v ".git" | grep -v "docs/"
```

Expected: 无输出（docs/ 下的设计文档提到旧文件名是正常的，运行时代码不应引用）。

- [ ] **Step 3: 提交最终检查结果**

```bash
git status
```
