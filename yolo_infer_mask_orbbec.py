from pyorbbecsdk import *
import cv2
import numpy as np
import time
import os
import json
import subprocess
import argparse
from utils import frame_to_bgr_image
from ultralytics import YOLO

# =========================
# 获取内参（只调用一次）
# =========================
def get_intrinsics(pipeline):
    try:
        param = pipeline.get_camera_param()

        rgb = param.rgb_intrinsic
        depth = param.depth_intrinsic
        print(f"[INFO] RGB Intrinsics: fx={rgb.fx}, fy={rgb.fy}, cx={rgb.cx}, cy={rgb.cy}, width={rgb.width}, height={rgb.height}")
        print(f"[INFO] Depth Intrinsics: fx={depth.fx}, fy={depth.fy}, cx={depth.cx}, cy={depth.cy}, width={depth.width}, height={depth.height}")
        return {
            "rgb": {
                "fx": rgb.fx,
                "fy": rgb.fy,
                "cx": rgb.cx,
                "cy": rgb.cy,
                "width": rgb.width,
                "height": rgb.height
            },
            "depth": {
                "fx": depth.fx,
                "fy": depth.fy,
                "cx": depth.cx,
                "cy": depth.cy,
                "width": depth.width,
                "height": depth.height
            }
        }

    except Exception as e:
        print("[WARN] failed to get intrinsics:", e)
        return None


# =========================
# 保存 RGB-D 数据
# =========================
def save_rgbd(rgb, depth, intrinsics, depth_scale, save_dir="dataset"):
    os.makedirs(save_dir, exist_ok=True)

    rgb_dir = os.path.join(save_dir, "rgb")
    depth_dir = os.path.join(save_dir, "depth")

    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S_") + f"{int(time.time() * 1000) % 1000:03d}"

    # RGB
    cv2.imwrite(f"{save_dir}/rgb/{ts}.png", rgb)

    # Depth（原始 aligned depth）
    depth_raw = depth.astype(np.uint16)
    cv2.imwrite(f"{save_dir}/depth/{ts}.png", depth_raw)

    print(f"[SAVE] {ts}")
    return ts  # 返回时间戳，供 overlay 复用


# =========================
# ⭐ 自动配置网口 IP（确保能连通相机网段）
# =========================
def ensure_network_config(camera_ip="192.168.1.10", host_ip="192.168.1.100", prefix=24):
    """
    自动检测哪个网口插了线（carrier=1），如果没有 192.168.1.x 网段的 IP 就配上。
    解决：相机插在 USB 网卡上，但 USB 网卡没配 IP 导致连不上的问题。
    """
    # 1. 快速检查：相机是否已经可达
    ret = subprocess.run(
        ["ping", "-c", "1", "-W", "1", camera_ip],
        capture_output=True
    )
    if ret.returncode == 0:
        print(f"[NET] ✅ Camera {camera_ip} already reachable.")
        return True

    print(f"[NET] Camera {camera_ip} not reachable, auto-configuring network...")

    # 2. 扫描所有网络接口，找出有 carrier（插了网线）的
    subnet_prefix = ".".join(host_ip.split(".")[:3]) + "."  # e.g., "192.168.1."
    interfaces = []

    for iface in os.listdir("/sys/class/net"):
        # 只处理以太网接口（en*/eth*），跳过 lo、wl*（WiFi）、ww*、docker 等
        if iface == "lo" or not (iface.startswith("en") or iface.startswith("eth")):
            continue

        # 读取 carrier 状态
        carrier_file = f"/sys/class/net/{iface}/carrier"
        try:
            with open(carrier_file, "r") as f:
                carrier = int(f.read().strip())
        except (IOError, ValueError):
            continue

        # 获取该接口已有的 IPv4 地址
        result = subprocess.run(
            ["ip", "-o", "-4", "addr", "show", iface],
            capture_output=True, text=True
        )
        ips = []
        for line in result.stdout.splitlines():
            parts = line.split()
            for p in parts:
                if "/" in p and p[0].isdigit():
                    ips.append(p)

        interfaces.append({"name": iface, "carrier": carrier, "ips": ips})

    # 3. 检查是否已有接口在相机网段且 carrier=1
    for iface in interfaces:
        for ip in iface["ips"]:
            if ip.startswith(subnet_prefix) and iface["carrier"] == 1:
                print(f"[NET] ✅ {iface['name']} already has {ip} with carrier UP.")
                return True

    # 4. 找到目标接口：有 carrier 但没有同网段 IP
    target_iface = None
    for iface in interfaces:
        if iface["carrier"] == 1:
            has_subnet_ip = any(ip.startswith(subnet_prefix) for ip in iface["ips"])
            if not has_subnet_ip:
                target_iface = iface["name"]
                break

    # 5. 如果没找到，尝试把无 carrier 接口上已有的同网段 IP 迁移过来
    if target_iface is None:
        for iface in interfaces:
            for ip in iface["ips"]:
                if ip.startswith(subnet_prefix) and iface["carrier"] == 0:
                    print(f"[NET] {iface['name']} has {ip} but NO cable. "
                          f"Removing it and reassigning...")
                    subprocess.run(
                        ["sudo", "ip", "addr", "del", ip, "dev", iface["name"]],
                        capture_output=True
                    )
                    # 找第一个有 carrier 的接口
                    for if2 in interfaces:
                        if if2["carrier"] == 1:
                            target_iface = if2["name"]
                            break
                    break

    # 6. 还没找到？取第一个有 carrier 的接口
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
                print(f"[NET] Removing conflicting IP {ip} from {iface['name']}...")
                subprocess.run(
                    ["sudo", "ip", "addr", "del", ip, "dev", iface["name"]],
                    capture_output=True
                )

    # 8. 配置 IP
    print(f"[NET] Configuring {target_iface} with {ip_with_prefix}...")
    ret = subprocess.run(
        ["sudo", "ip", "addr", "add", ip_with_prefix, "dev", target_iface],
        capture_output=True, text=True
    )
    if ret.returncode != 0:
        print(f"[NET] ❌ Failed (need sudo): {ret.stderr.strip()}")
        print(f"[NET]    Run manually: sudo ip addr add {ip_with_prefix} dev {target_iface}")
        return False

    # 9. 验证连通性
    time.sleep(1)
    ret = subprocess.run(
        ["ping", "-c", "2", "-W", "2", camera_ip],
        capture_output=True
    )
    if ret.returncode == 0:
        print(f"[NET] ✅ Success! {target_iface} configured, camera reachable.")
        return True
    else:
        print(f"[NET] ⚠️  IP configured but camera still not reachable.")
        print(f"[NET]    Check if camera is powered on and IP is {camera_ip}")
        return False


# =========================
# 连接 Gemini 435Le 网络设备
# =========================
GEMINI_435LE_PRODUCT_ID = 0x0815
GEMINI_335LE_PRODUCT_ID = 0x080E
DEFAULT_CAMERA_IP = "192.168.1.10"
DEFAULT_CAMERA_PORT = 8090


def create_net_device(ip=DEFAULT_CAMERA_IP, port=DEFAULT_CAMERA_PORT):
    """通过以太网连接 Gemini 435Le"""
    ctx = Context()
    print(f"[INFO] Connecting to Gemini 435Le at {ip}:{port}...")
    device = ctx.create_net_device(ip, port)
    if device is None:
        print("[ERROR] Failed to create net device.")
        print("  Check: 1) Camera powered on  2) IP correct")
        print(f"         Try: ping {ip}")
        return None
    info = device.get_device_info()
    print(f"[INFO] Connected: {info.get_name()}, PID=0x{info.get_pid():04X}, SN={info.get_serial_number()}")
    return device


# =========================
# 获取 stream config（HW D2C）
# =========================
def get_stream_config(pipeline, pid=None):
    config = Config()

    profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    SUPPORTED_PIDS = {GEMINI_435LE_PRODUCT_ID, GEMINI_335LE_PRODUCT_ID}

    # 网口 Gemini 设备：优先用 MJPEG（而非 RGB）
    preferred_formats = (
        [OBFormat.MJPG, OBFormat.RGB] if pid in SUPPORTED_PIDS
        else [OBFormat.RGB, OBFormat.MJPG]
    )

    for color_format in preferred_formats:
        for i in range(len(profile_list)):
            color_profile = profile_list[i]

            if color_profile.get_format() != color_format:
                continue

            depth_profile_list = pipeline.get_d2c_depth_profile_list(
                color_profile,
                OBAlignMode.HW_MODE
            )

            if len(depth_profile_list) == 0:
                continue

            depth_profile = depth_profile_list[0]
            print(f"[INFO] Using color: {color_profile.get_width()}x{color_profile.get_height()} "
                  f"@{color_profile.get_fps()}fps, format={color_format}")
            print(f"[INFO] Using depth: {depth_profile.get_width()}x{depth_profile.get_height()} "
                  f"@{depth_profile.get_fps()}fps, format={depth_profile.get_format()}")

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
            print(f"[WARN] Fallback: color={color_profile.get_format()}, depth={depth_profile.get_format()}")
            config.enable_stream(color_profile)
            config.enable_stream(depth_profile)
            config.set_align_mode(OBAlignMode.HW_MODE)
            return config

    print("[ERROR] No valid stream config found.")
    return None


# =========================
# 主程序
# =========================
def main():
    # =========================
    # ⭐ 自动配置网口 IP（确保能连通相机）
    # =========================
    if not ensure_network_config(DEFAULT_CAMERA_IP):
        print("[ERROR] Network setup failed. Cannot reach camera.")
        return

    # =========================
    # ⭐ 通过以太网连接 Gemini 435Le
    # =========================
    device = create_net_device(DEFAULT_CAMERA_IP, DEFAULT_CAMERA_PORT)
    if device is None:
        return

    pid = device.get_device_info().get_pid()

    model = YOLO('best.pt')
    np.random.seed(42)
    max_ids = 1000
    id_colors = {i: np.random.randint(0, 255, size=3).tolist() for i in range(max_ids)}

    pipeline = Pipeline(device)

    try:
        pipeline.enable_frame_sync()
    except Exception as e:
        print("frame sync error:", e)

    config = get_stream_config(pipeline, pid=pid)
    if config is None:
        print("Failed to get stream config")
        return

    pipeline.start(config)

    # ---- 获取相机帧率（fps 模式用） ----
    camera_fps = 30  # 默认值
    try:
        enabled_profiles = config.get_enabled_stream_profile_list()
        for i in range(len(enabled_profiles)):
            profile = enabled_profiles[i]
            if hasattr(profile, 'as_video_stream_profile'):
                vsp = profile.as_video_stream_profile()
                if vsp is not None and vsp.get_type() == OBSensorType.COLOR_SENSOR:
                    fps = vsp.get_fps()
                    if fps and fps > 0:
                        camera_fps = fps
                    break
        print(f"[INFO] Camera FPS: {camera_fps}")
    except Exception as e:
        print(f"[WARN] Could not read camera FPS, using default {camera_fps}: {e}")

    # =========================
    # ⭐ 内参只获取一次（关键）
    # =========================
    intrinsics = get_intrinsics(pipeline)
    print(f"[INFO] Intrinsics: {json.dumps(intrinsics, indent=2)}")

    # ---- CLI 参数解析 ----
    parser = argparse.ArgumentParser(description="YOLO + Orbbec RGB-D Recorder")
    parser.add_argument("-m", "--mode", choices=["time", "fps", "manual"],
                        default="time", help="Capture mode (default: time)")
    parser.add_argument("-i", "--interval", type=int, default=2,
                        help="Time interval in seconds for 'time' mode (1-60, default: 2)")
    parser.add_argument("-f", "--fps", type=int, default=5, dest="target_fps",
                        help="Target capture frequency in Hz for 'fps' mode (1-30, default: 5)")
    args = parser.parse_args()

    mode = args.mode
    save_interval = max(1, min(60, args.interval))
    target_fps = max(1, min(30, args.target_fps))

    last_save_time = time.time()
    last_capture_frame_idx = -1   # fps 模式用，-1 保证首帧立即保存

    print("\n===== RGB-D Recorder =====")
    print(f"Mode: {mode.upper()} (press M to cycle)")
    print("M       : cycle mode (time -> fps -> manual)")
    print("UP/DOWN : adjust interval (+/- 1s or 1hz)")
    print("S       : manual save (works in all modes)")
    print("Q / ESC : Quit")
    print("==========================\n")

    while True:

        frames = pipeline.wait_for_frames(1000)
        if frames is None:
            continue

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        # ⭐ 提前提取 depth（供 YOLO 标签使用）
        depth_raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_raw = depth_raw.reshape(
            (depth_frame.get_height(), depth_frame.get_width())
        )
        depth = depth_raw.astype(np.float32) * depth_frame.get_depth_scale()

        # =========================
        # RGB
        # =========================
        color_image = frame_to_bgr_image(color_frame)
        if color_image is None:
            continue

        overlay = color_image.copy()
        results = model.track(color_image, persist=True, tracker="botsort.yaml", conf=0.6)[0]

        masks = results.masks
        boxes = results.boxes
        edge_thresh=5
        # 原图尺寸
        img_h, img_w = color_image.shape[:2]
        # 与原图同尺寸
        combined_mask = np.zeros((img_h, img_w, 3), dtype=np.uint8)

        if masks is not None and boxes is not None and boxes.id is not None:
            track_ids = boxes.id.cpu().numpy().astype(int)
            cls_ids = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.zeros_like(track_ids)

            box_xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            mask_data = masks.data.cpu().numpy()
            mask_h, mask_w = masks.shape[-2], masks.shape[-1]

            # 类别名称映射
            class_names = model.names if hasattr(model, 'names') else results.names

            for track_id, cls_id, mask_flat, score, (x1, y1, x2, y2) in zip(track_ids, cls_ids, mask_data, scores, box_xyxy):
                if track_id >= max_ids:
                    continue

                if x1 < edge_thresh or x2 > img_w - edge_thresh:
                    continue

                color = id_colors[int(track_id/1000)]
                mask = cv2.resize(
                    mask_flat,
                    (img_w, img_h),
                    interpolation=cv2.INTER_NEAREST
                )

                binary_mask = (mask > 0.5).astype(np.uint8)

                colored_mask = np.zeros((img_h, img_w, 3), dtype=np.uint8)

                colored_mask[:, :, 0] = binary_mask * color[0]
                colored_mask[:, :, 1] = binary_mask * color[1]
                colored_mask[:, :, 2] = binary_mask * color[2]

                combined_mask = cv2.max(combined_mask, colored_mask)

                # -----------------------------
                # 画框
                # xyxy已经是原图坐标
                # -----------------------------
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                cv2.rectangle(
                    overlay,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cls_name = class_names.get(cls_id, f"cls_{cls_id}") if isinstance(class_names, dict) else class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}"
                label = f"{cls_name} {score:.2f}"

                # 黑色描边（加粗轮廓，清晰可见）
                cv2.putText(
                    overlay, label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 3,
                    cv2.LINE_AA
                )
                # 彩色文字叠在上面
                cv2.putText(
                    overlay, label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    color, 2,
                    cv2.LINE_AA
                )

                # 距离标签（框中心点深度）
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                dist = depth[cy, cx]
                if dist == 0.0:
                    # 3x3 邻域中位数兜底
                    y0, y1d = max(cy-1, 0), min(cy+2, depth.shape[0])
                    x0, x1d = max(cx-1, 0), min(cx+2, depth.shape[1])
                    patch = depth[y0:y1d, x0:x1d]
                    nonzero = patch[patch > 0]
                    if len(nonzero) > 0:
                        dist = np.median(nonzero)
                if dist > 0:
                    dist_label = f"  {dist / 1000:.2f}m"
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

            # mask 和图像尺寸一致
            if combined_mask.shape[:2] != overlay.shape[:2]:
                combined_mask = cv2.resize(combined_mask, (overlay.shape[1], overlay.shape[0]))

            overlay = cv2.addWeighted(overlay, 0.6, combined_mask, 0.4, 0)

        # =========================
        # 状态栏 / 进度指示
        # =========================
        now = time.time()
        bar_w, bar_h = 400, 24
        bar_x, bar_y = 10, 10

        if mode == "time":
            elapsed = now - last_save_time
            remaining = max(0, save_interval - elapsed)
            fill = int((elapsed / save_interval) * bar_w) if save_interval > 0 else bar_w
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), (0, 200, 0), -1)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
            status = f"TIME  {save_interval}s  |  Next: {remaining:.1f}s"

        elif mode == "fps":
            interval_frames = max(1, camera_fps // target_fps)
            # 当前帧在间隔中的位置
            try:
                current_idx = color_frame.get_index()
            except Exception:
                current_idx = None
            if current_idx is None:
                # 兜底：软件帧计数器
                if not hasattr(main, '_fallback_frame_cnt'):
                    main._fallback_frame_cnt = 0
                main._fallback_frame_cnt += 1
                current_idx = main._fallback_frame_cnt

            frame_in_cycle = (current_idx - last_capture_frame_idx) % interval_frames if last_capture_frame_idx >= 0 else interval_frames
            fill = int((frame_in_cycle / interval_frames) * bar_w)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), (200, 100, 0), -1)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
            status = f"FPS  {target_fps}hz  |  Next: frame {frame_in_cycle}/{interval_frames}"

        else:  # manual
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
            status = "MANUAL  |  Press S to save"

        # 状态文字
        cv2.putText(overlay, status, (420, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(overlay, status, (420, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # 快捷键提示
        hint = "[M]ode  [Up/Down]Param  [S]Save  [Q]Quit"
        cv2.putText(overlay, hint, (10, overlay.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(overlay, hint, (10, overlay.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("tracking", overlay)

        # =========================
        # 可视化（仅显示）
        # =========================
        # depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
        # depth_vis = depth_vis.astype(np.uint8)
        # depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        #
        # # RGB + Depth overlay（显示用）
        # blended = cv2.addWeighted(color_image, 0.7, depth_vis, 0.3, 0)
        #
        # cv2.imshow("viewer", blended)

        key = cv2.waitKey(1) & 0xFF

        # =========================
        # Q / ESC 退出
        # =========================
        if key == ord('q') or key == 27:
            break

        # =========================
        # M — 循环切换模式: time -> fps -> manual -> time
        # =========================
        elif key == ord('m'):
            if mode == "time":
                mode = "fps"
            elif mode == "fps":
                mode = "manual"
            else:
                mode = "time"
            print(f"[MODE] {mode.upper()}")
            last_save_time = now
            last_capture_frame_idx = -1  # 重置，保证切模式后首帧保存

        # =========================
        # 上/下箭头 — 调节当前模式参数
        # =========================
        elif key == 82 or key == 43:   # 82 = Up arrow, 43 = '+'
            if mode == "time":
                save_interval = min(60, save_interval + 1)
                print(f"[INTERVAL] {save_interval}s")
            elif mode == "fps":
                target_fps = min(30, target_fps + 1)
                print(f"[FPS] {target_fps}hz")
        elif key == 84 or key == 45:   # 84 = Down arrow, 45 = '-'
            if mode == "time":
                save_interval = max(1, save_interval - 1)
                print(f"[INTERVAL] {save_interval}s")
            elif mode == "fps":
                target_fps = max(1, target_fps - 1)
                print(f"[FPS] {target_fps}hz")

        # =========================
        # 保存判断：time 计时 / fps 计帧 / manual 靠S键 / S键通用
        # =========================
        should_save = False

        if mode == "time":
            should_save = (now - last_save_time >= save_interval)
        elif mode == "fps":
            interval_frames = max(1, camera_fps // target_fps)
            try:
                current_idx = color_frame.get_index()
            except Exception:
                current_idx = None
            if current_idx is None:
                # 兜底：软件帧计数器
                if not hasattr(main, '_fallback_frame_cnt'):
                    main._fallback_frame_cnt = 0
                main._fallback_frame_cnt += 1
                current_idx = main._fallback_frame_cnt
            should_save = (current_idx - last_capture_frame_idx >= interval_frames)
        # manual 模式：should_save 保持 False，仅靠 S 键

        if should_save or key == ord('s'):
            last_save_time = now
            if mode == "fps":
                # S 键可能在 should_save=False 时触发，重新计算 interval_frames
                _interval = max(1, camera_fps // target_fps)
                try:
                    last_capture_frame_idx = color_frame.get_index()
                except Exception:
                    last_capture_frame_idx += _interval  # 兜底：按间隔推进

            rgb = color_image.copy()
            overlay_out = overlay.copy()
            depth_scale = depth_frame.get_depth_scale()

            ts = save_rgbd(rgb, depth_raw, intrinsics, depth_scale)

            # 带标注的 overlay，与 rgb/depth 同名
            overlay_dir = os.path.join("dataset", "overlay")
            os.makedirs(overlay_dir, exist_ok=True)
            cv2.imwrite(f"{overlay_dir}/{ts}.png", overlay_out)
            print(f"[SAVE] overlay -> {overlay_dir}/{ts}.png")

    pipeline.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()