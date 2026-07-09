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
