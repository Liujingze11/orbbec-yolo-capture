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
