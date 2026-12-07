"""
主入口：CLI 参数解析、模式管理、键盘控制、主循环调度。

保存操作在后台线程执行，避免 cv2.imwrite 阻塞主循环导致 GUI 卡顿。
"""
import os
import time
import argparse
import threading
import queue
import cv2
import numpy as np

import camera
import display
import save
import utils

# 模型路径以脚本目录解析，任意工作目录启动均可找到
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt")

# =========================
# YOLO 懒加载
# =========================
def init_inference(model_path):
    """best.pt 存在则懒加载 YOLO，返回 (inference, model, id_colors)；否则返回 None。"""
    if not os.path.exists(model_path):
        return None
    import inference
    return inference, inference.create_model(model_path), inference.generate_id_colors()


# =========================
# 后台保存线程
# =========================
def _save_worker(save_queue, stop_event, save_overlay):
    """后台线程：从队列中取帧，写入磁盘；save_overlay=False 时不写标注图。"""
    while not stop_event.is_set():
        try:
            item = save_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is None:  # 哨兵：退出信号
            break
        rgb, depth, overlay_img, ts = item
        try:
            save.save_rgbd(rgb, depth, timestamp=ts)
            if save_overlay:
                save.save_overlay(overlay_img, ts)
        except Exception as e:
            print(f"[SAVE ERROR] {e}")
        finally:
            save_queue.task_done()


def main():
    # ---- YOLO 模型（best.pt 存在才启用）----
    yolo = init_inference(MODEL_PATH)
    if yolo is not None:
        inference, model, id_colors = yolo
        print(f"[YOLO] ON ({MODEL_PATH})")
    else:
        print("[YOLO] OFF — capture only (best.pt not found)")

    # ---- 相机启动 ----
    pipeline, _, camera_fps = camera.setup_camera()
    if pipeline is None:
        return

    print(f"[INFO] Camera FPS cap: {camera_fps}")

    # ---- CLI 参数 ----
    parser = argparse.ArgumentParser(
        description="YOLO + Orbbec RGB-D Recorder"
    )
    parser.add_argument(
        "-m", "--mode", choices=["time", "fps", "manual"],
        default="time", help="Capture mode (default: time)",
    )
    parser.add_argument(
        "-i", "--interval", type=float, default=2.0,
        help="Time interval in seconds for 'time' mode (0.1-60, default: 2.0)",
    )
    parser.add_argument(
        "-f", "--fps", type=int, default=5, dest="target_fps",
        help="Target capture frequency in Hz for 'fps' mode (1-30, default: 5)",
    )
    args = parser.parse_args()

    mode = args.mode
    save_interval = max(0.1, min(60, args.interval))
    target_fps = max(1, min(30, args.target_fps))

    if mode == "fps" and target_fps > camera_fps:
        print(
            f"[INFO] Target FPS ({target_fps}) "
            f"capped to camera max: {camera_fps}hz"
        )
        target_fps = camera_fps

    next_save_time = time.time()  # 下一次保存的目标时间戳

    # ---- 后台保存线程 ----
    save_queue = queue.Queue(maxsize=30)
    stop_event = threading.Event()
    worker = threading.Thread(
        target=_save_worker, args=(save_queue, stop_event, yolo is not None),
        daemon=True
    )
    worker.start()

    # ---- 启动提示 ----
    print("\n===== RGB-D Recorder =====")
    print(f"Mode: {mode.upper()} (press M to cycle)")
    print("M       : cycle mode (time -> fps -> manual)")
    print("UP/DOWN : adjust interval (+/- 1s or 1hz)")
    print("S       : manual save (works in all modes)")
    print("Q / ESC : Quit")
    print("==========================\n")

    # ---- 性能计时 ----
    t_total = t_frame = t_infer = t_save = 0.0
    frame_count = 0

    while True:
        loop_start = time.time()

        # ---- 取帧 ----
        frames = pipeline.wait_for_frames(1000)
        t_frame = time.time() - loop_start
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

        # ---- YOLO 推理 + 可视化（无模型则直接用原图）----
        if yolo is not None:
            infer_start = time.time()
            overlay = inference.process_frame(model, color_image, depth, id_colors)
            t_infer = time.time() - infer_start
        else:
            overlay = color_image.copy()
            t_infer = 0.0

        # ---- UI 叠加 ----
        now = time.time()

        if mode == "time":
            target = save_interval
            save_interval_sec = save_interval
        elif mode == "fps":
            target = target_fps
            save_interval_sec = 1.0 / target_fps
        else:
            target = 0
            save_interval_sec = 0

        if save_interval_sec > 0:
            remaining = max(0, next_save_time - now)
            elapsed = save_interval_sec - remaining
        else:
            elapsed = 0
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
            next_save_time = now  # 切换模式时立即重置计时

        # ↑ / + — 参数 +1
        elif key == 82 or key == 43:
            if mode == "time":
                step = 1.0 if save_interval >= 1.0 else 0.1
                save_interval = min(60, save_interval + step)
                max_tag = " (max)" if save_interval >= 60 else ""
                print(f"[INTERVAL] {save_interval}s{max_tag}")
            elif mode == "fps":
                target_fps = min(camera_fps, target_fps + 1)
                max_tag = " (max)" if target_fps >= camera_fps else ""
                print(f"[FPS] {target_fps}hz{max_tag}")

        # ↓ / - — 参数 -1
        elif key == 84 or key == 45:
            if mode == "time":
                step = 1.0 if save_interval > 1.0 else 0.1
                save_interval = max(0.1, save_interval - step)
                print(f"[INTERVAL] {save_interval}s")
            elif mode == "fps":
                target_fps = max(1, target_fps - 1)
                print(f"[FPS] {target_fps}hz")

        # ---- 保存判断 ----
        should_save = False
        if mode == "time" or mode == "fps":
            if now >= next_save_time:
                should_save = True
                # 按固定间隔推进下一次保存时间，防止保存耗时导致"每帧必存"
                next_save_time += save_interval_sec
                # 如果已经落后太多（比如刚切换模式），直接跳到下一拍
                if next_save_time <= now:
                    next_save_time = now + save_interval_sec

        if should_save or key == ord("s"):
            if key == ord("s"):
                next_save_time = now + save_interval_sec if save_interval_sec > 0 else now
            # 非阻塞入队：队列满则丢弃最旧帧，保证主循环不卡
            try:
                save_queue.put_nowait((
                    color_image.copy(),
                    depth_raw.copy(),
                    overlay.copy(),
                    time.strftime("%Y%m%d_%H%M%S_") + f"{int(time.time() * 1000) % 1000:03d}",
                ))
            except queue.Full:
                # 丢弃旧帧腾出空间
                try:
                    save_queue.get_nowait()
                    save_queue.task_done()
                except queue.Empty:
                    pass
                try:
                    save_queue.put_nowait((
                        color_image.copy(),
                        depth_raw.copy(),
                        overlay.copy(),
                        time.strftime("%Y%m%d_%H%M%S_") + f"{int(time.time() * 1000) % 1000:03d}",
                    ))
                except queue.Full:
                    pass  # 实在放不下就丢弃
                t_save = time.time() - now

        # ---- 每 20 帧输出一次性能摘要 ----
        frame_count += 1
        t_total += time.time() - loop_start
        if frame_count % 20 == 0:
            avg_total = t_total / 20 * 1000
            print(
                f"[TIMING] frame={frame_count} | "
                f"avg_loop={avg_total:.0f}ms | "
                f"wait_frame={t_frame*1000:.0f}ms | "
                f"infer={t_infer*1000:.0f}ms | "
                f"save_queue={t_save*1000:.1f}ms | "
                f"effective_fps={1000/avg_total:.1f}"
            )
            t_total = 0.0

    # ---- 清理 ----
    stop_event.set()
    save_queue.put(None)  # 哨兵，通知 worker 退出
    worker.join(timeout=3.0)
    pipeline.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
