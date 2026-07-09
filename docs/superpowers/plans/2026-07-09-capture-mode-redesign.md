# Capture Mode Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the binary `auto_mode` boolean with a three-mode system (`time`/`fps`/`manual`) and add CLI argument parsing for launch-time mode selection.

**Architecture:** Single-file change to `yolo_infer_mask_orbbec.py`. Add `argparse` at the top of `main()`, change `auto_mode` boolean to a `mode` string, add FPS frame-counting logic using hardware `Frame.get_index()`, and update the status bar for all three modes.

**Tech Stack:** Python 3.10, pyorbbecsdk, OpenCV, argparse (stdlib)

## Global Constraints

- Single-file change: `yolo_infer_mask_orbbec.py` only
- No new dependencies
- Mode names: `"time"`, `"fps"`, `"manual"`
- `--interval` range: 1–60, default 2
- `--fps` range: 1–30, default 5
- `camera_fps` default: 30 if `get_fps()` returns 0 or None
- Fallback to software frame counter if `get_index()` returns None


### Task 1: Implement three-mode system + CLI in yolo_infer_mask_orbbec.py

**Files:**
- Modify: `yolo_infer_mask_orbbec.py`

**Interfaces:**
- Produces: `main()` accepts `sys.argv` via argparse for `--mode`/`-m`, `--interval`/`-i`, `--fps`/`-f`
- Internal state: `mode: str` (`"time"` | `"fps"` | `"manual"`), `save_interval: int`, `target_fps: int`, `last_capture_frame_idx: int`

---

- [ ] **Step 1: Add `import argparse` at the top of the file**

At line 7 (after `import subprocess`), add:

```python
import argparse
```

---

- [ ] **Step 2: Add argparse block at the start of `main()`**

Replace the existing state init block (lines 333–343):

```python
    # ---- 保存模式 ----
    auto_mode = True          # True=自动定时保存, False=按S手动保存
    save_interval = 2.0       # 自动模式间隔（秒）
    last_save_time = time.time()

    print("\n===== RGB-D Recorder =====")
    print("Mode: AUTO (press M to toggle)")
    print("UP/DOWN : adjust interval (+/- 1s)")
    print("S       : manual save (or shutter in auto mode)")
    print("Q / ESC : Quit")
    print("==========================\n")
```

With:

```python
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
```

---

- [ ] **Step 3: Get camera FPS after pipeline start**

After `pipeline.start(config)` (line 325), insert:

```python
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
```

---

- [ ] **Step 4: Rewrite status bar section (lines ~486–518)**

Replace the entire status bar block with:

```python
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
```

---

- [ ] **Step 5: Rewrite key handling (lines ~539–559)**

Replace the mode toggle and interval adjustment:

```python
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
```

---

- [ ] **Step 6: Rewrite save trigger logic (lines ~561–577)**

Replace:

```python
        # =========================
        # 自动保存 或 S 手动保存
        # =========================
        if (auto_mode and now - last_save_time >= save_interval) or (key == ord('s')):
            last_save_time = now

            rgb = color_image.copy()
            overlay_out = overlay.copy()
            depth_scale = depth_frame.get_depth_scale()

            ts = save_rgbd(rgb, depth_raw, intrinsics, depth_scale)

            # 带标注的 overlay，与 rgb/depth 同名
            overlay_dir = os.path.join("dataset", "overlay")
            os.makedirs(overlay_dir, exist_ok=True)
            cv2.imwrite(f"{overlay_dir}/{ts}.png", overlay_out)
            print(f"[SAVE] overlay -> {overlay_dir}/{ts}.png")
```

With:

```python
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
```

---

- [ ] **Step 7: Commit**

```bash
git add yolo_infer_mask_orbbec.py
git commit -m "feat: add three-mode capture system (time/fps/manual) with CLI entry"
```

Co-Authored-By: Claude <noreply@anthropic.com>
```
