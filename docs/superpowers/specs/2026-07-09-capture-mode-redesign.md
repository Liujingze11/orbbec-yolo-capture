# Capture Mode Redesign: Three-Mode System + CLI Entry

**Date:** 2026-07-09
**Status:** Approved

## Overview

Replace the binary `auto_mode` boolean with a three-mode string-based system: `time` (interval by seconds), `fps` (interval by frame count derived from target Hz), and `manual` (shutter on key press). Add CLI arguments to set the initial mode and its parameter at launch.

## CLI Interface

```bash
python yolo_infer_mask_orbbec.py -m time  -i 3     # every 3 seconds
python yolo_infer_mask_orbbec.py -m fps   -f 5     # 5 Hz capture rate
python yolo_infer_mask_orbbec.py -m manual          # manual shutter only
python yolo_infer_mask_orbbec.py                    # defaults: time, 2s
```

| Argument | Short | Values | Default | Applies to mode |
|----------|-------|--------|---------|-----------------|
| `--mode` | `-m` | `time`, `fps`, `manual` | `time` | all |
| `--interval` | `-i` | 1–60 (int) | `2` | `time` |
| `--fps` | `-f` | 1–30 (int) | `5` | `fps` |

## Runtime Keyboard Controls

| Key | Action |
|-----|--------|
| `M` | Cycle mode: `time` → `fps` → `manual` → `time` |
| `↑` / `+` | Increase current mode parameter by 1 (seconds or Hz) |
| `↓` / `-` | Decrease current mode parameter by 1 (capped at min 1) |
| `S` | Save one frame immediately (works in all modes) |
| `Q` / `ESC` | Quit |

## Architecture

### State migration

```
BEFORE (boolean):                  AFTER (string):
  auto_mode = True / False    →     mode = "time" / "fps" / "manual"
  save_interval = 2.0         →     save_interval = 2      (for time)
                                    target_fps = 5          (for fps, new)
                                    last_capture_frame_idx   (for fps, new)
```

### Save trigger logic

```python
should_save = False

if mode == "time":
    should_save = (time.time() - last_save_time >= save_interval)
elif mode == "fps":
    current_idx = color_frame.get_index()
    interval_frames = max(1, camera_fps // target_fps)
    should_save = (current_idx - last_capture_frame_idx >= interval_frames)
elif mode == "manual":
    pass  # only S key triggers save

# universal: S key always saves
if should_save or key == ord('s'):
    save_rgbd(...)
    if mode == "fps":
        last_capture_frame_idx = current_idx
    last_save_time = time.time()
```

### Status bar display

| Mode | Display format |
|------|---------------|
| `time` | `TIME  3s  \|  Next: 1.5s` |
| `fps` | `FPS  5hz  \|  Next: frame 3/6` |
| `manual` | `MANUAL  \|  Press S to save` |

### Data flow

```
CLI args  ──→  mode, save_interval, target_fps
                      │
              ┌───────▼────────┐
              │   Main Loop     │
              │                 │
              │  M key ──→ cycle mode
              │  ↑↓   ──→ adjust current param
              │  S    ──→ force save
              │                 │
              │  time:  timer check
              │  fps:   frame-index check
              │  manual: S-only
              │                 │
              └───────┬────────┘
                      ▼
              save_rgbd() + overlay save
```

## FPS Mode Implementation Detail

- `camera_fps` is read once from `color_profile.get_fps()` after pipeline start.
- `interval_frames = max(1, camera_fps // target_fps)` — converts target Hz to frame step.
- Uses `Frame.get_index()` (hardware frame counter) — survives frame drops.
- `last_capture_frame_idx` is initialized to `-1` so the first frame always saves.
- Progress bar displays frame progress: `current % interval_frames / interval_frames`.

## Error Handling

- If `color_frame.get_index()` returns None or raises, fall back to a software counter.
- If `color_profile.get_fps()` returns 0 or None, default `camera_fps` to 30.
- `--interval` and `--fps` are validated via `argparse` `choices` or post-parse clamping.

## Scope

Single-file change: `yolo_infer_mask_orbbec.py`. No new dependencies. No changes to `utils.py` or other files.

## Testing Checklist

- [ ] `-m time -i 3` starts in time mode, saves every ~3s
- [ ] `-m fps -f 5` starts in fps mode, saves at ~5Hz
- [ ] `-m manual` starts in manual mode, saves only on S press
- [ ] Default (no args) is `time` mode, 2s interval
- [ ] M key cycles through all three modes in order
- [ ] ↑↓ adjust the correct parameter for each mode
- [ ] S key forces a save regardless of mode
- [ ] OSD status text matches current mode
