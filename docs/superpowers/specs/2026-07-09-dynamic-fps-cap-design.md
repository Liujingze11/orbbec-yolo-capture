# Dynamic FPS Cap Design

**Date:** 2026-07-09
**Status:** Approved

## Overview

Replace hardcoded `30` FPS upper bound with the camera's actual stream FPS, read at startup. Auto-clamp user input to camera max.

## Changes

All inside `yolo_infer_mask_orbbec.py`:

1. **Startup clamping** — after reading `camera_fps`, clamp `target_fps`:
   ```python
   if mode == "fps" and target_fps > camera_fps:
       print(f"[INFO] Target FPS capped to camera max: {camera_fps}hz")
       target_fps = camera_fps
   ```

2. **CLI help text** — dynamically show camera max in argparse help:
   ```python
   help=f"Target capture frequency in Hz for 'fps' mode (1-{camera_fps}, default: 5)"
   ```
   Wait — argparse runs before `pipeline.start()` reads `camera_fps`. Instead, use `%(default)s` in help text and don't show the max there. The clamping message at startup is sufficient.

3. **↑↓ key handler** — cap at `camera_fps` instead of 30

4. **`(max)` tag** — show when `target_fps >= camera_fps` instead of `>= 30`

5. **Remove old hardcoded warning** — replaced by the new clamp+print pattern
