# YOLO + Orbbec RGB-D Inference & Capture Tool

Real-time YOLO object detection and RGB-D data capture using Orbbec Gemini 435Le/335Le depth cameras over Ethernet.

## Features

- **YOLO Detection & Tracking** — real-time instance segmentation with BotSORT tracker
- **Depth Distance Overlay** — per-object distance in meters on detection boxes
- **Three Capture Modes**:
  - `time` — save every N seconds
  - `fps` — save at target frequency (Hz), using hardware frame counter
  - `manual` — save on key press (S key)
- **RGB-D Data Saving** — saves synchronized RGB, depth, and annotated overlay images
- **Auto Network Config** — automatically configures Ethernet interface IP to reach the camera

## Requirements

- Python 3.10+
- Orbbec Gemini 435Le or 335Le camera (Ethernet connection)
- [pyorbbecsdk](https://github.com/orbbec/pyorbbecsdk)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

## Installation

```bash
# Create conda environment
conda create -n orbbec python=3.10
conda activate orbbec

# Install dependencies
pip install pyorbbecsdk ultralytics opencv-python numpy
```

## Usage

```bash
# Default: time mode, 2s interval
python yolo_infer_mask_orbbec.py

# Time mode with custom interval (every 3 seconds)
python yolo_infer_mask_orbbec.py -m time -i 3

# FPS mode (capture at 5 Hz)
python yolo_infer_mask_orbbec.py -m fps -f 5

# Manual shutter mode
python yolo_infer_mask_orbbec.py -m manual
```

### CLI Arguments

| Argument | Short | Values | Default | Description |
|----------|-------|--------|---------|-------------|
| `--mode` | `-m` | `time`, `fps`, `manual` | `time` | Capture mode |
| `--interval` | `-i` | 1–60 | 2 | Interval in seconds (time mode) |
| `--fps` | `-f` | 1–30 | 5 | Target frequency in Hz (fps mode) |

### Keyboard Controls

| Key | Action |
|-----|--------|
| `M` | Cycle capture mode: time → fps → manual |
| `↑` / `+` | Increase interval (seconds or Hz) |
| `↓` / `-` | Decrease interval (seconds or Hz) |
| `S` | Force save one frame (all modes) |
| `Q` / `ESC` | Quit |

## Output

Saved to `dataset/` directory:

```
dataset/
├── rgb/       # Color images (*.png)
├── depth/     # Raw depth maps (*.png, uint16)
└── overlay/   # Annotated frames with detection boxes and masks (*.png)
```

Files are named by timestamp: `YYYYMMDD_HHMMSS_mmm.png`

## Network Setup

The camera is connected via Ethernet (default IP: `192.168.1.10`). The script automatically:

1. Detects which Ethernet interface has a cable plugged in
2. Configures the interface with `192.168.1.100/24` if needed
3. Verifies camera reachability before starting

Requires `sudo` for IP configuration on first run.

## Camera Setup

- Gemini 435Le or 335Le connected via Ethernet
- Default IP: `192.168.1.10`, port `8090`
- Hardware D2C (Depth-to-Color) alignment enabled
