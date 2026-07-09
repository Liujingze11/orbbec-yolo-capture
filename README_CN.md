# YOLO + Orbbec RGB-D 推理采集工具

基于 Orbbec Gemini 435Le/335Le 深度相机（以太网连接）的实时 YOLO 目标检测与 RGB-D 数据采集。

## 功能

- **YOLO 检测与跟踪** — 实时实例分割，BotSORT 多目标跟踪
- **深度距离叠加** — 检测框上实时显示目标距离（米）
- **三种采集模式**：
  - `time` — 按时间间隔采集（每 N 秒保存一张）
  - `fps` — 按采集频率采集（每秒 N 帧），基于硬件帧计数器
  - `manual` — 按快门采集（按 S 键保存）
- **RGB-D 数据保存** — 同步保存 RGB 图、深度图、标注叠加图
- **自动配网** — 自动检测网口并配置 IP，确保与相机通信

## 环境要求

- Python 3.10+
- Orbbec Gemini 435Le 或 335Le 相机（以太网连接）
- [pyorbbecsdk](https://github.com/orbbec/pyorbbecsdk)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

## 安装

```bash
# 创建 conda 环境
conda create -n orbbec python=3.10
conda activate orbbec

# 安装依赖
pip install pyorbbecsdk ultralytics opencv-python numpy
```

## 使用方法

```bash
# 默认：time 模式，每 2 秒采集一次
python yolo_infer_mask_orbbec.py

# time 模式，每 3 秒采集一次
python yolo_infer_mask_orbbec.py -m time -i 3

# fps 模式，每秒采集 5 帧
python yolo_infer_mask_orbbec.py -m fps -f 5

# manual 模式，手动按 S 键采集
python yolo_infer_mask_orbbec.py -m manual
```

### 命令行参数

| 参数 | 简写 | 可选值 | 默认值 | 说明 |
|------|------|--------|--------|------|
| `--mode` | `-m` | `time`, `fps`, `manual` | `time` | 采集模式 |
| `--interval` | `-i` | 1–60 | 2 | time 模式的时间间隔（秒） |
| `--fps` | `-f` | 1–30 | 5 | fps 模式的目标采集频率（Hz） |

### 键盘控制

| 按键 | 功能 |
|------|------|
| `M` | 循环切换模式：time → fps → manual |
| `↑` / `+` | 当前模式参数 +1（秒 或 Hz） |
| `↓` / `-` | 当前模式参数 -1（秒 或 Hz） |
| `S` | 强制保存一帧（所有模式下可用） |
| `Q` / `ESC` | 退出程序 |

## 输出目录

采集数据保存在 `dataset/` 目录下：

```
dataset/
├── rgb/       # RGB 彩色图 (*.png)
├── depth/     # 原始深度图 (*.png, uint16 格式)
└── overlay/   # 带检测框和掩码的标注图 (*.png)
```

文件命名格式：`YYYYMMDD_HHMMSS_mmm.png`（年月日_时分秒_毫秒）

## 网络配置

相机通过以太网连接，默认 IP 为 `192.168.1.10`。程序启动时自动：

1. 检测哪个网口已插网线（carrier 状态）
2. 如需要，自动配置该网口 IP 为 `192.168.1.100/24`
3. Ping 验证相机可达

首次运行需要 `sudo` 权限配置 IP，后续无需重复配置。

## 相机说明

- 支持 Gemini 435Le 和 Gemini 335Le
- 以太网连接，默认端口 `8090`
- 硬件 D2C（Depth-to-Color）对齐，深度图与 RGB 图逐像素对齐
- 自动选择最优视频格式（MJPEG 优先）
