# YOLO + Orbbec 代码结构重构设计

## 目标

以**可维护性**为核心目标，将 `yolo_infer_mask_orbbec.py`（660行，混合网络配置、相机连接、YOLO推理、UI渲染、数据保存）按单一职责拆分为独立模块，保持功能行为100%不变。

## 方案选择

采用**方案一：细粒度分层**，拆成 5 个模块 + 1 个入口。备选方案二（粗粒度3模块）被否决，因为 `pipeline.py` 仍会是200行的"小胖子"；方案三（类封装）被否决，因为过度工程化，当前项目不需要对象导向风格。

## 目标目录结构

```
yolo_orbbec_infer/
├── run.py                  # 新：一行入口
├── best.pt                 # 不变
├── dataset/                # 不变
│
└── orbbec_infer/           # 新：Python 包
    ├── __init__.py         # 新：空文件
    ├── camera.py           # 新：相机硬件层
    ├── inference.py        # 新：YOLO 推理 + 可视化
    ├── display.py          # 新：UI 叠加层
    ├── save.py             # 新：数据持久化
    ├── utils.py            # 搬：图像格式转换，原样移入
    └── main.py             # 新：胶水层，组装调度
```

## 模块设计

### `orbbec_infer/camera.py`（~230行）

来源：`yolo_infer_mask_orbbec.py` 的 `ensure_network_config()`、`create_net_device()`、`get_stream_config()`、`get_intrinsics()` 及模块级常量。

对外接口：

```python
# 底层函数（可单独使用）
ensure_network_config(camera_ip="192.168.1.10", host_ip="192.168.1.100", prefix=24) -> bool
create_net_device(ip, port) -> device
get_stream_config(pipeline, pid) -> config
get_intrinsics(pipeline) -> dict | None

# 高层组合函数（一键：网络→设备→流→内参→启动）
setup_camera(camera_ip="192.168.1.10", camera_port=8090) -> (pipeline, intrinsics, camera_fps)
```

`setup_camera()` 内部：检查网络 → 创建网络设备 → 创建 Pipeline → 启用帧同步 → 获取流配置 → 启动 → 读取相机帧率上限 → 获取内参 → 返回三元组。调用者不需要知道任何内部步骤。

### `orbbec_infer/inference.py`（~120行）

来源：主文件 main() 中的 YOLO 模型加载、mask渲染、边界框绘制、类别标签、距离标签。

对外接口：

```python
create_model(model_path="best.pt") -> YOLO
generate_id_colors(max_ids=1000) -> dict

# 核心：输入一帧RGB图+深度图，输出标注后的overlay
process_frame(model, color_image, depth, id_colors) -> overlay
```

`process_frame()` 内部：调用 `model.track()` → 处理 masks/boxes → 画框 → 绘制类别标签 → 计算距离并绘制 → 叠加彩色mask。

### `orbbec_infer/display.py`（~50行）

来源：主文件 main() 中的进度条绘制、状态文字、快捷键提示。

对外接口（纯函数，原地修改 overlay）：

```python
draw_progress_bar(overlay, mode, elapsed, interval, target_fps, camera_fps) -> None
draw_status_text(overlay, text) -> None
draw_hint_bar(overlay) -> None
```

### `orbbec_infer/save.py`（~40行）

来源：主文件 `save_rgbd()` + overlay 保存逻辑。

对外接口：

```python
save_rgbd(rgb, depth, depth_scale, save_dir="dataset") -> timestamp
save_overlay(overlay, timestamp, save_dir="dataset") -> path
```

### `orbbec_infer/utils.py`（~140行）

来源：原 `utils.py`，内容不变，直接从项目根目录移入包内。

### `orbbec_infer/main.py`（~120行）

来源：主文件的 `main()` 函数，精简后只剩胶水逻辑：CLI 参数解析、模式状态机、键盘处理、主循环调度。

### `run.py`（1行）

```python
from orbbec_infer.main import main; main()
```

## 数据流

main 是唯一的调度者，其他模块之间互不调用、互不知道对方存在。

```
main.py
│
├─ ① camera.setup_camera()        → pipeline, intrinsics, camera_fps
├─ ② inference.create_model()     → model
├─ ③ inference.generate_id_colors → id_colors
│
└─ while True:
    ├─ pipeline.wait_for_frames()      → color_frame, depth_frame
    ├─ utils.frame_to_bgr_image()      → color_image
    ├─ inference.process_frame()       → overlay
    ├─ display.draw_progress_bar()     → (原地修改 overlay)
    ├─ display.draw_hint_bar()         → (原地修改 overlay)
    ├─ cv2.imshow()
    ├─ 判断保存 → save.save_rgbd() + save.save_overlay()
    └─ cv2.waitKey() → 模式切换 / 参数调节 / 退出
```

关键约束：
- 模块间无循环依赖
- 所有可变状态（`mode`, `save_interval`, `target_fps`, `last_save_time`）留在 main
- 模块不持有全局状态

## 顺手修正项

| # | 位置 | 问题 | 修正 |
|---|------|------|------|
| 1 | `save_rgbd()` | 参数 `intrinsics` 和 `depth_scale` 接收了但从未使用 | 删除这两个无用参数 |
| 2 | `save_rgbd()` | depth 已经是 uint16，函数内部重复调用 `.astype(np.uint16)` | 去掉多余的 astype |
| 3 | main 中间 | `np.random.seed(42)` 混在代码中 | 移到模块顶部 |

## 不变项

- 命令行参数 `-m`, `-i`, `-f` 及默认值完全不变
- 键盘控制绑定 `M/↑/↓/S/Q/ESC` 不变
- 输出目录结构 `dataset/rgb/`, `dataset/depth/`, `dataset/overlay/` 不变
- 文件命名格式不变
- 启动方式变为 `python run.py`（替代 `python yolo_infer_mask_orbbec.py`）
