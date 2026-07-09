"""
YOLO 实例分割 + BotSORT 跟踪 + 可视化渲染。
"""
import cv2
import numpy as np
from ultralytics import YOLO

np.random.seed(42)


def create_model(model_path="best.pt"):
    """加载 YOLO 模型。"""
    return YOLO(model_path)


def generate_id_colors(max_ids=1000):
    """为每个 track ID 预生成随机颜色。"""
    return {
        i: np.random.randint(0, 255, size=3).tolist()
        for i in range(max_ids)
    }


def process_frame(model, color_image, depth, id_colors):
    """
    对一帧图像执行 YOLO 推理 + 跟踪 + 可视化渲染。

    参数:
        model: YOLO 模型实例
        color_image: BGR 彩色图 (numpy array)
        depth: 深度图 (float32, 单位 mm)
        id_colors: track ID → RGB 颜色映射

    返回:
        overlay: 带检测框、mask、标签、距离的标注图 (BGR)
    """
    overlay = color_image.copy()
    results = model.track(
        color_image, persist=True, tracker="botsort.yaml", conf=0.6
    )[0]

    masks = results.masks
    boxes = results.boxes
    edge_thresh = 5
    img_h, img_w = color_image.shape[:2]
    combined_mask = np.zeros((img_h, img_w, 3), dtype=np.uint8)

    if masks is not None and boxes is not None and boxes.id is not None:
        track_ids = boxes.id.cpu().numpy().astype(int)
        cls_ids = (
            boxes.cls.cpu().numpy().astype(int)
            if boxes.cls is not None
            else np.zeros_like(track_ids)
        )
        box_xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        mask_data = masks.data.cpu().numpy()

        class_names = model.names if hasattr(model, "names") else results.names

        for track_id, cls_id, mask_flat, score, (x1, y1, x2, y2) in zip(
            track_ids, cls_ids, mask_data, scores, box_xyxy
        ):
            if track_id >= len(id_colors):
                continue

            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            if x1 < edge_thresh or x2 > img_w - edge_thresh:
                continue

            color = id_colors[int(track_id / 1000)]

            # ---- mask 渲染 ----
            mask = cv2.resize(
                mask_flat, (img_w, img_h), interpolation=cv2.INTER_NEAREST
            )
            binary_mask = (mask > 0.5).astype(np.uint8)
            colored_mask = np.zeros((img_h, img_w, 3), dtype=np.uint8)
            colored_mask[:, :, 0] = binary_mask * color[0]
            colored_mask[:, :, 1] = binary_mask * color[1]
            colored_mask[:, :, 2] = binary_mask * color[2]
            combined_mask = cv2.max(combined_mask, colored_mask)

            # ---- 边界框 ----
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

            # ---- 类别标签 ----
            cls_name = (
                class_names.get(cls_id, f"cls_{cls_id}")
                if isinstance(class_names, dict)
                else (
                    class_names[cls_id]
                    if cls_id < len(class_names)
                    else f"cls_{cls_id}"
                )
            )
            label = f"{cls_name} {score:.2f}"

            cv2.putText(
                overlay, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 3, cv2.LINE_AA,
            )
            cv2.putText(
                overlay, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                color, 2, cv2.LINE_AA,
            )

            # ---- 距离标签（框中心点深度） ----
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            dist = depth[cy, cx]
            if dist == 0.0:
                y0, y1d = max(cy - 1, 0), min(cy + 2, depth.shape[0])
                x0, x1d = max(cx - 1, 0), min(cx + 2, depth.shape[1])
                patch = depth[y0:y1d, x0:x1d]
                nonzero = patch[patch > 0]
                if len(nonzero) > 0:
                    dist = np.median(nonzero)
            if dist > 0:
                dist_label = f"  {dist / 1000:.2f}m"
                cv2.putText(
                    overlay, dist_label, (x1, y1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 4, cv2.LINE_AA,
                )
                cv2.putText(
                    overlay, dist_label, (x1, y1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA,
                )

        # ---- mask 叠加 ----
        if combined_mask.shape[:2] != overlay.shape[:2]:
            combined_mask = cv2.resize(
                combined_mask, (overlay.shape[1], overlay.shape[0])
            )
        overlay = cv2.addWeighted(overlay, 0.6, combined_mask, 0.4, 0)

    return overlay
