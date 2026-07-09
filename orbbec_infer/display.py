"""
UI 叠加层：进度条、状态文字、快捷键提示。
所有函数原地修改传入的 overlay 图像。
"""
import cv2


def draw_progress_bar(overlay, mode, elapsed, target, camera_fps=30):
    """
    在 overlay 左上角绘制采集进度条。

    参数:
        overlay: 目标图像 (原地修改)
        mode: "time" | "fps" | "manual"
        elapsed: 当前周期已过秒数
        target: time 模式下为 save_interval(秒),
                fps 模式下为 target_fps(Hz)
        camera_fps: 相机最大帧率，用于判断 (max) 标签
    """
    bar_w, bar_h = 400, 24
    bar_x, bar_y = 10, 10

    if mode == "time":
        interval = target  # target 就是 save_interval 秒数
        remaining = max(0, interval - elapsed)
        fill = (
            min(bar_w, int((elapsed / interval) * bar_w))
            if interval > 0
            else bar_w
        )
        bar_color = (0, 200, 0)
        max_s = "(max)" if target >= 60 else ""
        status = f"TIME  {target}s{max_s}  |  Next: {remaining:.1f}s"

    elif mode == "fps":
        interval = 1.0 / target  # target 就是 target_fps
        remaining = max(0, interval - elapsed)
        fill = (
            min(bar_w, int((elapsed / interval) * bar_w))
            if interval > 0
            else bar_w
        )
        bar_color = (200, 100, 0)
        max_s = "(max)" if target >= camera_fps else ""
        status = f"FPS  {target}hz{max_s}  |  Next: {remaining:.2f}s"

    else:  # manual
        fill = 0
        bar_color = (200, 200, 200)
        status = "MANUAL  |  Press S to save"

    cv2.rectangle(
        overlay, (bar_x, bar_y),
        (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1,
    )
    if fill > 0:
        cv2.rectangle(
            overlay, (bar_x, bar_y),
            (bar_x + fill, bar_y + bar_h), bar_color, -1,
        )
    cv2.rectangle(
        overlay, (bar_x, bar_y),
        (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1,
    )

    draw_status_text(overlay, status)


def draw_status_text(overlay, text):
    """在进度条右侧绘制状态文字（白色 + 黑色描边）。"""
    cv2.putText(
        overlay, text, (420, 29),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (0, 0, 0), 4, cv2.LINE_AA,
    )
    cv2.putText(
        overlay, text, (420, 29),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (255, 255, 255), 2, cv2.LINE_AA,
    )


def draw_hint_bar(overlay):
    """在图像底部绘制快捷键提示条。"""
    hint = "[M]ode  [Up/Down]Param  [S]Save  [Q]Quit"
    cv2.putText(
        overlay, hint,
        (10, overlay.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (0, 0, 0), 3, cv2.LINE_AA,
    )
    cv2.putText(
        overlay, hint,
        (10, overlay.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (200, 200, 200), 1, cv2.LINE_AA,
    )
