#!/usr/bin/env python3
"""
main.py — GrabCut 交互式前景提取演示程序
用法：  python main.py <图片路径>
示例：  python main.py photo.jpg

操作说明：
  ┌─────────────────────────────────────────────┐
  │ 1. 左键拖拽      绘制矩形框选前景            │
  │ 2. N / Enter    运行 / 继续 GrabCut         │
  │ 3. 左键涂抹      标记确定前景（白点）        │
  │ 4. 右键涂抹      标记确定背景（蓝点）        │
  │ 5. M            边界抠图（软 alpha 透明度）  │
  │ 6. S            保存分割结果                │
  │ 7. R            重置                        │
  │ 8. ESC          退出                        │
  └─────────────────────────────────────────────┘
"""

import cv2
import numpy as np
import sys
import os

from grabcut import GrabCut, GC_BGD, GC_FGD, GC_PR_BGD, GC_PR_FGD

# ── UI 常量 ──────────────────────────────────────────────────────────────── #
WINDOW       = 'GrabCut 前景提取'
BRUSH_RADIUS = 8        # 画笔半径（像素）
MAX_DIM      = 700      # 图像最大边长（超出则缩放）
BG_DIM_RATIO = 0.35     # 背景亮度衰减比例（用于结果预览）

# ── 状态机 ───────────────────────────────────────────────────────────────── #
INIT    = 'init'        # 等待绘制矩形
DRAWING = 'drawing'     # 正在拖拽矩形
READY   = 'ready'       # 矩形已绘制，等待按 N
EDITING = 'editing'     # 分割完成，可涂抹修正


class GrabCutApp:
    """基于 OpenCV 的 GrabCut 交互演示应用。"""

    def __init__(self, img_path: str):
        # ── 加载图像 ──────────────────────────────────────────────────── #
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"无法打开图像: {img_path}")

        h, w = img.shape[:2]
        if max(h, w) > MAX_DIM:
            scale = MAX_DIM / max(h, w)
            img   = cv2.resize(img, None, fx=scale, fy=scale)

        self.img = img
        self.H, self.W = img.shape[:2]

        # ── GrabCut 实例 ───────────────────────────────────────────────── #
        self.gc = GrabCut()

        # 独立的画笔标记层（用于显示），不直接等同于 gc.mask
        # 值：0 = 无，1 = 背景笔迹，2 = 前景笔迹
        self.brush_layer = np.zeros((self.H, self.W), dtype=np.uint8)
        self._pending_brush = False   # 是否有未处理的笔迹

        # ── 矩形状态 ──────────────────────────────────────────────────── #
        self.rect  = None             # 最终矩形 (x, y, w, h)
        self._pt1  = None             # 拖拽起点
        self._pt2  = None             # 拖拽终点（动态更新）

        self.state = INIT

        # ── 初始化窗口 ────────────────────────────────────────────────── #
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self._on_mouse)
        self._print_help()

    # ── 鼠标回调 ─────────────────────────────────────────────────────────── #

    def _on_mouse(self, event, x, y, flags, _param):
        if self.state in (INIT, DRAWING):
            self._handle_rect(event, x, y)
        elif self.state == EDITING:
            self._handle_brush(event, x, y, flags)

    def _handle_rect(self, event, x, y):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pt1  = (x, y)
            self._pt2  = (x, y)
            self.state = DRAWING

        elif event == cv2.EVENT_MOUSEMOVE and self.state == DRAWING:
            self._pt2 = (x, y)
            self._redraw()

        elif event == cv2.EVENT_LBUTTONUP and self.state == DRAWING:
            self._pt2 = (x, y)
            x0 = min(self._pt1[0], x);  y0 = min(self._pt1[1], y)
            x1 = max(self._pt1[0], x);  y1 = max(self._pt1[1], y)
            if (x1 - x0) > 8 and (y1 - y0) > 8:
                self.rect  = (x0, y0, x1 - x0, y1 - y0)
                self.state = READY
                print(f"✓ 矩形绘制完成: ({x0},{y0}) → ({x1},{y1})")
                print("  按 N 键开始分割")
            else:
                self.state = INIT
                print("  矩形太小，请重新绘制")
            self._redraw()

    def _handle_brush(self, event, x, y, flags):
        # 鼠标按下或拖拽时才处理
        is_ldown = event == cv2.EVENT_LBUTTONDOWN
        is_rdown = event == cv2.EVENT_RBUTTONDOWN
        is_ldrag = event == cv2.EVENT_MOUSEMOVE and bool(flags & cv2.EVENT_FLAG_LBUTTON)
        is_rdrag = event == cv2.EVENT_MOUSEMOVE and bool(flags & cv2.EVENT_FLAG_RBUTTON)

        if not (is_ldown or is_rdown or is_ldrag or is_rdrag):
            return

        if is_ldown or is_ldrag:
            # 前景笔刷：直接写入 gc.mask（硬约束）
            cv2.circle(self.gc.mask,    (x, y), BRUSH_RADIUS, GC_FGD, -1)
            cv2.circle(self.brush_layer,(x, y), BRUSH_RADIUS, 2,      -1)
        else:
            # 背景笔刷
            cv2.circle(self.gc.mask,    (x, y), BRUSH_RADIUS, GC_BGD, -1)
            cv2.circle(self.brush_layer,(x, y), BRUSH_RADIUS, 1,      -1)

        self._pending_brush = True
        self._redraw()

    # ── 显示渲染 ─────────────────────────────────────────────────────────── #

    def _redraw(self):
        cv2.imshow(WINDOW, self._make_frame())

    def _make_frame(self) -> np.ndarray:
        frame = self.img.astype(np.float32)

        # 已有分割结果时，背景区域暗化，突出前景
        if self.gc.initialized:
            fg = self.gc.get_foreground_mask()
            frame[~fg] *= BG_DIM_RATIO

        frame = frame.clip(0, 255).astype(np.uint8)

        # 绘制矩形
        if self.state == DRAWING and self._pt1 and self._pt2:
            cv2.rectangle(frame, self._pt1, self._pt2, (0, 220, 0), 2)
        elif self.rect and self.state in (READY, EDITING):
            rx, ry, rw, rh = self.rect
            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 220, 0), 2)

        # 绘制笔迹标记
        frame[self.brush_layer == 2] = [255, 255, 255]  # 前景笔迹：白色
        frame[self.brush_layer == 1] = [50,  50,  220]  # 背景笔迹：红色

        # 状态提示文字
        hint = {
            INIT:    "左键拖拽  绘制矩形框选前景",
            DRAWING: "释放鼠标  确定矩形",
            READY:   "按 N  运行 GrabCut 分割",
            EDITING: "左键=前景  右键=背景  N=重分割  M=边界抠图  S=保存  R=重置",
        }.get(self.state, "")

        cv2.putText(
            frame, hint,
            (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2
        )
        return frame

    # ── 功能操作 ─────────────────────────────────────────────────────────── #

    def _run(self):
        """按下 N / Enter 时执行的核心逻辑。"""
        if self.rect is None:
            print("  请先绘制矩形！"); return

        if not self.gc.initialized:
            # 第一次运行：初始化 + 5 次完整迭代
            print("  初始化 GrabCut …")
            self.gc.initialize(self.img, self.rect)
            print("  运行 5 次迭代 …")
            self.gc.iterate(5)
            self.state = EDITING
            self._pending_brush = False
            print("  ✓ 分割完成！可用左/右键涂抹修正，再按 N 更新")

        elif self._pending_brush:
            # 有新笔迹：仅执行一次图割（Step 3），尊重硬约束
            print("  应用涂抹标记，执行图割 …")
            self.gc.refine()
            self.brush_layer[:] = 0
            self._pending_brush = False
            print("  ✓ 完成！")

        else:
            # 无新笔迹：追加一次完整迭代（可多次优化）
            print("  追加迭代 …")
            self.gc.iterate(1)
            print("  ✓ 完成！")

        self._redraw()

    def _save(self):
        """按下 S 时保存三种结果图。"""
        if not self.gc.initialized:
            print("  尚无分割结果，请先运行 GrabCut"); return

        fg_mask = self.gc.get_foreground_mask()
        result  = self.gc.get_result()

        # 白色背景版本
        white_bg         = self.img.copy()
        white_bg[~fg_mask] = [255, 255, 255]

        # 掩码图（前景白，背景黑）
        mask_img = (fg_mask.astype(np.uint8) * 255)

        paths = [
            ('grabcut_result_black.png', result),
            ('grabcut_result_white.png', white_bg),
            ('grabcut_mask.png',         mask_img),
        ]
        for fname, data in paths:
            cv2.imwrite(fname, data)

        print("  ✓ 已保存:")
        for fname, _ in paths:
            print(f"      {fname}")

    def _matting(self):
        """按下 M 时执行边界抠图并保存带软 alpha 的结果。"""
        if not self.gc.initialized:
            print("  尚无分割结果，请先运行 GrabCut"); return

        print("  执行边界抠图（Border Matting）…")
        alpha = self.gc.apply_border_matting(verbose=True)

        from border_matting import apply_alpha_composite
        result_black = apply_alpha_composite(
            self.gc.img.astype(np.uint8), alpha, bg_color=(0, 0, 0))
        result_white = apply_alpha_composite(
            self.gc.img.astype(np.uint8), alpha, bg_color=(255, 255, 255))

        alpha_u8 = (alpha * 255).clip(0, 255).astype(np.uint8)

        paths = [
            ('grabcut_matted_black.png', result_black),
            ('grabcut_matted_white.png', result_white),
            ('grabcut_alpha.png',        alpha_u8),
        ]
        for fname, data in paths:
            cv2.imwrite(fname, data)

        print("  ✓ 边界抠图完成，已保存:")
        for fname, _ in paths:
            print(f"      {fname}")

        cv2.imshow('Border Matting — Alpha', alpha_u8)
        cv2.imshow('Border Matting — Result (black BG)', result_black)

    def _reset(self):
        """按下 R 时重置所有状态。"""
        self.gc          = GrabCut()
        self.brush_layer[:] = 0
        self._pending_brush = False
        self.rect         = None
        self.state        = INIT
        print("  ✓ 已重置，请重新绘制矩形")
        self._redraw()

    # ── 主循环 ───────────────────────────────────────────────────────────── #

    def run(self):
        self._redraw()
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key in (ord('n'), 13):   # N 或 Enter
                self._run()
            elif key == ord('s'):
                self._save()
            elif key == ord('m'):
                self._matting()
            elif key == ord('r'):
                self._reset()
            elif key == 27:             # ESC
                break
        cv2.destroyAllWindows()

    # ── 帮助信息 ─────────────────────────────────────────────────────────── #

    @staticmethod
    def _print_help():
        print()
        print("╔══════════════════════════════════════════╗")
        print("║   GrabCut 交互式前景提取                  ║")
        print("╠══════════════════════════════════════════╣")
        print("║ 左键拖拽      : 绘制矩形框选前景          ║")
        print("║ N / Enter    : 运行 / 继续分割            ║")
        print("║ 左键涂抹      : 标记确定前景 (白点)        ║")
        print("║ 右键涂抹      : 标记确定背景 (蓝点)        ║")
        print("║ M            : 边界抠图 (Border Matting)  ║")
        print("║ S            : 保存分割结果               ║")
        print("║ R            : 重置                       ║")
        print("║ ESC          : 退出                       ║")
        print("╚══════════════════════════════════════════╝")
        print()


# ── 入口 ─────────────────────────────────────────────────────────────────── #

def main():
    if len(sys.argv) < 2:
        # 自动查找当前目录下的测试图片
        candidates = [
            'test.jpg', 'test.png', 'image.jpg', 'image.png',
            'lena.jpg', 'lena.png', 'sample.jpg', 'sample.png',
        ]
        img_path = next(
            (f for f in candidates if os.path.isfile(f)), None
        )
        if img_path is None:
            print("用法: python main.py <图片路径>")
            print("示例: python main.py photo.jpg")
            sys.exit(1)
        print(f"未指定图片路径，使用: {img_path}")
    else:
        img_path = sys.argv[1]

    GrabCutApp(img_path).run()


if __name__ == '__main__':
    main()
