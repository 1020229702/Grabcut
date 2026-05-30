#!/usr/bin/env python3
"""
test_border_matting.py — Border Matting 独立测试脚本

使用合成图像验证边界抠图算法：
  - 生成橙色圆形前景 + 蓝灰背景
  - 先执行 GrabCut 硬分割
  - 再执行 Border Matting，检查轮廓附近是否出现软过渡
  - 输出各阶段可视化图像
"""

import sys
import os
import numpy as np
import cv2

sys.stdout.reconfigure(encoding='utf-8')

from grabcut import GrabCut
from border_matting import border_matting, apply_alpha_composite


# ─────────────────────────────────────────────────────────────── #
def make_synthetic_image(size: int = 300) -> tuple:
    """
    生成带纹理的合成测试图像。

    返回：
        img      : (H, W, 3) uint8  BGR 图像
        gt_mask  : (H, W) bool      真实前景掩码（实心圆）
        rect     : (x, y, w, h)     GrabCut 初始矩形
    """
    H = W = size
    rng  = np.random.default_rng(42)
    img  = np.zeros((H, W, 3), dtype=np.float64)

    # 背景：蓝灰色 + 纹理
    img[:] = [110, 90, 70]
    noise_bg = rng.normal(0, 15, (H, W, 3))
    img += noise_bg

    # 前景：橙色圆 + 纹理
    cy, cx = H // 2, W // 2
    radius = int(size * 0.32)
    yy, xx = np.mgrid[0:H, 0:W]
    circle = (yy - cy)**2 + (xx - cx)**2 <= radius**2

    img[circle] = [30, 130, 210]
    noise_fg = rng.normal(0, 10, (H, W, 3))
    img[circle] += noise_fg[circle]

    img = np.clip(img, 0, 255).astype(np.uint8)

    gt_mask = circle
    margin  = int(size * 0.05)
    rect    = (
        cx - radius - margin,
        cy - radius - margin,
        2 * radius + 2 * margin,
        2 * radius + 2 * margin
    )
    return img, gt_mask, rect


# ─────────────────────────────────────────────────────────────── #
def test_border_matting_synthetic():
    print("=" * 56)
    print("  Border Matting 合成图像测试")
    print("=" * 56)

    img, gt_mask, rect = make_synthetic_image(300)

    # ── Step 1: GrabCut 硬分割 ─────────────────────────────── #
    print("\n[1/4] 运行 GrabCut 硬分割（5 次迭代）…")
    gc = GrabCut()
    gc.initialize(img, rect)
    gc.iterate(5)
    fg_hard = gc.get_foreground_mask()

    iou = (fg_hard & gt_mask).sum() / (fg_hard | gt_mask).sum()
    print(f"      硬分割 IoU = {iou:.4f}")

    # ── Step 2: Border Matting ─────────────────────────────── #
    print("\n[2/4] 执行 Border Matting…")
    alpha = border_matting(img, fg_hard, verbose=True)

    # ── Step 3: 检验软过渡 ─────────────────────────────────── #
    print("\n[3/4] 验证轮廓附近的软过渡值…")

    # 轮廓附近像素（通过距离变换）
    fg_u8   = fg_hard.astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour_img = np.zeros_like(fg_u8)
    cv2.drawContours(contour_img, contours, -1, 255, 1)
    dist_map = cv2.distanceTransform(255 - contour_img, cv2.DIST_L2, 3)
    near = dist_map <= 6

    alpha_near = alpha[near]
    soft_ratio = ((alpha_near > 0.05) & (alpha_near < 0.95)).mean()
    interior   = alpha[fg_hard & ~near].mean()
    exterior   = alpha[~fg_hard & ~near].mean()

    print(f"      轮廓附近软过渡像素比例 = {soft_ratio:.4f}  (期望 > 0.2)")
    print(f"      前景内部平均 alpha    = {interior:.4f}  (期望 ≈ 1.0)")
    print(f"      背景外部平均 alpha    = {exterior:.4f}  (期望 ≈ 0.0)")

    ok1 = soft_ratio > 0.2
    ok2 = interior   > 0.85
    ok3 = exterior   < 0.15
    print(f"\n      软过渡检查 : {'✓ 通过' if ok1 else '✗ 失败'}")
    print(f"      前景一致性 : {'✓ 通过' if ok2 else '✗ 失败'}")
    print(f"      背景一致性 : {'✓ 通过' if ok3 else '✗ 失败'}")

    # ── Step 4: 保存可视化结果 ─────────────────────────────── #
    print("\n[4/4] 保存可视化图像…")

    alpha_vis  = (alpha * 255).astype(np.uint8)
    result_blk = apply_alpha_composite(img, alpha, bg_color=(0, 0, 0))
    result_wht = apply_alpha_composite(img, alpha, bg_color=(255, 255, 255))

    # 对比：硬分割 vs. 软抠图
    hard_result = img.copy()
    hard_result[~fg_hard] = 0

    # 边界附近 alpha 热力图
    alpha_colormap = cv2.applyColorMap(alpha_vis, cv2.COLORMAP_JET)

    # 拼图 (2×3)
    row1 = np.hstack([img, hard_result, result_blk])
    row2 = np.hstack([
        cv2.cvtColor(alpha_vis, cv2.COLOR_GRAY2BGR),
        alpha_colormap,
        result_wht
    ])
    panel = np.vstack([row1, row2])

    # 添加标题
    labels = [
        "原始图像",  "硬分割结果",  "软抠图(黑底)",
        "Alpha 图",  "Alpha 热力图", "软抠图(白底)"
    ]
    h, w = panel.shape[:2]
    H3, W3 = img.shape[:2]
    for i, lbl in enumerate(labels):
        col = i % 3
        row = i // 3
        x = col * W3 + 5
        y = row * H3 + 22
        cv2.putText(panel, lbl, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    cv2.imwrite('border_matting_test.png', panel)
    print("      ✓ 已保存 border_matting_test.png")

    all_ok = ok1 and ok2 and ok3
    print(f"\n{'='*56}")
    print(f"  总体结果: {'✓ 全部通过' if all_ok else '✗ 部分失败'}")
    print(f"{'='*56}\n")
    return all_ok


# ─────────────────────────────────────────────────────────────── #
def test_border_matting_lena():
    """对 lena.jpg 执行完整流程测试（若文件存在）。"""
    lena_path = 'lena.jpg'
    if not os.path.isfile(lena_path):
        print("  lena.jpg 不存在，跳过真实图像测试")
        return True

    print("=" * 56)
    print("  Border Matting 真实图像测试（Lena）")
    print("=" * 56)

    img = cv2.imread(lena_path)
    H, W = img.shape[:2]
    scale = 350 / max(H, W)
    img   = cv2.resize(img, None, fx=scale, fy=scale)
    H, W  = img.shape[:2]

    rect = (int(W * 0.15), int(H * 0.05),
            int(W * 0.70), int(H * 0.90))

    print("\n[1/3] GrabCut 硬分割（5 次迭代）…")
    gc = GrabCut()
    gc.initialize(img, rect)
    gc.iterate(5)
    fg_hard = gc.get_foreground_mask()
    print(f"      前景像素比例 = {fg_hard.mean():.3f}")

    print("\n[2/3] Border Matting…")
    alpha, result = gc.get_matted_result(bg_color=(0, 0, 0), verbose=True)

    alpha_u8 = (alpha * 255).astype(np.uint8)
    cv2.imwrite('lena_matted.png',    result)
    cv2.imwrite('lena_alpha.png',     alpha_u8)

    print("\n[3/3] 已保存 lena_matted.png / lena_alpha.png")
    print("=" * 56 + "\n")
    return True


# ─────────────────────────────────────────────────────────────── #
if __name__ == '__main__':
    r1 = test_border_matting_synthetic()
    r2 = test_border_matting_lena()
    sys.exit(0 if (r1 and r2) else 1)
