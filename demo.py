"""
demo.py — GrabCut 完整复现演示脚本
包含：
  1. 合成图测试（可验证正确性）
  2. Lena 图真实图像测试
  3. 迭代能量收敛曲线
  4. GMM 色彩分布可视化
  5. 逐步分割结果对比图
"""

import sys
import os
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')           # 无需 GUI 保存图片
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(__file__))
from gmm import GMM
from grabcut import (
    GrabCut, GC_BGD, GC_FGD, GC_PR_BGD, GC_PR_FGD,
    _compute_beta, _compute_smooth_weights,
)

# ═══════════════════════════════════════════════════════════════════════════ #
#   辅助：带能量追踪的 GrabCut 包装器                                        #
# ═══════════════════════════════════════════════════════════════════════════ #

def compute_energy(gc: GrabCut) -> float:
    """
    计算当前分割的 Gibbs 能量（论文 Eq. 7）：
        E = Σ_n min_k D(αn, k, θ, zn)   +   V(α, z)
    """
    H, W = gc.img.shape[:2]
    pix  = gc.img.reshape(-1, 3)
    flat = gc.mask.ravel()

    # ── 数据项 U ─────────────────────────────────────────────────────── #
    bg_cost = gc.bg_gmm.compute_unary_cost(pix)
    fg_cost = gc.fg_gmm.compute_unary_cost(pix)
    is_fg   = (flat == GC_FGD) | (flat == GC_PR_FGD)
    U = np.where(is_fg, fg_cost, bg_cost).sum()

    # ── 平滑项 V ─────────────────────────────────────────────────────── #
    alpha = is_fg.reshape(H, W).astype(np.float32)
    w_l, w_ul, w_u, w_ur = gc._smooth
    # 对每个方向：不连续像素对贡献权重（w 已补零到 H×W，取对应子区域）
    V = (
        (w_l[:,  1:]  * (alpha[:, 1:]  != alpha[:, :-1])).sum()
        + (w_ul[1:, 1:]  * (alpha[1:, 1:]  != alpha[:-1, :-1])).sum()
        + (w_u[ 1:, :]   * (alpha[1:, :]   != alpha[:-1, :])).sum()
        + (w_ur[1:, :-1] * (alpha[1:, :-1] != alpha[:-1, 1:])).sum()
    )
    return float(U + V)


def iterate_with_energy(gc: GrabCut, n_iter: int) -> list:
    """迭代并记录每轮能量，返回能量列表。"""
    energies = []
    for i in range(n_iter):
        bg_comp, fg_comp = gc._step1_assign()
        gc._step2_learn(bg_comp, fg_comp)
        gc._step3_cut()
        energies.append(compute_energy(gc))
        print(f"  迭代 {i+1:2d}  能量 = {energies[-1]:.2e}")
    return energies


# ═══════════════════════════════════════════════════════════════════════════ #
#   1. 合成图测试                                                            #
# ═══════════════════════════════════════════════════════════════════════════ #

def make_synthetic_image(size=400) -> tuple:
    """
    生成合成测试图像：
      - 背景：蓝灰渐变 + 随机纹理
      - 前景：中心橙红色圆形 + 随机纹理
    返回 (image, foreground_ground_truth_mask)
    """
    rng = np.random.default_rng(42)
    H = W = size

    # ── 背景 ─────────────────────────────────────────────────────────── #
    bg = np.zeros((H, W, 3), dtype=np.float32)
    # 蓝天渐变
    grad = np.linspace(0.4, 0.7, H)[:, None]
    bg[:, :, 0] = (grad * 120 + rng.normal(0, 8, (H, W))).clip(0, 255)  # B
    bg[:, :, 1] = (grad * 160 + rng.normal(0, 8, (H, W))).clip(0, 255)  # G
    bg[:, :, 2] = (grad * 200 + rng.normal(0, 8, (H, W))).clip(0, 255)  # R（天空偏蓝）

    # ── 前景：橙色圆形 ────────────────────────────────────────────────── #
    fg_mask = np.zeros((H, W), dtype=bool)
    cx, cy, r = W // 2, H // 2, int(min(H, W) * 0.28)
    yy, xx = np.mgrid[:H, :W]
    circle = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
    fg_mask = circle

    # 前景颜色（橙红 BGR）
    bg[circle, 0] = (50  + rng.normal(0, 10, circle.sum())).clip(0, 255)
    bg[circle, 1] = (120 + rng.normal(0, 15, circle.sum())).clip(0, 255)
    bg[circle, 2] = (220 + rng.normal(0, 15, circle.sum())).clip(0, 255)

    # 添加一些噪声使其更像真实图片
    noise = rng.normal(0, 5, (H, W, 3)).astype(np.float32)
    img   = (bg + noise).clip(0, 255).astype(np.uint8)

    return img, fg_mask


def test_synthetic():
    print("\n" + "="*60)
    print("  实验 1：合成图像测试（验证算法正确性）")
    print("="*60)

    img, gt_mask = make_synthetic_image(400)
    H, W = img.shape[:2]

    # 矩形紧包前景圆（模拟用户框选）
    cx, cy = W // 2, H // 2
    r_rect = int(min(H, W) * 0.28) + 20   # 留 20px 余量
    rect   = (cx - r_rect, cy - r_rect, 2 * r_rect, 2 * r_rect)
    print(f"  图像尺寸: {W}×{H}，矩形: {rect}")

    gc = GrabCut()
    gc.initialize(img, rect)

    print(f"  β = {_compute_beta(gc.img):.6f}")
    print("  开始迭代（记录能量收敛）：")
    t0 = time.time()
    energies = iterate_with_energy(gc, n_iter=8)
    elapsed  = time.time() - t0
    print(f"  总耗时: {elapsed:.2f}s")

    # ── 精度评估 ─────────────────────────────────────────────────────── #
    pred  = gc.get_foreground_mask()
    tp    = (pred & gt_mask).sum()
    fp    = (pred & ~gt_mask).sum()
    fn    = (~pred & gt_mask).sum()
    iou   = tp / (tp + fp + fn + 1e-6)
    prec  = tp / (tp + fp + 1e-6)
    rec   = tp / (tp + fn + 1e-6)
    print(f"\n  精度评估（vs 圆形真值）:")
    print(f"    IoU       = {iou*100:.1f}%")
    print(f"    Precision = {prec*100:.1f}%")
    print(f"    Recall    = {rec*100:.1f}%")

    return img, gc, gt_mask, energies, rect, "synthetic"


# ═══════════════════════════════════════════════════════════════════════════ #
#   2. Lena 真实图像测试                                                     #
# ═══════════════════════════════════════════════════════════════════════════ #

def test_lena():
    print("\n" + "="*60)
    print("  实验 2：Lena 真实图像测试")
    print("="*60)

    img_path = 'test_llama.jpg'       # 实际是 lena.jpg
    if not os.path.isfile(img_path):
        print("  未找到测试图片，跳过")
        return None

    img = cv2.imread(img_path)
    img = cv2.resize(img, (400, 400))
    H, W = img.shape[:2]

    # 矩形框住 Lena 的脸、帽子和肩膀（人物区域）
    rect = (55, 40, 290, 345)          # (x, y, w, h)
    print(f"  图像尺寸: {W}×{H}，矩形: {rect}")
    print(f"  β = {_compute_beta(img.astype(float)):.6f}")

    gc = GrabCut()
    gc.initialize(img, rect)

    print("  开始迭代：")
    t0 = time.time()
    energies = iterate_with_energy(gc, n_iter=8)
    elapsed  = time.time() - t0
    print(f"  总耗时: {elapsed:.2f}s")

    fg_pct = gc.get_foreground_mask().mean() * 100
    print(f"  最终前景比例: {fg_pct:.1f}%")

    return img, gc, None, energies, rect, "lena"


# ═══════════════════════════════════════════════════════════════════════════ #
#   可视化函数                                                               #
# ═══════════════════════════════════════════════════════════════════════════ #

def visualize_iterations(img, gc_all_steps, rect, save_name):
    """
    绘制不同迭代次数下的分割结果对比图（论文 Fig. 4 风格）。
    gc_all_steps: [(n_iter, GrabCut_result_image), ...]
    """
    n = len(gc_all_steps)
    fig, axes = plt.subplots(1, n + 1, figsize=(4 * (n + 1), 4))

    # 原图 + 矩形
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    axes[0].imshow(img_rgb)
    rx, ry, rw, rh = rect
    rect_patch = mpatches.Rectangle(
        (rx, ry), rw, rh, linewidth=2, edgecolor='lime', facecolor='none'
    )
    axes[0].add_patch(rect_patch)
    axes[0].set_title("输入 + 矩形框", fontproperties='SimHei', fontsize=10)
    axes[0].axis('off')

    for ax, (n_iter, mask_img) in zip(axes[1:], gc_all_steps):
        result_rgb = cv2.cvtColor(mask_img, cv2.COLOR_BGR2RGB)
        ax.imshow(result_rgb)
        ax.set_title(f"迭代 {n_iter} 次", fontproperties='SimHei', fontsize=10)
        ax.axis('off')

    plt.suptitle("GrabCut 迭代分割过程", fontproperties='SimHei', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_name, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {save_name}")


def visualize_energy(energies_list, labels, save_name):
    """绘制能量收敛曲线（论文 Fig. 4a 风格）。"""
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ['steelblue', 'orangered']
    for (energies, label), color in zip(energies_list, colors):
        iters = range(1, len(energies) + 1)
        ax.plot(iters, energies, 'o-', color=color, linewidth=2,
                markersize=5, label=label)

    ax.set_xlabel("迭代次数", fontproperties='SimHei', fontsize=11)
    ax.set_ylabel("Gibbs 能量 E", fontsize=11)
    ax.set_title("GrabCut 能量收敛曲线（论文 Fig. 4a）",
                 fontproperties='SimHei', fontsize=12)
    ax.legend(prop={'family': 'SimHei'})
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_name, dpi=130)
    plt.close()
    print(f"  已保存: {save_name}")


def visualize_gmm(gc: GrabCut, img, save_name):
    """
    可视化前景/背景 GMM 的颜色分布（论文 Fig. 4b/c 风格）：
    将 BGR 像素投影到 RG 平面，用颜色区分前景/背景。
    """
    H, W = img.shape[:2]
    pix  = img.reshape(-1, 3).astype(np.float32)
    flat = gc.mask.ravel()

    bg_pix = pix[(flat == GC_BGD) | (flat == GC_PR_BGD)]
    fg_pix = pix[(flat == GC_FGD) | (flat == GC_PR_FGD)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, pixels, gmm, title, dot_color in [
        (axes[0], bg_pix, gc.bg_gmm, "背景 GMM（K=5）", "steelblue"),
        (axes[1], fg_pix, gc.fg_gmm, "前景 GMM（K=5）", "orangered"),
    ]:
        # 散点：像素 R-G 分布（随机采样以加快绘制）
        idx = np.random.choice(len(pixels), min(1500, len(pixels)), replace=False)
        sp  = pixels[idx]
        ax.scatter(sp[:, 2], sp[:, 1], c=dot_color, alpha=0.25, s=2)

        # GMM 每个分量的均值（BGR → R, G）
        for k in range(gmm.K):
            if not gmm._valid[k]:
                continue
            mu_r, mu_g = gmm.means[k, 2], gmm.means[k, 1]
            w = gmm.weights[k]
            # 用圆圈大小表示权重
            ax.scatter(mu_r, mu_g, s=w * 2000, c='white',
                       edgecolors='black', linewidths=1.5, zorder=5)
            ax.annotate(
                f"k{k+1}\n{w:.2f}",
                (mu_r, mu_g), fontsize=7, ha='center', va='center'
            )

        ax.set_xlim(0, 255); ax.set_ylim(0, 255)
        ax.set_xlabel("R 通道", fontsize=10)
        ax.set_ylabel("G 通道", fontsize=10)
        ax.set_title(title, fontproperties='SimHei', fontsize=11)
        ax.grid(True, alpha=0.2)

    plt.suptitle("GMM 颜色空间分布（白圆=分量均值，大小=权重）",
                 fontproperties='SimHei', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_name, dpi=130)
    plt.close()
    print(f"  已保存: {save_name}")


def visualize_mask_layers(img, gc: GrabCut, gt_mask, rect, save_name):
    """可视化掩码四种标签及最终分割结果。"""
    H, W = img.shape[:2]
    mask = gc.mask

    # 掩码可视化：四色
    mask_vis = np.zeros((H, W, 3), dtype=np.uint8)
    mask_vis[mask == GC_BGD]    = [50,  50,  200]   # 确定背景：蓝
    mask_vis[mask == GC_PR_BGD] = [150, 150, 220]   # 疑似背景：浅蓝
    mask_vis[mask == GC_PR_FGD] = [200, 220, 150]   # 疑似前景：浅绿
    mask_vis[mask == GC_FGD]    = [50,  200, 50]    # 确定前景：绿

    fg = gc.get_foreground_mask()
    # 白背景结果
    white_result = img.copy()
    white_result[~fg] = [255, 255, 255]
    # 黑背景结果
    black_result = gc.get_result()

    cols = 4 if gt_mask is None else 5
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))

    def show(ax, data, title, cmap=None):
        if data.ndim == 3:
            ax.imshow(cv2.cvtColor(data, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontproperties='SimHei', fontsize=10)
        ax.axis('off')

    # 原图 + 矩形
    img_rect = img.copy()
    rx, ry, rw, rh = rect
    cv2.rectangle(img_rect, (rx, ry), (rx+rw, ry+rh), (0, 220, 0), 2)
    show(axes[0], img_rect, "原图 + 矩形框")
    show(axes[1], mask_vis, "掩码标签")
    show(axes[2], white_result, "前景（白色背景）")
    show(axes[3], black_result, "前景（黑色背景）")

    if gt_mask is not None:
        # IoU 评分
        iou = (fg & gt_mask).sum() / ((fg | gt_mask).sum() + 1e-6)
        axes[4].imshow(gt_mask, cmap='gray')
        axes[4].set_title(f"真值掩码\n(IoU={iou*100:.1f}%)",
                          fontproperties='SimHei', fontsize=10)
        axes[4].axis('off')

    # 图例
    from matplotlib.patches import Patch
    legend = [
        Patch(color=np.array([50, 50, 200])/255,  label='GC_BGD 确定背景'),
        Patch(color=np.array([150,150,220])/255,  label='GC_PR_BGD 疑似背景'),
        Patch(color=np.array([200,220,150])/255,  label='GC_PR_FGD 疑似前景'),
        Patch(color=np.array([50, 200, 50])/255,  label='GC_FGD 确定前景'),
    ]
    fig.legend(handles=legend, loc='lower center', ncol=4,
               prop={'family': 'SimHei', 'size': 8},
               bbox_to_anchor=(0.5, -0.05))

    plt.suptitle("GrabCut 分割结果详细展示",
                 fontproperties='SimHei', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_name, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {save_name}")


# ═══════════════════════════════════════════════════════════════════════════ #
#   主流程                                                                   #
# ═══════════════════════════════════════════════════════════════════════════ #

def run_demo(img, rect, tag, gt_mask=None, n_iter=8):
    """
    对单张图运行完整 GrabCut 流程，保存逐步结果和可视化。
    """
    print(f"\n--- 运行演示: {tag} ---")
    H, W = img.shape[:2]

    # 记录逐步分割结果（用于迭代对比图）
    steps_results = []
    milestones = [1, 3, 5, n_iter]

    gc = GrabCut()
    gc.initialize(img, rect)

    # ── 初始状态（0次迭代后）的掩码 ─────────────────────────────────── #
    init_result = img.copy()
    fg0 = gc.get_foreground_mask()
    init_result[~fg0] = [255, 255, 255]

    all_energies = []
    iter_count   = 0

    for milestone in milestones:
        n = milestone - iter_count
        for _ in range(n):
            bg_comp, fg_comp = gc._step1_assign()
            gc._step2_learn(bg_comp, fg_comp)
            gc._step3_cut()
            iter_count += 1
            all_energies.append(compute_energy(gc))
            print(f"  [{tag}] 迭代 {iter_count:2d}  E = {all_energies[-1]:.4e}")

        result = img.copy()
        fg = gc.get_foreground_mask()
        result[~fg] = [255, 255, 255]
        steps_results.append((milestone, result))

    return gc, all_energies, steps_results


if __name__ == '__main__':
    all_energy_data = []

    # ── 实验 1：合成图 ─────────────────────────────────────────────── #
    print("\n" + "="*60)
    print("  实验 1：合成图像（橙色圆形 on 蓝色背景）")
    print("="*60)

    syn_img, syn_gt = make_synthetic_image(400)
    H, W = syn_img.shape[:2]
    cx, cy = W // 2, H // 2
    r_rect = int(min(H, W) * 0.28) + 20
    syn_rect = (cx - r_rect, cy - r_rect, 2 * r_rect, 2 * r_rect)

    # 保存原始合成图
    cv2.imwrite('demo_syn_input.png', syn_img)
    print(f"  输入图像已保存: demo_syn_input.png")

    gc_syn, energies_syn, steps_syn = run_demo(
        syn_img, syn_rect, "合成图", gt_mask=syn_gt, n_iter=8
    )

    # 精度评估
    pred_syn = gc_syn.get_foreground_mask()
    iou = (pred_syn & syn_gt).sum() / ((pred_syn | syn_gt).sum() + 1e-6)
    print(f"\n  [合成图] 最终 IoU = {iou*100:.1f}%")
    all_energy_data.append((energies_syn, "合成图"))

    visualize_iterations(syn_img, steps_syn, syn_rect, 'demo_syn_iterations.png')
    visualize_mask_layers(syn_img, gc_syn, syn_gt, syn_rect, 'demo_syn_details.png')
    visualize_gmm(gc_syn, syn_img, 'demo_syn_gmm.png')

    # ── 实验 2：Lena 真实图 ───────────────────────────────────────── #
    lena_path = 'test_llama.jpg'
    if os.path.isfile(lena_path):
        print("\n" + "="*60)
        print("  实验 2：Lena 真实图像")
        print("="*60)

        lena_img = cv2.imread(lena_path)
        lena_img = cv2.resize(lena_img, (400, 400))
        # 矩形框住脸、帽子和肩膀
        lena_rect = (55, 30, 295, 360)
        print(f"  矩形框: {lena_rect}")

        cv2.imwrite('demo_lena_input.png', lena_img)

        gc_lena, energies_lena, steps_lena = run_demo(
            lena_img, lena_rect, "Lena", gt_mask=None, n_iter=8
        )
        all_energy_data.append((energies_lena, "Lena"))

        visualize_iterations(lena_img, steps_lena, lena_rect, 'demo_lena_iterations.png')
        visualize_mask_layers(lena_img, gc_lena, None, lena_rect, 'demo_lena_details.png')
        visualize_gmm(gc_lena, lena_img, 'demo_lena_gmm.png')

    # ── 能量收敛图 ─────────────────────────────────────────────────── #
    print("\n  绘制能量收敛曲线 ...")
    visualize_energy(all_energy_data, [d[1] for d in all_energy_data], 'demo_energy.png')

    print("\n" + "="*60)
    print("  所有演示完成！生成文件列表：")
    for f in sorted(os.listdir('.')):
        if f.startswith('demo_'):
            size_kb = os.path.getsize(f) // 1024
            print(f"    {f:40s}  {size_kb:4d} KB")
    print("="*60)
