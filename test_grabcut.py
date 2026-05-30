"""
test_grabcut.py — 无需 GUI 的算法核心测试
下载一张测试图片，运行 GrabCut，保存分割结果供验证。
"""

import numpy as np
import cv2
import urllib.request
import os
import time

from gmm import GMM
from grabcut import GrabCut, GC_BGD, GC_FGD, GC_PR_BGD, GC_PR_FGD


# ── 下载测试图片 ──────────────────────────────────────────────────────────── #
TEST_IMG = 'test_llama.jpg'
IMG_URL  = 'https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg'

def get_test_image() -> np.ndarray:
    """获取测试图片（优先从本地加载，否则下载 lena.jpg）。"""
    if not os.path.isfile(TEST_IMG):
        print(f"正在下载测试图片 …")
        try:
            urllib.request.urlretrieve(IMG_URL, TEST_IMG)
            print(f"  已下载: {TEST_IMG}")
        except Exception as e:
            print(f"  下载失败: {e}")
            # 生成一张合成测试图（前景圆形 + 背景噪声）
            img = np.random.randint(50, 100, (300, 400, 3), dtype=np.uint8)
            cv2.circle(img, (200, 150), 80, (150, 200, 100), -1)
            cv2.imwrite(TEST_IMG, img)
            print(f"  已生成合成测试图: {TEST_IMG}")
    return cv2.imread(TEST_IMG)


# ── 单元测试：GMM ─────────────────────────────────────────────────────────── #
def test_gmm():
    print("\n[1] 测试 GMM ...")
    rng = np.random.default_rng(0)

    # 生成两簇像素
    cluster_a = rng.normal([200, 100,  50], 15, (200, 3)).clip(0, 255)
    cluster_b = rng.normal([ 50, 150, 200], 20, (200, 3)).clip(0, 255)
    pixels = np.vstack([cluster_a, cluster_b]).astype(np.float64)

    gmm = GMM(K=5)
    gmm.initialize(pixels)

    # 检查权重之和为 1
    assert abs(gmm.weights.sum() - 1.0) < 1e-6, "权重之和应为 1"

    # 检查每个有效分量的协方差正定
    for k in range(gmm.K):
        if gmm._valid[k]:
            assert np.linalg.det(gmm.covs[k]) > 0, f"分量 {k} 协方差非正定"

    # assign_components 应返回 [0, K) 内的整数
    comps = gmm.assign_components(pixels[:10])
    assert comps.min() >= 0 and comps.max() < gmm.K, "分量索引越界"

    # compute_unary_cost 应返回非负值
    costs = gmm.compute_unary_cost(pixels[:10])
    assert (costs >= 0).all(), "数据项应为非负值"

    print("  ✓ GMM 通过")


# ── 单元测试：beta 计算 ───────────────────────────────────────────────────── #
def test_beta():
    print("\n[2] 测试 beta 计算 ...")
    from grabcut import _compute_beta
    img = np.random.rand(100, 100, 3).astype(np.float64) * 255
    beta = _compute_beta(img)
    assert beta > 0, "beta 应为正数"
    print(f"  ✓ beta = {beta:.6f}")


# ── 集成测试：完整 GrabCut 流程 ───────────────────────────────────────────── #
def test_full_pipeline(img: np.ndarray):
    print("\n[3] 测试完整 GrabCut 流程 ...")

    # 缩放到适中尺寸以加快测试速度
    h, w = img.shape[:2]
    if max(h, w) > 400:
        scale = 400 / max(h, w)
        img   = cv2.resize(img, None, fx=scale, fy=scale)

    h, w = img.shape[:2]
    print(f"  图像尺寸: {w}×{h}")

    # 以中心 60% 区域作为矩形
    rx  = int(w * 0.20);  ry  = int(h * 0.20)
    rw  = int(w * 0.60);  rh  = int(h * 0.60)
    rect = (rx, ry, rw, rh)

    gc = GrabCut()
    gc.initialize(img, rect)
    assert gc.initialized, "initialize 后 initialized 应为 True"

    # 检查初始掩码
    outside = (gc.mask == GC_BGD)
    inside  = (gc.mask == GC_PR_FGD)
    assert outside.any() and inside.any(), "初始掩码应同时包含背景和前景区域"
    print(f"  初始掩码: {outside.sum()} 背景像素, {inside.sum()} 前景像素")

    # 运行迭代
    t0 = time.time()
    gc.iterate(3)
    elapsed = time.time() - t0
    print(f"  3 次迭代耗时: {elapsed:.2f} 秒")

    # 检查结果
    fg_mask = gc.get_foreground_mask()
    fg_ratio = fg_mask.mean()
    print(f"  前景像素比例: {fg_ratio*100:.1f}%")
    assert 0 < fg_ratio < 1, "前景掩码不应全黑或全白"

    # 保存结果
    result = gc.get_result()
    cv2.imwrite('test_result_black.png', result)

    white_bg = img.copy()
    white_bg[~fg_mask] = [255, 255, 255]
    cv2.imwrite('test_result_white.png', white_bg)

    mask_img = fg_mask.astype(np.uint8) * 255
    cv2.imwrite('test_result_mask.png', mask_img)

    print("  ✓ 结果已保存: test_result_black.png / test_result_white.png / test_result_mask.png")

    # 测试 refine（模拟用户涂抹）
    cy, cx = h // 2, w // 2
    cv2.circle(gc.mask, (cx, cy), 10, GC_FGD, -1)      # 涂抹前景
    cv2.circle(gc.mask, (5, 5),  10, GC_BGD,  -1)      # 涂抹背景
    gc.refine()
    print("  ✓ refine（涂抹后图割）通过")

    return gc


# ── 主函数 ───────────────────────────────────────────────────────────────── #
if __name__ == '__main__':
    print("=" * 50)
    print("  GrabCut 算法测试")
    print("=" * 50)

    test_gmm()
    test_beta()

    img = get_test_image()
    if img is None:
        print("无法加载测试图片，跳过集成测试")
    else:
        test_full_pipeline(img)

    print("\n" + "=" * 50)
    print("  所有测试通过 ✓")
    print("=" * 50)
