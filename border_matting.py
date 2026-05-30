"""
border_matting.py — 边界抠图（Border Matting）
参考：Rother, Kolmogorov, Blake — GrabCut, SIGGRAPH 2004, Section 4

算法概述：
  1. 对硬分割掩码提取最大外轮廓 C
  2. 在轮廓两侧 ±W 像素范围内建立不确定区域 TU
  3. 为 TU 中每个像素计算轮廓参数 t（最近轮廓点）和有符号距离 r
  4. 在轮廓每个点 t 的 L×L 邻域内估计前景/背景高斯参数
  5. 通过动态规划（DP）最小化论文 Eq.12 的能量，
     求解每个轮廓点的转换位置 Δ_t 和过渡宽度 σ_t
  6. 将软阶跃函数 g(r; Δ_t, σ_t) 的值作为 TU 像素的 alpha 值返回
"""

import numpy as np
import cv2

# ── 论文超参数（Section 4） ───────────────────────────────────────────────── #
W_HALF   = 6        # 轮廓两侧窄带半宽 w（像素）
L_LOCAL  = 41       # 局部颜色估计区域边长 L（像素）
N_DELTA  = 30       # Δ 离散化级数（论文给出 30）
N_SIGMA  = 10       # σ 离散化级数（论文给出 10）
LAMBDA_1 = 50.0     # Δ 平滑项系数 λ₁（论文给出 50）
LAMBDA_2 = 1000.0   # σ 平滑项系数 λ₂（论文给出 10³）
MAX_T    = 300      # 最大轮廓采样点数（过长时均匀下采样以控制速度）


# ═══════════════════════════════════════════════════════════════════════════ #
#   辅助函数                                                                  #
# ═══════════════════════════════════════════════════════════════════════════ #

def _fit_gaussian(pixels: np.ndarray):
    """
    对一组 BGR 像素（float64）拟合单高斯分布。

    返回 (μ, Σ⁻¹, log|Σ|)。当样本数不足时返回弱信息先验。
    """
    n = len(pixels)
    if n == 0:
        mu      = np.full(3, 128.0)
        cov_inv = np.eye(3) * 1e-4
        log_det = np.log(1e4) * 3
        return mu, cov_inv, log_det

    mu = pixels.mean(axis=0)
    if n == 1:
        cov_inv = np.eye(3) * 1e-4
        log_det = np.log(1e4) * 3
        return mu, cov_inv, log_det

    diff = pixels - mu
    cov  = (diff.T @ diff) / n + np.eye(3) * 1.0   # 正则化确保正定

    sign, log_det = np.linalg.slogdet(cov)
    if sign <= 0:
        cov     += np.eye(3) * 10.0
        sign, log_det = np.linalg.slogdet(cov)

    try:
        cov_inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        cov_inv = np.eye(3) * 1e-4
        log_det = np.log(1e4) * 3

    return mu, cov_inv, float(log_det)


# ═══════════════════════════════════════════════════════════════════════════ #
#   主函数                                                                    #
# ═══════════════════════════════════════════════════════════════════════════ #

def border_matting(img: np.ndarray, fg_mask: np.ndarray,
                   verbose: bool = True) -> np.ndarray:
    """
    边界抠图，计算分割轮廓附近的软 alpha 值。

    参数：
        img     : (H, W, 3) uint8  BGR 图像
        fg_mask : (H, W) bool      硬分割掩码（True=前景）
        verbose : bool             是否打印进度信息

    返回：
        alpha   : (H, W) float64，值域 [0,1]
                  TU 窄带内为软过渡值，其余位置保持硬分割的 0 / 1
    """
    H, W   = img.shape[:2]
    img_f  = img.astype(np.float64)

    def _log(msg):
        if verbose:
            print(f"  [BorderMatting] {msg}")

    # ══ 1. 提取最大外轮廓 C ════════════════════════════════════════════════ #
    fg_u8 = fg_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        _log("未找到轮廓，跳过")
        return fg_mask.astype(np.float64)

    contour = max(contours, key=cv2.contourArea).squeeze()   # (T_orig, 2) (x,y)
    if contour.ndim != 2 or len(contour) < 4:
        _log("轮廓退化，跳过")
        return fg_mask.astype(np.float64)

    cx_arr = contour[:, 0].astype(np.float32)   # x 坐标序列
    cy_arr = contour[:, 1].astype(np.float32)   # y 坐标序列

    # 均匀下采样
    if len(cx_arr) > MAX_T:
        idx    = np.round(np.linspace(0, len(cx_arr) - 1, MAX_T)).astype(int)
        cx_arr = cx_arr[idx]
        cy_arr = cy_arr[idx]
    T = len(cx_arr)
    _log(f"轮廓点数 T={T}，窄带半宽 W={W_HALF}")

    # ══ 2. 构建 TU 窄带，计算有符号距离 r_map ════════════════════════════ #
    # 绘制近似轮廓线（polylines 比 drawContours 更精确地使用采样点）
    contour_img = np.zeros((H, W), dtype=np.uint8)
    pts = np.stack([cx_arr, cy_arr], axis=1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(contour_img, [pts], isClosed=True, color=255, thickness=1)

    dist_map = cv2.distanceTransform(255 - contour_img, cv2.DIST_L2, 3)  # (H,W)
    tu_mask  = dist_map <= W_HALF                                          # TU 区域

    # 有符号距离：前景内为正，背景侧为负（与论文中 r 的正方向一致）
    r_map           = dist_map.astype(np.float64)
    r_map[~fg_mask] = -r_map[~fg_mask]

    # 获取 TU 像素坐标列表
    tu_yx = np.argwhere(tu_mask)   # (|TU|, 2)，每行为 (y, x)
    n_tu  = len(tu_yx)
    if n_tu == 0:
        _log("TU 窄带为空，跳过")
        return fg_mask.astype(np.float64)
    _log(f"TU 像素数 |TU|={n_tu}")

    # ── 分批计算每个 TU 像素到最近轮廓点的索引 t ─────────────────────── #
    BATCH = 4000
    tu_t  = np.zeros(n_tu, dtype=int)
    for s in range(0, n_tu, BATCH):
        e  = s + BATCH
        ys = tu_yx[s:e, 0].astype(np.float32)
        xs = tu_yx[s:e, 1].astype(np.float32)
        dy = ys[:, None] - cy_arr[None, :]   # (B, T)
        dx = xs[:, None] - cx_arr[None, :]   # (B, T)
        tu_t[s:e] = (dy**2 + dx**2).argmin(axis=1)

    # ══ 3. 为每个轮廓点 t 拟合局部前景/背景高斯（论文 Eq.15 中的 μ_t, Σ_t）══ #
    half_L  = L_LOCAL // 2
    tb_mask = ~fg_mask   # 硬背景

    mu_fg_t   = np.zeros((T, 3))
    mu_bg_t   = np.zeros((T, 3))
    icov_fg_t = np.zeros((T, 3, 3))
    icov_bg_t = np.zeros((T, 3, 3))
    ld_fg_t   = np.zeros(T)
    ld_bg_t   = np.zeros(T)

    for t in range(T):
        ty = int(cy_arr[t]);  tx = int(cx_arr[t])
        y0, y1 = max(0, ty - half_L), min(H, ty + half_L + 1)
        x0, x1 = max(0, tx - half_L), min(W, tx + half_L + 1)
        roi    = img_f[y0:y1, x0:x1]           # L×L 局部区域
        fp     = roi[fg_mask[y0:y1, x0:x1]].reshape(-1, 3)   # 前景像素
        bp     = roi[tb_mask[y0:y1, x0:x1]].reshape(-1, 3)   # 背景像素
        mu_fg_t[t],   icov_fg_t[t], ld_fg_t[t] = _fit_gaussian(fp)
        mu_bg_t[t],   icov_bg_t[t], ld_bg_t[t] = _fit_gaussian(bp)

    # ══ 4. 向量化计算每个 TU 像素的 -logN 代价 D_fg 和 D_bg ════════════ #
    tu_r = r_map[tu_yx[:, 0], tu_yx[:, 1]]    # (|TU|,) 有符号距离
    tu_z = img_f[tu_yx[:, 0], tu_yx[:, 1]]    # (|TU|, 3) 颜色

    diff_fg = tu_z - mu_fg_t[tu_t]             # (|TU|, 3)
    diff_bg = tu_z - mu_bg_t[tu_t]             # (|TU|, 3)

    # Mahalanobis 距离（批量）：d²ᵢ = diffᵢᵀ Σ⁻¹ diffᵢ
    tmp_fg  = np.einsum('bi,bij->bj', diff_fg, icov_fg_t[tu_t])  # (|TU|, 3)
    tmp_bg  = np.einsum('bi,bij->bj', diff_bg, icov_bg_t[tu_t])
    maha_fg = (tmp_fg * diff_fg).sum(axis=1)                      # (|TU|,)
    maha_bg = (tmp_bg * diff_bg).sum(axis=1)

    tu_D_fg = np.clip(0.5 * (ld_fg_t[tu_t] + maha_fg), 0.0, 1e6)
    tu_D_bg = np.clip(0.5 * (ld_bg_t[tu_t] + maha_bg), 0.0, 1e6)

    # ══ 5. 预计算 data_cost[t, di, si]（论文 Eq.12 数据项） ═════════════ #
    #
    # data_cost[t, di, si] = Σ_{n: t(n)=t}  D̃_n(g(r_n; Δ_di, σ_si))
    #
    # 其中 D̃_n(α) ≈ (1-α)·D_bg(n) + α·D_fg(n)
    # （对混合高斯代价 -logN(z; (1-α)μ_bg+α·μ_fg, ...) 的线性近似，
    #   避免对每组(Δ,σ)重新求矩阵逆，大幅提升速度）
    #
    # α = sigmoid((r - Δ) / σ)
    #
    delta_grid = np.linspace(-W_HALF, W_HALF, N_DELTA)    # (N_DELTA,)
    sigma_grid = np.linspace(0.5, W_HALF / 2.0, N_SIGMA)  # (N_SIGMA,)

    data_cost = np.zeros((T, N_DELTA, N_SIGMA))
    tu_dD     = tu_D_fg - tu_D_bg   # (|TU|,)  D_fg - D_bg

    for t in range(T):
        gmask = (tu_t == t)
        if not gmask.any():
            continue
        r_g  = tu_r[gmask]       # (ng,)
        dD_g = tu_dD[gmask]      # (ng,)
        C_bg = tu_D_bg[gmask].sum()   # Σ D_bg，与 (Δ, σ) 无关

        # alpha: (ng, N_DELTA, N_SIGMA)
        r_e = r_g[:, None, None]
        d_e = delta_grid[None, :, None]
        s_e = np.maximum(sigma_grid[None, None, :], 0.1)
        exponent = np.clip(-(r_e - d_e) / s_e, -50.0, 50.0)
        alpha_g  = 1.0 / (1.0 + np.exp(exponent))

        # Σ_n [(1-α)·D_bg + α·D_fg] = C_bg + Σ_n [α·ΔD]
        data_cost[t] = C_bg + (alpha_g * dD_g[:, None, None]).sum(axis=0)

    # ══ 6. 两次前向 DP（针对闭合轮廓的两遍近似，见论文） ═════════════════ #
    #
    # 能量：E = Σ_t data_cost[t, di_t, si_t]
    #           + Σ_t [λ₁(Δ_t - Δ_{t+1})² + λ₂(σ_t - σ_{t+1})²]   (Eq.13)
    #
    # 转换代价差分矩阵（可复用）
    dd2 = LAMBDA_1 * (delta_grid[:, None] - delta_grid[None, :])**2  # (di, pdi)
    ds2 = LAMBDA_2 * (sigma_grid[:, None] - sigma_grid[None, :])**2  # (si, psi)

    def _run_dp(init_dp: np.ndarray, traversal: list):
        """
        在给定遍历序列上执行前向 DP。

        参数：
            init_dp   : (N_DELTA, N_SIGMA) float，起始 DP 矩阵
            traversal : 依次访问的时间步索引列表（不含起始点）

        返回：
            dp_final : (N_DELTA, N_SIGMA) 最终 DP 值
            back     : (n_steps, N_DELTA, N_SIGMA) int16，反向追踪指针
                       back[step, di, si] = pdi * N_SIGMA + psi（前驱状态扁平索引）
        """
        n_steps  = len(traversal)
        back_arr = np.zeros((n_steps, N_DELTA, N_SIGMA), dtype=np.int16)
        dp       = init_dp.copy()

        for step_i, t in enumerate(traversal):
            # 展开代价张量：axes = (di, si, pdi, psi)
            # cost4d[di,si,pdi,psi] = dp[pdi,psi] + dd2[di,pdi] + ds2[si,psi]
            cost4d = (
                dp[None, None, :, :]        # (1, 1, pdi, psi)
                + dd2[:, None, :, None]     # (di, 1, pdi, 1)
                + ds2[None, :, None, :]     # (1, si, 1, psi)
            )                               # → (N_DELTA, N_SIGMA, N_DELTA, N_SIGMA)

            cost_f = cost4d.reshape(N_DELTA, N_SIGMA, N_DELTA * N_SIGMA)
            back_arr[step_i] = cost_f.argmin(axis=2).astype(np.int16)
            dp = cost_f.min(axis=2) + data_cost[t]

        return dp, back_arr

    def _backtrack(back_arr: np.ndarray, final_di: int, final_si: int):
        """
        从最终状态 (final_di, final_si) 反向回溯，恢复最优状态序列。

        返回 seq_di, seq_si：长度为 n_steps 的数组，
        seq[step_i] 是 traversal[step_i] 对应时间步的最优 (di, si)。
        """
        n_steps = back_arr.shape[0]
        seq_di  = np.zeros(n_steps, dtype=int)
        seq_si  = np.zeros(n_steps, dtype=int)
        cur_di, cur_si = final_di, final_si

        for step_i in range(n_steps - 1, -1, -1):
            seq_di[step_i] = cur_di
            seq_si[step_i] = cur_si
            if step_i > 0:
                flat   = int(back_arr[step_i, cur_di, cur_si])
                cur_di = flat // N_SIGMA
                cur_si = flat  % N_SIGMA

        return seq_di, seq_si

    # ── 第一次前向 DP（t = 0 → T-1，用于为第二次 DP 提供 T//2 处的初始状态）─ #
    init_dp1 = data_cost[0].copy()
    trav1    = list(range(1, T))
    dp1, back1 = _run_dp(init_dp1, trav1)

    b1_di, b1_si = (int(x) for x in np.unravel_index(dp1.argmin(), dp1.shape))
    seq1_di, seq1_si = _backtrack(back1, b1_di, b1_si)
    # seq1[i] 对应 trav1[i] = i+1；T_half 对应 seq1[T_half-1]
    T_half  = T // 2
    di_mid  = seq1_di[T_half - 1] if T_half > 0 else b1_di
    si_mid  = seq1_si[T_half - 1] if T_half > 0 else b1_si

    # ── 第二次前向 DP（从 T_half 绕圈一圈，给出全局最优估计） ─────────── #
    INF      = 1e15
    init_dp2 = np.full((N_DELTA, N_SIGMA), INF)
    init_dp2[di_mid, si_mid] = data_cost[T_half, di_mid, si_mid]

    trav2 = list(range(T_half + 1, T)) + list(range(0, T_half))
    dp2, back2 = _run_dp(init_dp2, trav2)

    b2_di, b2_si = (int(x) for x in np.unravel_index(dp2.argmin(), dp2.shape))
    seq2_di, seq2_si = _backtrack(back2, b2_di, b2_si)

    # 将回溯结果写入完整的最优参数序列
    opt_di = np.zeros(T, dtype=int)
    opt_si = np.zeros(T, dtype=int)
    opt_di[T_half] = di_mid
    opt_si[T_half] = si_mid
    for step_i, t in enumerate(trav2):
        opt_di[t] = seq2_di[step_i]
        opt_si[t] = seq2_si[step_i]

    opt_delta = delta_grid[opt_di]   # (T,) 最优过渡位移 Δ_t
    opt_sigma = sigma_grid[opt_si]   # (T,) 最优过渡宽度 σ_t
    _log(f"Δ ∈ [{opt_delta.min():.2f}, {opt_delta.max():.2f}]，"
         f"σ ∈ [{opt_sigma.min():.2f}, {opt_sigma.max():.2f}]")

    # ══ 7. 将软 alpha 值赋给 TU 像素 ════════════════════════════════════ #
    alpha = fg_mask.astype(np.float64)   # 以硬分割为基础

    d_g      = opt_delta[tu_t]                     # (|TU|,) 对应 Δ_t
    s_g      = np.maximum(opt_sigma[tu_t], 0.1)    # (|TU|,) 对应 σ_t（下限 0.1）
    exponent = np.clip(-(tu_r - d_g) / s_g, -50.0, 50.0)
    alpha[tu_yx[:, 0], tu_yx[:, 1]] = 1.0 / (1.0 + np.exp(exponent))

    return np.clip(alpha, 0.0, 1.0)


def apply_alpha_composite(img: np.ndarray, alpha: np.ndarray,
                          bg_color=(0, 0, 0)) -> np.ndarray:
    """
    将 alpha 图与纯色背景合成，返回 uint8 图像。

    参数：
        img      : (H, W, 3) uint8 BGR 原图
        alpha    : (H, W) float64，值域 [0,1]
        bg_color : (B, G, R) 背景颜色，默认黑色

    返回：
        composite : (H, W, 3) uint8
    """
    a3 = alpha[:, :, np.newaxis]       # (H, W, 1)
    bg = np.array(bg_color, dtype=np.float64)[np.newaxis, np.newaxis, :]
    result = a3 * img.astype(np.float64) + (1 - a3) * bg
    return np.clip(result, 0, 255).astype(np.uint8)
