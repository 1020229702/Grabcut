"""
grabcut.py — GrabCut 图像分割算法主体
参考：Rother, Kolmogorov, Blake — SIGGRAPH 2004

算法整体流程（论文 Fig. 3）：
  初始化：用户框出矩形 → 框外设为确定背景，框内设为疑似前景
         ↓
  迭代最小化：
    Step 1. 分配 GMM 分量（对每个像素找到最优的 Gaussian 分量）
    Step 2. 学习 GMM 参数（用当前分配重新估计 Gaussian 参数）
    Step 3. 图割估计分割（用 max-flow 求解全局最优标签）
         ↓  （循环直至收敛）
  用户编辑（可选）：涂抹前景/背景 → 再次执行 Step 3
"""

import numpy as np
import maxflow
from gmm import GMM
from border_matting import border_matting, apply_alpha_composite

# ── 掩码标签常量（与 OpenCV grabCut 保持一致） ─────────────────────────── #
GC_BGD    = 0   # 确定背景（矩形外 / 用户背景笔刷）
GC_FGD    = 1   # 确定前景（用户前景笔刷）
GC_PR_BGD = 2   # 疑似背景（可被更新）
GC_PR_FGD = 3   # 疑似前景（矩形内初始值）

# ── 算法超参数（来自论文） ─────────────────────────────────────────────── #
K      = 5          # 每类 GMM 分量数
GAMMA  = 50.0       # 平滑项常数（论文 Eq. 11 中的 γ）
LAMBDA = 9 * GAMMA  # 硬约束边权重（远大于最大数据项）


# ═══════════════════════════════════════════════════════════════════════════ #
#   辅助函数：β 与平滑权重                                                  #
# ═══════════════════════════════════════════════════════════════════════════ #

def _compute_beta(img: np.ndarray) -> float:
    """
    计算对比度自适应参数 β（论文 Eq. 5）：

        β = ( 2 · E[ ||z_m − z_n||² ] )⁻¹

    β 使平滑项的指数在合适的对比度处切换，确保在纹理丰富区域减弱平滑约束。

    参数：
        img : (H, W, 3) float64 图像

    返回：
        float  β 值
    """
    left    = img[:, 1:]   - img[:, :-1]    # (H, W-1, 3)
    upleft  = img[1:, 1:]  - img[:-1, :-1]  # (H-1, W-1, 3)
    up      = img[1:, :]   - img[:-1, :]    # (H-1, W,   3)
    upright = img[1:, :-1] - img[:-1, 1:]   # (H-1, W-1, 3)

    sq_sum = (
        (left    ** 2).sum()
        + (upleft  ** 2).sum()
        + (up      ** 2).sum()
        + (upright ** 2).sum()
    )
    h, w = img.shape[:2]
    # 8 邻域中所有无向边对的数量
    n_pairs = (
        h * (w - 1)
        + (h - 1) * (w - 1)
        + (h - 1) * w
        + (h - 1) * (w - 1)
    )
    return 1.0 / (2.0 * sq_sum / n_pairs)


def _compute_smooth_weights(
    img: np.ndarray, beta: float, gamma: float = GAMMA
) -> tuple:
    """
    计算 8 邻域的成对平滑（N-link）权重（论文 Eq. 11）：

        w_{m,n} = γ / dist(m,n) · exp( −β · ||z_m − z_n||² )

    水平/垂直方向 dist=1，对角方向 dist=√2。

    返回四个形状均为 (H, W) 的 float64 数组（已补零边界）：
        w_l   — (y,x) ↔ (y,   x-1)  左
        w_ul  — (y,x) ↔ (y-1, x-1)  左上
        w_u   — (y,x) ↔ (y-1, x  )  上
        w_ur  — (y,x) ↔ (y-1, x+1)  右上

    数组在 index (y,x) 处存储从像素 (y,x) 到对应邻居的权重。
    超出图像边界的位置填 0（PyMaxflow 会忽略越界边）。
    """
    H, W = img.shape[:2]

    def weighted_exp(diff):
        return np.exp(-beta * (diff ** 2).sum(axis=2))

    # ── 原始权重（未填充，尺寸与有效像素对一一对应） ─────────────────── #
    raw_l  = gamma              * weighted_exp(img[:, 1:]   - img[:, :-1])   # (H, W-1)
    raw_ul = (gamma/np.sqrt(2)) * weighted_exp(img[1:, 1:]  - img[:-1, :-1]) # (H-1,W-1)
    raw_u  = gamma              * weighted_exp(img[1:, :]   - img[:-1, :])   # (H-1, W)
    raw_ur = (gamma/np.sqrt(2)) * weighted_exp(img[1:, :-1] - img[:-1, 1:])  # (H-1,W-1)

    # ── 填充到 (H, W)，使 w[y,x] = 从 (y,x) 指向目标邻居的权重 ─────── #
    #   左  ：目标 = (y, x-1)     → w[y,x] = raw_l[y,   x-1]   x≥1
    #   左上：目标 = (y-1, x-1)   → w[y,x] = raw_ul[y-1, x-1]  y≥1,x≥1
    #   上  ：目标 = (y-1, x)     → w[y,x] = raw_u[y-1,  x  ]  y≥1
    #   右上：目标 = (y-1, x+1)   → w[y,x] = raw_ur[y-1, x  ]  y≥1,x<W-1
    w_l  = np.zeros((H, W)); w_l[:,  1:]   = raw_l
    w_ul = np.zeros((H, W)); w_ul[1:, 1:]  = raw_ul
    w_u  = np.zeros((H, W)); w_u[ 1:, :]   = raw_u
    w_ur = np.zeros((H, W)); w_ur[1:, :-1] = raw_ur

    return w_l, w_ul, w_u, w_ur


# ═══════════════════════════════════════════════════════════════════════════ #
#   GrabCut 主类                                                             #
# ═══════════════════════════════════════════════════════════════════════════ #

class GrabCut:
    """
    GrabCut 交互式前景提取算法。

    基本用法::

        gc = GrabCut()
        gc.initialize(img, rect)   # 用矩形初始化
        gc.iterate(5)              # 运行 5 次完整迭代
        fg = gc.get_foreground_mask()

    用户涂抹后::

        gc.mask[user_fg_region] = GC_FGD
        gc.mask[user_bg_region] = GC_BGD
        gc.refine()                # 仅执行一次图割（Step 3）
    """

    def __init__(self, K: int = K, gamma: float = GAMMA):
        self.K     = K
        self.gamma = gamma
        self.lam   = 9 * gamma      # λ：硬约束边权重

        self.bg_gmm: GMM = GMM(K)   # 背景 GMM
        self.fg_gmm: GMM = GMM(K)   # 前景 GMM

        self.img:    np.ndarray = None  # (H, W, 3) float64
        self.mask:   np.ndarray = None  # (H, W) uint8，含 GC_* 标签
        self._smooth: tuple     = None  # (w_l, w_ul, w_u, w_ur) 缓存
        self.initialized: bool  = False

    # ── 公共接口 ────────────────────────────────────────────────────────── #

    def initialize(self, img: np.ndarray, rect: tuple) -> None:
        """
        由用户绘制的矩形初始化 GrabCut。

        参数：
            img  : (H, W, 3) uint8 BGR 图像（cv2.imread 返回的格式）
            rect : (x, y, width, height) 矩形框坐标（像素）

        初始化逻辑（论文 Fig. 3 Initialisation 部分）：
            - 矩形外 → GC_BGD（确定背景 TB）
            - 矩形内 → GC_PR_FGD（疑似前景 TU，TF 初始为空）
            - 用矩形外像素初始化背景 GMM，矩形内像素初始化前景 GMM
        """
        self.img = img.astype(np.float64)
        H, W = img.shape[:2]

        # 建立初始掩码
        self.mask = np.full((H, W), GC_BGD, dtype=np.uint8)
        rx, ry, rw, rh = rect
        rx, ry  = max(0, rx),      max(0, ry)
        rx2, ry2 = min(W, rx + rw), min(H, ry + rh)
        self.mask[ry:ry2, rx:rx2] = GC_PR_FGD

        # 预计算 β 和平滑权重（迭代过程中保持不变）
        beta = _compute_beta(self.img)
        self._smooth = _compute_smooth_weights(self.img, beta, self.gamma)

        # 用 K-means 初始化 GMM
        self._init_gmms()
        self.initialized = True

    def iterate(self, n_iter: int = 5) -> None:
        """
        执行 n_iter 次完整 GrabCut 迭代（Steps 1–3）。
        对应论文 Fig. 3 "Iterative minimisation" 循环。
        """
        assert self.initialized, "请先调用 initialize()"
        for _ in range(n_iter):
            bg_comp, fg_comp = self._step1_assign()
            self._step2_learn(bg_comp, fg_comp)
            self._step3_cut()

    def refine(self) -> None:
        """
        仅执行 Step 3（一次图割），用于用户涂抹修正后的快速更新。
        对应论文 Fig. 3 "User editing — Edit" 中的"Perform step 3 once"。
        """
        assert self.initialized, "请先调用 initialize()"
        self._step3_cut()

    def get_foreground_mask(self) -> np.ndarray:
        """返回 (H, W) bool 掩码，True 处为前景像素。"""
        return (self.mask == GC_FGD) | (self.mask == GC_PR_FGD)

    def get_result(self) -> np.ndarray:
        """返回 (H, W, 3) uint8 图像，背景像素置为黑色。"""
        fg  = self.get_foreground_mask()
        out = self.img.copy()
        out[~fg] = 0
        return out.astype(np.uint8)

    def apply_border_matting(self, verbose: bool = True) -> np.ndarray:
        """
        对当前硬分割结果执行边界抠图（论文 Section 4），
        在轮廓附近计算软 alpha 透明度。

        参数：
            verbose : bool  是否打印进度信息

        返回：
            alpha : (H, W) float64，值域 [0,1]
                    轮廓 ±6 像素内为软过渡值，其余为 0 或 1
        """
        assert self.initialized, "请先调用 initialize() 并运行分割"
        fg_mask = self.get_foreground_mask()
        return border_matting(
            self.img.astype(np.uint8), fg_mask, verbose=verbose
        )

    def get_matted_result(self, bg_color=(0, 0, 0),
                          verbose: bool = True) -> tuple:
        """
        执行边界抠图后合成结果图。

        返回：
            alpha   : (H, W) float64  软 alpha 图
            result  : (H, W, 3) uint8 合成后的图像（背景为 bg_color）
        """
        alpha  = self.apply_border_matting(verbose=verbose)
        result = apply_alpha_composite(
            self.img.astype(np.uint8), alpha, bg_color
        )
        return alpha, result

    # ── 私有辅助方法 ─────────────────────────────────────────────────────── #

    def _init_gmms(self) -> None:
        """用 K-means 分别初始化背景/前景 GMM（仅在 initialize 时调用）。"""
        pix  = self.img.reshape(-1, 3)
        flat = self.mask.ravel()
        self.bg_gmm.initialize(pix[(flat == GC_BGD) | (flat == GC_PR_BGD)])
        self.fg_gmm.initialize(pix[(flat == GC_FGD) | (flat == GC_PR_FGD)])

    def _step1_assign(self) -> tuple:
        """
        Step 1：为每个像素分配最优 GMM 分量。

            kn := argmin_k  D(αn, k, θ, zn)

        背景像素用背景 GMM 分配，前景像素用前景 GMM 分配。
        返回 bg_comp, fg_comp — 形状均为 (H*W,) 的 int 数组。
        """
        pix  = self.img.reshape(-1, 3)
        flat = self.mask.ravel()
        N    = len(pix)

        bg_comp = np.zeros(N, dtype=int)
        fg_comp = np.zeros(N, dtype=int)

        bg_idx = (flat == GC_BGD) | (flat == GC_PR_BGD)
        fg_idx = (flat == GC_FGD) | (flat == GC_PR_FGD)

        if bg_idx.any():
            bg_comp[bg_idx] = self.bg_gmm.assign_components(pix[bg_idx])
        if fg_idx.any():
            fg_comp[fg_idx] = self.fg_gmm.assign_components(pix[fg_idx])

        return bg_comp, fg_comp

    def _step2_learn(
        self, bg_comp: np.ndarray, fg_comp: np.ndarray
    ) -> None:
        """
        Step 2：由当前像素–分量对重新估计 GMM 参数（MLE）。

            θ := argmin_θ  U(α, k, θ, z)
        """
        pix  = self.img.reshape(-1, 3)
        flat = self.mask.ravel()

        bg_idx = (flat == GC_BGD) | (flat == GC_PR_BGD)
        fg_idx = (flat == GC_FGD) | (flat == GC_PR_FGD)

        if bg_idx.any():
            self.bg_gmm.update(pix[bg_idx], bg_comp[bg_idx])
        if fg_idx.any():
            self.fg_gmm.update(pix[fg_idx], fg_comp[fg_idx])

    def _step3_cut(self) -> None:
        """
        Step 3：通过 max-flow / min-cut 更新 α 标签。

        s-t 图构建约定（source = 前景，sink = 背景）：

            source_cap[n] = 从 source(FG) 到像素 n 的容量
                          = 将 n 分配到 sink(BG) 的代价
                          = min_k D(BG, k, θ, zn)

            sink_cap[n]   = 从像素 n 到 sink(BG) 的容量
                          = 将 n 分配到 source(FG) 的代价
                          = min_k D(FG, k, θ, zn)

        硬约束（λ >> 最大可能数据项）：
            GC_BGD → sink_cap = λ（强制留在 sink/BG 侧）
            GC_FGD → source_cap = λ（强制留在 source/FG 侧）

        图割后（PyMaxflow ≥1.3 实测约定）：
            segments[y,x] = True  → SINK(BG)   侧 → GC_PR_BGD
            segments[y,x] = False → SOURCE(FG) 侧 → GC_PR_FGD
        """
        H, W = self.img.shape[:2]
        pix  = self.img.reshape(-1, 3)
        flat = self.mask.ravel()

        # ── 一元（数据）项 ─────────────────────────────────────────────── #
        bg_cost = self.bg_gmm.compute_unary_cost(pix)  # (N,) 背景数据项
        fg_cost = self.fg_gmm.compute_unary_cost(pix)  # (N,) 前景数据项

        source_cap = bg_cost.copy()   # cost(n ∈ sink/BG)  = bg 数据项
        sink_cap   = fg_cost.copy()   # cost(n ∈ source/FG) = fg 数据项

        # 硬约束覆盖 GMM 项
        source_cap[flat == GC_BGD] = 0
        sink_cap  [flat == GC_BGD] = self.lam   # 强制 → BG(sink)

        source_cap[flat == GC_FGD] = self.lam   # 强制 → FG(source)
        sink_cap  [flat == GC_FGD] = 0

        # ── 构建 s-t 图（使用 PyMaxflow 网格接口） ────────────────────── #
        g       = maxflow.GraphFloat()
        nodeids = g.add_grid_nodes((H, W))   # (H, W) 节点索引数组

        # 终端边（T-links）
        g.add_grid_tedges(
            nodeids,
            source_cap.reshape(H, W),
            sink_cap.reshape(H, W)
        )

        # 成对平滑边（N-links），8 邻域，4 个方向（避免重复计数）
        w_l, w_ul, w_u, w_ur = self._smooth

        # 结构矩阵：中心 [1,1] 表示自身，偏移量 (dr,dc) = (row-1, col-1)
        struct_l  = np.array([[0,0,0],[1,0,0],[0,0,0]], dtype=bool)  # (0,-1) 左
        struct_ul = np.array([[1,0,0],[0,0,0],[0,0,0]], dtype=bool)  # (-1,-1) 左上
        struct_u  = np.array([[0,1,0],[0,0,0],[0,0,0]], dtype=bool)  # (-1, 0) 上
        struct_ur = np.array([[0,0,1],[0,0,0],[0,0,0]], dtype=bool)  # (-1,+1) 右上

        g.add_grid_edges(nodeids, w_l,  struct_l,  symmetric=True)
        g.add_grid_edges(nodeids, w_ul, struct_ul, symmetric=True)
        g.add_grid_edges(nodeids, w_u,  struct_u,  symmetric=True)
        g.add_grid_edges(nodeids, w_ur, struct_ur, symmetric=True)

        # ── 最大流 / 最小割 ───────────────────────────────────────────── #
        g.maxflow()

        # PyMaxflow ≥1.3 实测：get_grid_segments 返回 True = SINK 侧（背景），
        # False = SOURCE 侧（前景）。已通过简单测试用例验证，与旧版约定相反。
        segments = g.get_grid_segments(nodeids)   # (H, W) bool

        # 仅更新疑似（probable）像素的标签；确定像素（GC_BGD/GC_FGD）保持不变
        pr_2d = (self.mask == GC_PR_BGD) | (self.mask == GC_PR_FGD)
        self.mask[pr_2d &  segments] = GC_PR_BGD  # True  = sink  → 背景
        self.mask[pr_2d & ~segments] = GC_PR_FGD  # False = source → 前景
