"""
gmm.py — K 分量全协方差高斯混合模型
对应论文 Eq. 9-10（Rother et al., 2004）
"""

import numpy as np
from sklearn.cluster import KMeans


class GMM:
    """
    K 分量全协方差高斯混合模型（GMM）。
    GrabCut 中用于分别对前景和背景的颜色分布建模。

    参数：
        K : int  组件数量（论文中默认 K=5）
    """

    def __init__(self, K: int = 5):
        self.K = K

        # π(k)：混合权重，shape (K,)
        self.weights = np.zeros(K)
        # μ(k)：各分量均值，shape (K, 3)
        self.means = np.zeros((K, 3))
        # Σ(k)：协方差矩阵，shape (K, 3, 3)
        self.covs = np.zeros((K, 3, 3))

        # 缓存逆协方差矩阵与 log|Σ|，避免重复计算
        self._inv_covs = np.zeros((K, 3, 3))
        self._log_det_covs = np.zeros(K)
        self._valid = np.zeros(K, dtype=bool)   # 第 k 个分量是否有效

    # ------------------------------------------------------------------ #
    #   公共接口                                                           #
    # ------------------------------------------------------------------ #

    def initialize(self, pixels: np.ndarray) -> None:
        """
        用 K-means 聚类对 GMM 做初始化（GrabCut 启动时调用一次）。

        参数：
            pixels : (N, 3) float64，RGB 像素值
        """
        if len(pixels) == 0:
            return

        n_clusters = min(self.K, len(pixels))
        if n_clusters < 2:
            labels = np.zeros(len(pixels), dtype=int)
        else:
            km = KMeans(n_clusters=n_clusters, n_init=3, random_state=42)
            labels = km.fit_predict(pixels)

        self._fit(pixels, labels)

    def assign_components(self, pixels: np.ndarray) -> np.ndarray:
        """
        GrabCut Step 1：将每个像素分配给最优分量。

            kn := argmin_k  D(αn, k, θ, zn)      （论文 Fig. 3）

        返回：
            (N,) int，每个像素对应的分量索引 ∈ [0, K)
        """
        D = self._eval_D(pixels)     # (N, K)
        return D.argmin(axis=1)

    def update(self, pixels: np.ndarray, labels: np.ndarray) -> None:
        """
        GrabCut Step 2：由带标签的像素重新估计高斯参数。

        参数：
            pixels : (N, 3) float64
            labels : (N,)  int，分量索引 ∈ [0, K)
        """
        if len(pixels) == 0:
            return
        self._fit(pixels, labels)

    def compute_unary_cost(self, pixels: np.ndarray) -> np.ndarray:
        """
        计算 GrabCut Step 3 中的一元数据项：

            min_k  D(α, k, θ, z)

        其中（论文 Eq. 9，省略常数 (2π)^{3/2}）：
            D(α, k, θ, z) = −log π_k
                             + ½ log|Σ_k|
                             + ½ (z−μ_k)ᵀ Σ_k⁻¹ (z−μ_k)

        返回：
            (N,) float64，非负代价值
        """
        D = self._eval_D(pixels)    # (N, K)
        return D.min(axis=1)

    # ------------------------------------------------------------------ #
    #   私有辅助方法                                                       #
    # ------------------------------------------------------------------ #

    def _eval_D(self, pixels: np.ndarray) -> np.ndarray:
        """
        对每个像素和每个分量计算 D(k, z)，返回 (N, K) 数组。
        无效分量（weight=0 或协方差奇异）填 1e10。
        """
        N = len(pixels)
        D = np.full((N, self.K), 1e10, dtype=np.float64)

        for k in range(self.K):
            if not self._valid[k]:
                continue
            diff = pixels - self.means[k]                     # (N, 3)
            # Mahalanobis 距离：(z-μ)ᵀ Σ⁻¹ (z-μ)
            maha = (diff @ self._inv_covs[k] * diff).sum(axis=1)  # (N,)
            D[:, k] = (
                -np.log(self.weights[k])
                + 0.5 * self._log_det_covs[k]
                + 0.5 * maha
            )
        return D

    def _fit(self, pixels: np.ndarray, labels: np.ndarray) -> None:
        """
        按分量标签对像素做极大似然估计（MLE）。
        包含正则化以确保协方差矩阵正定。
        """
        N = len(pixels)
        self.weights[:] = 0.0
        self._valid[:] = False

        for k in range(self.K):
            mask = (labels == k)
            pk = pixels[mask]
            nk = len(pk)
            if nk == 0:
                continue

            self.weights[k] = nk / N
            self.means[k] = pk.mean(axis=0)

            if nk >= 2:
                diff = pk - self.means[k]
                cov = (diff.T @ diff) / nk        # MLE 协方差
            else:
                cov = np.eye(3) * 0.01

            # 正则化：确保正定
            cov += np.eye(3) * 1e-6
            while np.linalg.det(cov) <= 0:
                cov += np.eye(3) * 1e-4

            self.covs[k] = cov
            self._log_det_covs[k] = np.log(np.linalg.det(cov))
            self._inv_covs[k] = np.linalg.inv(cov)
            self._valid[k] = True
