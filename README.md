# GrabCut 交互式前景提取

> 复现论文：**GrabCut: Interactive Foreground Extraction using Iterated Graph Cuts**
> Carsten Rother, Vladimir Kolmogorov, Andrew Blake — SIGGRAPH 2004
> [论文链接](https://pub.ista.ac.at/~vnk/papers/grabcut_siggraph04.pdf)

---

## 项目结构

```
gb1/
├── gmm.py                  # K 分量全协方差高斯混合模型（论文 Eq. 9-10）
├── grabcut.py              # GrabCut 核心算法（论文 Section 2-3）
├── border_matting.py       # 边界抠图（论文 Section 4）
├── main.py                 # 交互式演示程序（OpenCV 界面）
├── demo.py                 # 批量测试与可视化脚本
├── test_grabcut.py         # 核心算法单元测试
├── test_border_matting.py  # 边界抠图测试
└── requirements.txt        # Python 依赖
```

---

## 环境配置

**Python 版本要求：** 3.8+

```bash
pip install -r requirements.txt
```

依赖包：

| 包 | 用途 |
|---|---|
| `numpy` | 数值计算 |
| `opencv-python` | 图像读写、显示、形态学操作 |
| `scikit-learn` | K-means 初始化 GMM |
| `PyMaxflow` | Boykov-Kolmogorov 最大流算法（图割） |

---

## 快速开始

### 交互式分割

```bash
python main.py photo.jpg
```

**操作说明：**

| 操作 | 功能 |
|---|---|
| 左键拖拽 | 绘制矩形，框选包含前景的区域 |
| **N** / Enter | 运行 GrabCut（首次：5 次迭代；后续：1 次追加） |
| 左键涂抹 | 标记确定前景（白色笔迹） |
| 右键涂抹 | 标记确定背景（蓝色笔迹） |
| **M** | 执行边界抠图（Border Matting），生成软 alpha 透明度 |
| **S** | 保存硬分割结果（黑底/白底/掩码） |
| **R** | 重置，重新框选 |
| ESC | 退出 |

### 运行测试

```bash
# 核心算法测试（GMM、图割、完整流程）
python -X utf8 test_grabcut.py

# 边界抠图测试（合成图像验证 + Lena 真实图像）
python -X utf8 test_border_matting.py

# 综合演示（能量曲线、GMM 分布、迭代过程可视化）
python -X utf8 demo.py
```

---

## 算法原理

### 1. GrabCut 分割（论文 Section 2–3）

GrabCut 在 Graph Cut 基础上引入 GMM 颜色模型，通过以下三步迭代最小化 Gibbs 能量：

$$E(\alpha, k, \theta, z) = U(\alpha, k, \theta, z) + V(\alpha, z)$$

**Step 1 — GMM 分量分配：**
$$k_n := \arg\min_k\; D(\alpha_n, k, \theta, z_n)$$

**Step 2 — GMM 参数学习（MLE）：**
$$\theta := \arg\min_\theta\; U(\alpha, k, \theta, z)$$

**Step 3 — 图割优化标签（max-flow/min-cut）：**
$$\hat{\alpha} := \arg\min_\alpha\; E(\alpha, k, \theta, z)$$

**能量各项：**

- **一元项（数据代价）**（Eq. 9）：前景/背景 GMM 的负对数似然

$$D(\alpha, k, \theta, z) = -\log\pi_k + \tfrac{1}{2}\log|\Sigma_k| + \tfrac{1}{2}(z-\mu_k)^\top\Sigma_k^{-1}(z-\mu_k)$$

- **成对项（平滑约束）**（Eq. 11）：惩罚相邻像素的不一致，近似颜色差异大的边界

$$V(m, n) = \frac{\gamma}{\text{dist}(m,n)} \cdot \exp\!\left(-\beta\|z_m - z_n\|^2\right) \cdot [\alpha_m \neq \alpha_n]$$

  其中 $\beta = \bigl(2\mathbb{E}[\|z_m - z_n\|^2]\bigr)^{-1}$（Eq. 5）

- **用户硬约束**：确定前景/背景区域通过权重 $\lambda = 9\gamma$ 强制固定

**关键超参数：**

| 参数 | 值 | 含义 |
|---|---|---|
| K | 5 | GMM 分量数 |
| γ | 50 | 平滑项系数 |
| λ | 450 | 硬约束边权重（= 9γ） |

### 2. 边界抠图（论文 Section 4）

在硬分割边界附近计算软 alpha 透明度，消除锯齿。

**流程：**

1. 提取前景轮廓 C，建立 TU 窄带（±6 像素）
2. 为每个 TU 像素计算轮廓参数 $t(n)$（最近轮廓点）和有符号距离 $r(n)$
3. 在每个轮廓点 $t$ 的 $41\times41$ 邻域内估计前/背景高斯参数 $\mu_t^{(0/1)},\Sigma_t^{(0/1)}$
4. 用动态规划最小化能量（Eq. 12–13），求每个轮廓点的最优 $(\Delta_t, \sigma_t)$：

$$\tilde{E} = \sum_{n \in T_U} \tilde{D}_n(\alpha_n) + \sum_t \bigl[\lambda_1(\Delta_t - \Delta_{t+1})^2 + \lambda_2(\sigma_t - \sigma_{t+1})^2\bigr]$$

5. 用软阶跃函数赋值：$\alpha_n = g(r_n;\,\Delta_{t(n)}, \sigma_{t(n)}) = \dfrac{1}{1 + e^{-(r_n - \Delta)/\sigma}}$

**关键超参数：**

| 参数 | 值 | 含义 |
|---|---|---|
| w | 6 | 窄带半宽（像素） |
| L | 41 | 局部颜色估计窗口边长 |
| N_Δ | 30 | Δ 离散化级数 |
| N_σ | 10 | σ 离散化级数 |
| λ₁ | 50 | Δ 平滑系数 |
| λ₂ | 1000 | σ 平滑系数 |

---

## 输出文件

### 按 S 保存（硬分割）

| 文件名 | 内容 |
|---|---|
| `grabcut_result_black.png` | 前景保留，背景置黑 |
| `grabcut_result_white.png` | 前景保留，背景置白 |
| `grabcut_mask.png` | 二值掩码（前景白，背景黑） |

### 按 M 保存（边界抠图）

| 文件名 | 内容 |
|---|---|
| `grabcut_alpha.png` | 软 alpha 图（灰度，轮廓处有渐变） |
| `grabcut_matted_black.png` | Alpha 合成结果（黑色背景） |
| `grabcut_matted_white.png` | Alpha 合成结果（白色背景） |

---

## 复现完整性说明

| 论文章节 | 内容 | 状态 |
|---|---|---|
| Section 2 Eq. 1–5 | Gibbs 能量函数，β 参数 | ✅ 完整 |
| Section 3 Eq. 6–11 | GrabCut 三步迭代，K=5 GMM，γ/λ | ✅ 完整 |
| Section 3.1 | 矩形框初始化 | ✅ 完整 |
| Section 3.2 | 用户涂抹交互 | ✅ 完整 |
| Section 4 Eq. 12–15 | 边界抠图 DP，α 估计 | ✅ 完整 |


---

## 代码模块说明

### `gmm.py` — 高斯混合模型

```python
gmm = GMM(K=5)
gmm.initialize(pixels)          # K-means 初始化
comp = gmm.assign_components(pixels)  # Step 1：分量分配
gmm.update(pixels, comp)        # Step 2：MLE 参数更新
cost = gmm.compute_unary_cost(pixels) # Step 3：数据代价
```

### `grabcut.py` — 核心算法

```python
gc = GrabCut()
gc.initialize(img, rect)        # 矩形框初始化
gc.iterate(5)                   # 完整迭代（Steps 1-3）
gc.refine()                     # 仅执行 Step 3（涂抹后调用）

fg_mask = gc.get_foreground_mask()   # bool 掩码
result  = gc.get_result()            # 黑底合成图

# 边界抠图
alpha, matted = gc.get_matted_result(bg_color=(255,255,255))
```

### `border_matting.py` — 边界抠图

```python
from border_matting import border_matting, apply_alpha_composite

alpha  = border_matting(img, fg_mask)          # (H,W) float64
result = apply_alpha_composite(img, alpha, bg_color=(0,0,0))
```

---


