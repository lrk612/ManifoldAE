# Diffusion MoE 的核心目标与问题形式化

**我们的目标是让 Diffusion MoE 在给定本征维度 $d$ 的条件下，自主学习数据流形的一组微分同胚局部坐标系，最终构成一个合法的光滑图册（Smooth Atlas）。**

重建误差和生成质量是验证这个目标的指标，但仅凭这两个指标无法证明我们实现了目标。

Circle 的 K1D2 实验可以作为辅助对照，但不属于我们研究的解空间。既然本征维度为 1，就必须在一维局部坐标空间中解决问题。

## 1. 问题定义

假设观测数据位于高维欧氏空间中的一个 $d$ 维光滑流形上

$$
\mathcal M^d\subset\mathbb R^D,\qquad d\ll D
$$

我们已知观测维度 $D$ 和本征维度 $d$，未知流形的拓扑结构、几何结构以及合理的 chart 划分。

希望通过 Diffusion MoE 自主学习一组局部坐标系

$$
\mathcal A=\{(U_k,\phi_k)\}_{k=1}^{K}
$$

其中

- $U_k\subseteq\mathcal M$ 是第 $k$ 个专家负责的局部流形区域。
- $\phi_k:U_k\rightarrow V_k\subseteq\mathbb R^d$ 是专家编码器。
- $\psi_k:V_k\rightarrow U_k$ 是专家解码器。
- $g:\mathcal M\rightarrow\Delta^{K-1}$ 是学习区域划分的门控网络。

这组模型需要同时满足下面几个性质。

## 2. 我们希望满足的数学性质

### 性质一：完整覆盖（Coverage）

所有专家负责的区域应当覆盖整个数据流形。

$$
\boxed{\bigcup_{k=1}^{K}U_k=\mathcal M}
$$

其中每个 $U_k$ 应是流形上的相对开集，且我们希望它是连通的。

任何一个数据点都至少存在一个能够正确描述它的专家。

### 性质二：局部全局单射（Injectivity）

这是我们所说的**无重叠、无折叠**。

对于任意专家 $k$，要求

$$
\boxed{
\forall x_i,x_j\in U_k,\quad
x_i\neq x_j
\Rightarrow
\phi_k(x_i)\neq\phi_k(x_j)
}
$$

即同一个专家负责的区域内，任意两个不同的流形点，都不能映射到相同的低维坐标。

以一维流形上的局部编码为例。

| 正确 | 错误 |
|---|---|
| $x_1\rightarrow 0.1$ | $x_1\rightarrow 0.1$ |
| $x_2\rightarrow 0.2$ | $x_2\rightarrow 0.3$ |
| $x_3\rightarrow 0.3$ | $x_3\rightarrow 0.4$ |
| $x_4\rightarrow 0.4$ | $x_4\rightarrow 0.3$ |
| $x_5\rightarrow 0.5$ | $x_5\rightarrow 0.1$ |

右边的情况即使平均重建误差很小，也不符合我们的要求。

这正是我们在 Torus、Möbius 和 Klein 上发现的问题。

### 性质三：局部微分非退化（Non-degeneracy）

这是我们所说的**无撕裂、无局部坍缩**。

我们希望编码器和解码器均连续可微，并且编码器在流形切空间上的 Jacobian 始终满秩。

$$
\boxed{
\mathrm{rank}\left(
\left.D\phi_k(x)\right|_{T_x\mathcal M}
\right)=d
}
$$

注意，我们关心的是 Jacobian 在流形切空间上的作用。

假设

$$
B_x\in\mathbb R^{D\times d}
$$

是点 $x$ 处切空间的一组标准正交基，那么

$$
J_k^{\mathcal M}(x)
= D\phi_k(x)B_x
\in\mathbb R^{d\times d}
$$

我们要求

$$
\boxed{
\sigma_{\min}(J_k^{\mathcal M}(x))>0
}
$$

进一步，如果希望坐标系数值稳定，可以要求

$$
0<c\leq
\sigma_i(J_k^{\mathcal M}(x))
\leq C<\infty
$$

避免流形在编码过程中被过度压缩或拉伸。

对不同本征维度而言，可以直观理解为

| 本征维度 | 几何要求 |
|---|---|
| $d=1$ | 沿流形方向的编码导数不为零，在连通弧上保持单调 |
| $d=2$ | 局部面积不坍缩，在一致定向下 Jacobian 行列式不发生符号翻转 |
| $d=3$ | 局部体积不坍缩，不发生局部翻转 |
| 一般 $d$ | 切空间上的所有奇异值均远离零 |

**性质二和性质三需要同时满足。**

Jacobian 处处满秩只能保证局部可逆，仍然可能出现两个距离较远的区域映射到同一位置。

### 性质四：微分同胚（Diffeomorphism）

综合前面的要求，我们最终希望每个专家满足

$$
\boxed{
\phi_k:U_k
\xrightarrow{\;\cong\;}
V_k\subseteq\mathbb R^d
}
$$

且

$$
\psi_k=\phi_k^{-1}
$$

即

$$
\begin{aligned}
\psi_k(\phi_k(x))&=x,
&\forall x\in U_k\\
\phi_k(\psi_k(z))&=z,
&\forall z\in V_k
\end{aligned}
$$

其中 $\phi_k,\psi_k$ 均光滑，至少要求 $C^1$。

#### 进一步明确我们的目标

普通 chart 的定义允许 $V_k$ 是 $\mathbb R^d$ 的任意开子集，而开子集内部依然可能存在拓扑孔洞。

例如，一个二维圆环区域本身就是 $\mathbb R^2$ 的开子集，但它仍然包含不可收缩的环。

考虑到我们对 Torus、Klein 专家区域内部包含环的担忧，我们真正希望的是更强的条件

$$
\boxed{
U_k\cong B^d
}
$$

其中 $B^d$ 是 $d$ 维开球，与 $\mathbb R^d$ 微分同胚。

这意味着

- 一维专家负责的区域应当近似一条开弧。
- 二维专家负责的区域应当近似一个没有孔洞的圆盘。
- 三维专家负责的区域应当近似一个没有内部空腔的球体。

对于带边界流形，例如 Möbius 带，则在边界位置允许使用半球形的局部坐标域。

**我们希望每个专家负责的区域具有平凡的局部拓扑结构。**

### 性质五：Chart 之间的光滑兼容性（Compatibility）

这里需要区分两种重叠。

| 重叠类型 | 是否允许 |
|---|---|
| 同一专家内部，两个不同的流形点映射到相同的低维坐标 | ❌ 禁止 |
| 不同专家在原始流形上共同覆盖一部分区域 | ✅ 需要 |
| 不同专家的低维坐标数值范围相同 | ✅ 允许 |

对于两个相邻专家 $i,j$，定义重叠区域

$$
U_{ij}=U_i\cap U_j\neq\varnothing
$$

同一个点 $x\in U_{ij}$，可以有两套不同的局部坐标

$$
z_i=\phi_i(x),\qquad z_j=\phi_j(x)
$$

它们之间应当存在光滑可逆的坐标变换，即过渡映射（Transition Map）。

$$
\boxed{
\tau_{ji}
=
\phi_j\circ\phi_i^{-1}
}
$$

满足

$$
z_j=\tau_{ji}(z_i)
$$

以及

$$
\tau_{ij}=\tau_{ji}^{-1}
$$

对于三个专家共同覆盖的区域，还应满足坐标变换的复合一致性

$$
\tau_{ki}=\tau_{kj}\circ\tau_{ji}
$$

这才构成一个相互兼容的 Atlas。

### 性质六：专家切换时的连续性（Seam Continuity）

在重叠区域内，不同专家虽然可以拥有完全不同的低维坐标，但解码回原始空间时，必须描述同一个流形点。

#### 零阶连续性 $C^0$

$$
\boxed{
\psi_i(\phi_i(x))
=
\psi_j(\phi_j(x))
=x
}
$$

保证切换专家时位置不会发生跳变。

#### 一阶连续性 $C^1$

$$
\boxed{
D\psi_i(z_i)
=
D\psi_j(z_j)D\tau_{ji}(z_i)
}
$$

保证经过坐标变换后，两位专家对局部切向量的描述一致。

这对我们后续做动力学预测非常重要。

假设真实系统满足

$$
\dot x=f(x)
$$

那么在不同局部坐标系中，

$$
\dot z_i=D\phi_i(x)f(x)
$$

$$
\dot z_j=D\phi_j(x)f(x)
$$

当动力学轨迹从专家 $i$ 切换到专家 $j$ 时，需要满足

$$
\boxed{
\dot z_j=D\tau_{ji}(z_i)\dot z_i
}
$$

即位置和速度都能够自然地衔接。

数学上，如果各专家已经是精确的微分同胚，这些兼容关系会自然成立。但对于有限精度的神经网络，我们需要单独检验它们。

## 3. 对应到我们目前的 Diffusion MoE

我们的网络实际上有两层编码和解码。

$$
x
\xrightarrow{E}
h
\xrightarrow{E_k}
z_k
\xrightarrow{D_k}
\hat h_k
\xrightarrow{D}
\hat x_k
$$

其中

$$
x\in\mathbb R^D,\quad
h\in\mathbb R^{64},\quad
z_k\in\mathbb R^d
$$

因此，在固定的干净数据重建条件下，我们真正需要约束的 chart 映射是

$$
\boxed{
\phi_k(x)=E_k(E(x))
}
$$

以及

$$
\boxed{
\psi_k(z)=D(D_k(z))
}
$$

这里省略了固定的扩散时间条件。按照当前代码，实际评估使用 $t=0.99$ 和输入 $0.99x$。

这意味着

- Phase 1 全局编码器需要保留流形上的可区分性。
- Gate 需要学习拓扑结构合适的局部区域。
- 专家编码器需要学习该区域内的微分同胚。
- 专家解码器需要学习对应的逆映射。
- 相邻专家需要存在有效的重叠和一致的解码。
- Soft 混合以及扩散采样过程需要保持这种几何一致性。

还有一点非常重要，Softmax 的输出几乎处处大于零，因此不能直接定义

$$
U_k=\{x:g_k(x)>0\}
$$

否则所有专家都需要覆盖整个流形。

我们需要区分 Gate 的实际分配区域 $A_k$ 和专家能够正确表示的有效区域 $U_k$。

$$
A_k=\{x:g_k(x)=\max_j g_j(x)\}
$$

理想情况下要求

$$
\boxed{
\overline{A_k}\subset U_k
}
$$

即每个专家的有效区域应当向自己的路由边界之外适当延伸，使相邻专家具有真正的几何重叠。

## 4. 我们现在距离这个目标还有多远？

| 数学性质 | 当前 v7 是否显式保证 |
|---|---|
| 专家潜在维度等于本征维度 | ✅ 架构保证 |
| 路由分配覆盖整个流形 | ✅ Top1 保证 |
| 有效 chart 覆盖整个流形 | ❌ |
| 每个专家区域连通 | ❌ |
| 每个专家区域拓扑平凡 | ❌ |
| 专家内部编码单射 | ❌ |
| 切空间 Jacobian 满秩 | ❌ |
| 编码器和解码器互逆 | ⚠️ 间接优化 |
| 相邻专家具有有效重叠 | ❌ |
| 切换位置连续 | ❌ |
| 切换切向量一致 | ❌ |
| 光滑可逆的坐标过渡 | ❌ |

另外，当前使用的 ReLU 网络是分段线性的，本身也没有提供严格的全局光滑性保证。有限训练样本上的低损失同样无法证明整个连续流形上的微分同胚。

## 5. 核心科学问题正式定义

> 给定仅能观测到的高维数据样本及其本征维度，如何利用扩散模型学习数据分布及其局部几何结构，并通过混合专家机制，自适应地发现一组拓扑平凡、内部可逆、相互光滑兼容的低维局部坐标系，从而实现复杂流形的无撕裂、无折叠表示，并支持生成与动力学建模？

用一个数学表达概括我们的最终目标就是

$$
\boxed{
\begin{gathered}
\mathcal M=\bigcup_{k=1}^{K}U_k\\[4pt]
\phi_k:U_k\xrightarrow{\mathrm{diffeo}}B^d\\[4pt]
\psi_k=\phi_k^{-1}\\[4pt]
\tau_{ji}=\phi_j\circ\psi_i
\quad\text{is a diffeomorphism}\\[4pt]
\overline{A_k}\subset U_k
\end{gathered}
}
$$

其中每个专家的连续潜在维度始终严格等于 $d$。

接下来应该进一步转向研究，如何通过几何与拓扑的归纳偏置，让上述数学性质成为模型学习过程中的显式目标，甚至尽可能通过模型设计获得理论保证。
