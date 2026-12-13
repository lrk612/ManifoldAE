# 图册学习实验

对应 [FORMULATION.md](../../FORMULATION.md)。每个专家的输出坐标维度固定为 $d$。训练使用观测样本和给定的 $d$，不读取流形参数、真实投影、动力学方程或人工划分的 chart 标签。解析坐标仅用于独立评测。

![Torus 和 Klein 的路由、二维坐标及切换处解码间隙](results/charts.png)

每个系统的上行为 v7，下行为近邻图引导加往返微调（`cvel`）。左列在参数矩形里显示路由，周期边要按流形的拼接规则理解。中列按专家分别平移和等比缩放二维坐标，颜色与左列对应。右列在路由边界的同一点比较两个专家的解码，四行共用对数色标。Torus 上 v7 的两个环形坐标域在新模型中被分成八个盘状区域。

## 训练

1. 从 v7 的 Phase 1 开始。使用相同的 64 维隐藏层和 query-key 门控。解析流形实验将骨干和专家的 ReLU 模块分别换成 $\beta=18$ 和 $6$ 的 Softplus。
2. 在观测上建对称 40 近邻图，边长为欧氏距离。用图最短路做最远点采样，再做五次中心更新。设 $D_{ik}$ 是点 $i$ 到中心 $k$ 的图距离，$r_i=\min_k D_{ik}$，$\delta_{ik}=(D_{ik}-r_i)/Q_{0.9}(r)$。门控交叉熵的目标正比于 $\exp(-12\delta_{ik})$。每个专家独立重建时的权重为 $\min(1,\max(0,2-6\delta_{ik}))$。这样相邻专家都收到边界附近的监督。推理时仅使用网络。
3. 固定共享编码器，训练门控、专家和共享解码器 6,000 步。同时优化逐专家重建、Soft 重建、局部割线、隐藏层重建与去噪蒸馏。可选的局部多维尺度分析（MDS）用子图最短路初始化坐标方向，对齐损失的权重从 0.05 在前半程内衰减到零。
4. 解冻整个模型，再优化 6,000 步。每批几何样本一半来自边界附近。对局部坐标加长度 0.008 的随机扰动，经过 $i\to j\to i$ 的坐标变换，匹配往返前后的位置和位移。另约束同点的两次解码、重建残差的局部割线、门控分布和扩散 v 损失。独立均匀采样去噪目标可避免把边界的过采样带入生成分布。
5. 冻结图册，用带噪输入训练 5,000 步校准网络。只在编码器输出加 $(0.99-t)A(x_t,t)$。在 $t=0.99$ 校正严格为零，训练后逐元素检查干净编码。监督取训练集经验分布在高斯扰动下的条件均值，采样时无需访问训练集。每张 chart 内计算训练观测的第 $d$ 个主成分标准差，记跨专家中位数为 $s$。将 MoE 的开始时刻设为 $\max(t_{\rm global},1/(1+s))$。该规则让噪声与信号之比降到局部尺度后再启用专家。

自适应选 $K$ 时依次检查 $2d,4d,8d$。在每个扩展区域内用局部 MDS 拟合图距离，允许一个整体比例。取最差区域的相对距离残差不超过 0.10 的第一档。0.10 是实验阈值。若都失败则报告失败。

## 解析流形

Hard 只解码 Top1 专家。[Soft](results/output_mix.csv) 在观测空间加权各自的解码结果。表中 `output` 和 `blend` 均指这种混合。`feature` 对照先在隐藏空间混合，再解码一次。比较混合方式时固定所有网络权重、切换时刻和初始噪声。

区分两种训练条件。图册的 `matched` 系列在训练、校准和推理时均先独立解码。其余图册训练对照在逐专家损失之外使用特征混合辅助项。两组标为 Soft 的评测都采用逐专家解码。v7 基线保持门控加权的逐专家损失。

固定 $K=4d$ 的实验使用 seed 1，无 MDS 对齐。v7 使用 $K=2d$。下表均按 v7 → 图册模型排列。图册模型生成列包含带噪校准及局部切换时刻。

| 系统 | Hard NRMSE | 接缝中位数 | 一阶跳变中位数 | Soft W1 | Hard W1 |
|---|---:|---:|---:|---:|---:|
| Circle | 0.01610 → 0.00043 | 0.02364 → 0.00013 | 0.4295 → 0.0032 | 0.0617 → 0.0222 | 0.0617 → 0.0222 |
| Sphere | 0.01803 → 0.00147 | 0.02580 → 0.00102 | 0.3396 → 0.0136 | 0.0539 → 0.0453 | 0.0542 → 0.0453 |
| Torus | 0.02415 → 0.00170 | 0.08137 → 0.00169 | 0.4722 → 0.0233 | 0.0800 → 0.0599 | 0.0802 → 0.0606 |
| Möbius | 0.01552 → 0.00126 | 0.02913 → 0.00075 | 0.2607 → 0.0122 | 0.0615 → 0.0533 | 0.0615 → 0.0534 |
| Klein | 0.03085 → 0.00218 | 0.05379 → 0.00141 | 0.4907 → 0.0257 | 0.0642 → 0.0459 | 0.0649 → 0.0478 |

- 重建使用独立的 65,536 个网格点，输入 $0.99x$，时间为 0.99。NRMSE 按点云中心化后的均方根半径归一化。接缝在异标签边上二分定位，报告同一输入的两个 64 维解码之差的范数。记 $R_i=\psi_i\circ\phi_i$，一阶跳变为 $\|(DR_i-DR_j)B_x\|_F/\sqrt d$。统计按检测到的交点计数。生成使用相同的 5,000 个初始噪声、100 步 Euler 和原生坐标 W1。
- 分别检查 Top1 区域 $A_k$ 和 logit 落后最大值小于 0.5 的候选 $U_k$。在 256 网格上裁剪单形后，检查连通性、边界、欧拉示性数、顶点邻域、方向翻折与边界自交。两种区域各自通过的专家数均为 v7 的 8/13 和图册模型的 36/36。分母为有非空区域的专家数。新模型在切换点及半径 0.5%、1%、2% 的邻域探针上，两位专家重建误差都小于 5% 半径。
- 每张候选图内另取 128 网格的所有不同点对，计算 $\rho=\max \|\Delta(R_k(x)-x)\|/\|\Delta x\|$。若两点编码相同，其解码也相同，故 $\rho<1$ 可排除这些点对的坐标碰撞。五组最大值为 0.0868。四组曲面共观测到 63 个三图重叠网格点，检查六种顺序后，直接过渡和经第三张图过渡的归一化解码差最大为 0.00443。未观测到三图交集的位置不计分。
- 在候选区域对切向最小奇异值做区间估计，五组在阈值 0.05 下均无未决单元。Circle 的每个区域是一条单调弧。四组曲面进一步按参数单元对检查潜在像分离或局部割线非退化，末层未决对均为零。区间程序采用 float64 和理想 Softplus，没有定向舍入。网格拓扑、数值区间与有限样本的误差都不足以证明网络在连续域上严格满足全部微分同胚条件。

### 连续区域的数值检查

网格上形似圆盘的区域仍可能在单元内部出现孔洞。把专家 $k$ 的候选区域写成一组不等式 $f_j(x)=\ell_k(x)-\ell_j(x)+m>0$，其中 $\ell$ 是门控 logit，$m=0.5$。对 Top1 区域检查 $m=0$ 的闭不等式。依次检查以下性质。

1. [区域形状](results/radial.csv)。在训练完成后，用线性规划为每张图找一个内部点。在所有可能出现有效零点的参数单元上，要求各活跃 $f_j$ 朝向内部点的方向导数都有严格正的下界。一条从内部点发出的射线只能离开一次，不能再次进入。周期曲面要排除区域触及选取的展开切缝，球面用大圆弧并排除对跖点。找不到内部点或细分未结束时无法判断。
2. [单射](results/pairs.csv)。对每位专家，先用低维像的投影区间排除不相交单元。对距离很近的两点，沿坐标单调路径积分方向导数。若可能的平均导数矩阵均可逆，两个不同点的坐标就不能相同。球面采用六个立方体面径向投影的参数化，跨面路径需展开。只递归处理未决单元对。
3. [近似逆](results/inverse.csv)。通过完整的编码器、单专家和解码器传播带余项的仿射近似。在同一组位移变量下计算重建减原输入，保留沿切向的一阶抵消。区间上界达到 0.05 半径时继续细分。这项检查只限制干净输入重建，不能推出任意潜变量上的严格互逆。
4. [物理边界](results/strip_edge.csv)。Möbius 带的物理边缘是一条闭曲线，在固定横坐标的情况下走两圈才能遍历。统计每个区域与该闭曲线相交的连通段数。内部区域为零段，半盘候选只允许一段。即使整张图可缩，与两段分离的物理边相交仍然不符合单个半盘的要求。

### 消融和多初始化

- 保持 $K=4d$ 和 6,000 步不变，仅将图最短路换为观测欧氏距离，Torus 和 Klein 的 Hard NRMSE 从 0.00421、0.00537 增至 0.02432、0.05891。96 网格中同专家的非相邻单形重叠对数从 0、0 增至 814、8,781。仅将 v7 扩为 $4d$ 个专家并训练 20,000 步，Torus 的三个活跃区域均未通过盘状检查。
- 几何改善不会自动改善生成。特征混合对照中，Torus 的 W1 在图册微调后为 0.1212，校准后为 0.0807，按局部尺度切换并重新训练校准网络后为 0.0603。自适应 K 的 Circle 上，仅把去噪目标从边界偏置抽样改为独立均匀抽样，特征混合 W1 从 0.2923 降至 0.0265。
- 下表固定同一批训练数据、同一份 Phase 1 及采样初始噪声，改变图中心和后续训练种子 1、2、3。每个单元格为三次的最小值到最大值。自适应 K、MDS 对齐和独立去噪抽样组合在 256 网格的两个域上各通过 78/78 张图。接缝用 128 网格，全部通过双侧邻域检查。无对齐且去噪抽样偏向边界的对照通过 76/78，种子 2 的 Möbius、Klein 各失败一张。

| 系统 | K × d | Hard NRMSE | 接缝中位数 | 一阶跳变中位数 |
|---|---:|---:|---:|---:|
| Circle | 2 × 1 | 0.00043–0.00080 | 0.00017–0.00022 | 0.0028–0.0056 |
| Sphere | 4 × 2 | 0.00179–0.00196 | 0.00124–0.00138 | 0.0144–0.0169 |
| Torus | 8 × 2 | 0.00188–0.00193 | 0.00193–0.00208 | 0.0231–0.0243 |
| Möbius | 4 × 2 | 0.00146–0.00148 | 0.00074–0.00094 | 0.0086–0.0122 |
| Klein | 8 × 2 | 0.00227–0.00239 | 0.00146–0.00168 | 0.0268–0.0272 |

每个种子分别训练校准网络。三次初始化的 Soft 和 Hard 生成距离均低于相应的固定 v7 参考值。这里比较的是同一批采样噪声下的数值，独立的 Phase 1 训练和采样方差尚未计入。

| 系统 | Soft W1 范围 | Hard W1 范围 |
|---|---:|---:|
| Circle | 0.02379–0.02672 | 0.02392–0.02687 |
| Sphere | 0.04537–0.04678 | 0.04552–0.04677 |
| Torus | 0.05956–0.06314 | 0.06065–0.06589 |
| Möbius | 0.05394–0.05528 | 0.05382–0.05511 |
| Klein | 0.04528–0.04641 | 0.04689–0.04783 |

### 分离坐标对齐与去噪抽样的影响

全部使用自动选 K，固定数据、Phase 1 和每个种子内的其余随机输入。以下使用校准前权重，切换时间均取全局值。最大单点误差取 15 个模型的最坏值，按各自点云均方根半径归一化。

| 局部 MDS 对齐 | 去噪独立抽样 | 通过的 A / U 各自数量 | Hard 最大单点误差 | Circle 的特征混合 W1 范围 |
|---|---|---:|---:|---:|
| 关 | 关 | 76/78 | 0.72785 | 0.2923–0.3141 |
| 关 | 开 | 76/78 | 0.67686 | 0.0265–0.0312 |
| 开 | 关 | 78/78 | 0.00998 | 0.2780–0.3095 |
| 开 | 开 | 78/78 | 0.00993 | 0.0277–0.0295 |

种子 2 中，无对齐的两行都在 Möbius 和 Klein 上出现折叠。开启对齐后两种去噪抽样均通过。去噪独立抽样则明显降低了 Circle 的生成距离。只有一个种子触发折叠，现阶段只能说明这次失败的机制。

### 物理边界与半盘

![同一条 Möbius 边界上每位专家覆盖的弧段](results/strip.png)

左列把 Möbius 带展开，左右两端反向粘合。右列沿唯一的物理边界走一圈，先经过上边，再经过下边。每行一位专家，深色表示 Top1，浅色表示扩展区域。横轴起点和终点相接。

只看网格时，K4 的三次初始化全部通过。但每张图都从带的一侧横跨到另一侧，12 张图各自包含两段分离的物理边界。K8 的固定配置也有 5/8 张图出现这一问题。两个区域即使都是可缩的，所含物理边界的分量数仍可能不同。

训练时只根据观测估计边界。用 40 近邻做局部 PCA，把邻居相对中心的位移投影到前 $d$ 个方向，单位化后求均值。均值的模大于 0.55 时标为疑似边界点。若两点在图中至多相隔两跳，且平均方向投回观测空间后内积为正，就连一条边。每个扩展区域内，至少有 $d+1$ 个样本的边界分量至多允许一个。按 $2d,4d,8d,16d$ 的顺序，取同时满足此条件和距离残差阈值的第一档。

- [筛选记录](results/edge_cover.csv)中，数据种子 1 的 Möbius 在 5,000 点中标出 208 点。三个训练种子均选 K16，其余四个系统的 K 和训练过程保持不变。整个选择过程不读取真实边界。
- [独立检查物理边界](results/edge_models.csv)时，K16 的三次初始化共 48 张图，每张图在 A、U 上都只包含一段物理边界。Hard NRMSE 为 0.00096–0.00100，Hard W1 为 0.05178–0.05215。一阶跳变中位数为 0.0146–0.0168，高于 K4。增加专家数有代价。
- 合并其余四个系统的 66 张图后，两类区域各有 114/114 张通过 256 网格检查。15 个模型的[切向奇异值](results/tangent.csv)和近似逆检查没有未决单元，108 张曲面图的径向边界和单射检查没有未决项。这里是固定数据和 Phase 1 的数值证据，仍未证明精确互逆或严格的一阶兼容。

### 统一训练流程与边界漏检

[`train_atlas.py`](train_atlas.py) 将选邻域、选 K、训练、验收和校准放在同一个入口。所有系统使用相同的阈值。边界筛选使用训练点，网格和物理边缘检查只在模型确定后进行。[逐次记录](results/unified.csv)的 `accepted` 仅表示通过训练集检查。

固定数据和 Phase 1，图册种子 8 的五组模型均在首次拟合后通过训练检查。两种区域各有 38/38 张通过网格检验。Möbius 上 Top1 的 16 张图均通过物理边界测试，扩展候选图只通过 15/16。第 14 号图的额外接触区间宽约 0.0217 弧度。此时该点从未路由到第 14 号专家，但已经处于它的有效域候选内。

![Möbius 第 14 号图在另一侧物理边界的短交段](results/edge_zoom.png)

左图展示带的一部分。青色是 Top1，橙色是扩展区。右图沿上边缘放大，纵轴为最强竞争专家的 logit 减去第 14 号专家的 logit。低于 0 才会胜出，低于 0.5 已进入候选域。

针对这次失效，`--fine-boundary` 只在 40 和 120 近邻均识别到至少 $d+1$ 个共同疑似边界点时，再用 20 近邻估计方向，沿 40 近邻图判断连通性。检查范围收窄至逐专家重建权重为 1 的核心区域 $\delta_{ik}\le 1/6$。若核心内已有至少两个分离的边界段，每段至少 $d+1$ 个点，就保留当前数据和 Phase 1，换一次图中心初始化。

这条规则在训练前标记了第 14 号图。种子 1008 的模型在两种区域各通过 16/16。制定规则后另测种子 12 至 15，四次均在首次训练通过，网格和物理边缘各通过 64/64。由于新增四次都没有触发拒绝，这组结果只能检查通过者，无法估计该规则对未知失败的检出率。

### 独立投影与 Phase 1

[配对实验](results/independent.csv)同时改变数据生成种子、64 维投影、Phase 1、图册学习和初始采样噪声。同组内 v7 和图册模型共享完全相同的 Phase 1 权重和初始噪声。数据生成器中固定的参数轨迹不会因为更换投影而变成另一种流形。

Klein 的种子 4 暴露了邻域尺度的问题。仅凭图距离筛选，到 K16 时最差残差仍为 0.103，无法通过 0.10 的阈值。允许选 K32 后，Hard NRMSE 为 0.00757，但最差点误差达到 0.175，网格仅通过 30/32。这个模型不满足整张图都有效的要求。

另测一种多尺度规则。若 40 近邻中有至少 $d+1$ 个疑似边界点，再看这些点在 120 近邻中是否仍表现为单侧。若持续满足条件的点少于 $d+1$，改用 120 近邻生成图距离、选 K 和学习初始坐标，往返微调仍用 40 近邻。这个选择只用训练观测。采样密度不均和真实边界都可能产生单侧邻域，多尺度检验仍然可能误判。

### 用训练样本决定是否接受一次拟合

保持数据、投影、Phase 1 和生成噪声不变。若有专家在 Top1 区域内少于 $d+1$ 个样本，或在候选域内训练点的最大归一化重建误差大于 0.05，或全体训练点对中残差的最大割线比 $\rho\ge 1$，就拒绝这次拟合。随后将图中心和图册训练种子依次增加 1,000，最多尝试三次。接受第一个通过检查的模型。筛选只读取训练观测和网络权重。

在给定一张图和一对点 $x,y$ 时，若 $r=R_k-I$ 满足 $\|r(x)-r(y)\|\le\rho\|x-y\|$，三角不等式给出

$$
(1-\rho)\|x-y\|\le\|R_k(x)-R_k(y)\|\le(1+\rho)\|x-y\|.
$$

若 $\rho<1$，这对点在编码后必须不同。若上述条件对整张图上的所有点对成立，且映射为 $C^1$，沿切向取极限还得到 $DR_k$ 在切空间的最小奇异值至少为 $1-\rho$。由链式法则和瓶颈维度恰为 $d$，编码器限制到切空间后满秩。有限样本的检查只能排除所测点对上的碰撞，也不能判断区域有没有孔洞。

![Klein 数据种子 5 不同邻域和初始化的分区与误差](results/selection.png)

三列的训练观测和投影完全相同。上排显示 Top1 区域，下排在同一网格用对数色标显示单点重建误差。青色线圈出超过 0.05 的区域。白色圆圈标出最差点。每列独立编号。

| Klein | 近邻数 | K | 训练最大割线比 | 256 网格通过数 A / U | Hard NRMSE | 最差点误差 | 双侧通过率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 数据 4，训练 4 | 40 | 32 | 1.302 | 30 / 30 | 0.00757 | 0.17454 | 96.97% |
| 数据 4，训练 4 | 120 | 8 | 0.088 | 8 / 8 | 0.00258 | 0.00961 | 100% |
| 数据 5，训练 5 | 40 | 8 | 0.128 | 8 / 8 | 0.00645 | 0.09489 | 89.84% |
| 数据 5，训练 5 | 120 | 8 | 13.510 | 7 / 7 | 0.04700 | 0.90239 | 94.62% |
| 数据 5，训练 1005 | 120 | 8 | 0.104 | 8 / 8 | 0.00293 | 0.01402 | 100% |
| 数据 6，训练 6 | 120 | 8 | 0.068 | 8 / 8 | 0.00213 | 0.00934 | 100% |
| 数据 7，训练 7 | 40 | 8 | 11.857 | 7 / 7 | 0.02099 | 0.67376 | 98.29% |
| 数据 7，训练 1007 | 40 | 8 | 0.079 | 8 / 8 | 0.00250 | 0.00658 | 100% |

[逐专家训练检查](results/admission.csv)捕获了两处明显失败，也拒绝了无 MDS 对齐的种子 2 中发生折叠的两位专家。数据 5 的 40 近邻模型展示了盲区，训练割线和网格拓扑均通过，但切换附近的重建没有达标。另在每个训练点的 PCA 切空间上用二次函数拟合邻居的法向位移，在切向投影的中点估计观测，检查[间隙中的重建和残差](results/bridges.csv)。这些中点是近似样本。

区间计算讨论的是数学 Softplus。训练实现会在 $\beta x>20$ 时切换到线性段，在切换处存在极小的跳变。独立以 `logaddexp` 计算无截断版本，两种前向都用 float64。15 个模型的 [75,000 个训练输入](results/analytic.csv)没有改变 Top1 选择，候选域内坐标和解码的最大差分别为 $1.39\times10^{-10}$ 和 $1.96\times10^{-10}$。该数值对比不提供浮点运算上的严格光滑性保证。

数据 5 的 40 近邻模型，在 40 近邻内插的 20 万个探针上最大误差为 0.0081。用 120 近邻扩大检查范围，60 万个探针中有 2,391 个超过阈值，最大为 0.0984。训练种子 1005 的模型在同一组探针上最大为 0.0361。探针跨度增加也会增大局部曲面拟合误差，这个检查仍只作为诊断。

### 用中点检查补充训练集验收

固定数据种子 1，换用图册种子 12。Klein 的 8 张图在训练点上全通过，最大重建误差 0.01144，最大残差割线比 0.367。独立网格上有一张图发生翻折，Hard NRMSE 为 0.05296，最差误差 0.89626。98.75% 的网格点仍然可以通过 0.05 阈值。平均误差与通过比例都容易掩盖小区域的错误。

同一批训练点按 40 和 120 近邻分别拟合二次曲面。40 近邻的 20 万个中点中有 386 个超限，最大误差 0.482。120 近邻的 60 万个中点中有 4,712 个超限，最大误差 0.852。其余四个系统在两个尺度都通过，最大误差为 0.01635 以下。估计中点可能偏离真实流形，邻居数和阈值均是实验选择。

`--check-midpoints` 在每次训练点验收后、校准前做两次检查。每个中点检查所有候选专家的重建误差。对原训练点和中点共同激活的专家，再检查这段割线的残差比。任一重建相对误差超过 0.05 或割线比达到 1 就拒绝本次拟合。初始尝试之外最多允许三次重新初始化。

![Klein 训练点距离与两次拟合的 Top1 误差](results/gap_map.png)

左图是到最近训练点的归一化距离，中图和右图共用误差色标。青线圈出首次训练误差超过 0.05 的位置，白圈标记最大误差。[独立网格](results/gap_map.csv)共有 $256^2$ 个点，首个模型的 822 个超限点到训练集的距离中位数为 0.0692，整体为 0.0284。这 822 个点到估计中点的距离中位数为 0.0071。

中点检查拒绝了初始化 12。保持训练数据不变，初始化 1012 通过检查，网格上的超限点降至 0，最大误差从 0.89626 降至 0.01346。这项干预改变了模型选择，未直接修复首个模型的参数。

另固定规则测试初始化 16 至 19。16 在训练点检查时被拒绝，改用 1016，其余三次首次通过。四次被接受的拟合在 A、U 上各通过 32/32 张图，Hard NRMSE 为 0.00232–0.00265，最差候选域误差 0.01830，所有接缝都有双侧覆盖。这四次没有触发额外的中点拒绝，不能据此估计漏检率。

### 独立数据的配对结果

五个系统使用数据种子 4、5，Klein 另测 6、7。每行给出配对中的最小值和最大值，先列 v7，再列图册模型。Circle、Sphere 和 Torus 使用图距离筛选，Möbius 增加边界筛选，Klein 用多尺度筛选。Klein 的 5 和 7 首次失败后按训练指标各重新初始化一次。4、5 参与了筛选策略设计，6、7 在制定规则后测试。

| 系统 | K | Hard NRMSE | Soft NRMSE | Hard W1 | Soft W1 |
|---|---:|---:|---:|---:|---:|
| Circle | 2 | 0.01715–0.02184 → 0.00042–0.00050 | 0.01714–0.02184 → 0.00042–0.00050 | 0.05134–0.05176 → 0.01605–0.02189 | 0.05129–0.05176 → 0.01548–0.02063 |
| Sphere | 4 | 0.02094–0.02531 → 0.00194–0.00202 | 0.02086–0.02526 → 0.00191–0.00199 | 0.06272–0.06540 → 0.03947–0.04242 | 0.06275–0.06545 → 0.03935–0.04228 |
| Torus | 8 | 0.02385–0.05494 → 0.00186–0.00190 | 0.02347–0.05478 → 0.00181–0.00185 | 0.08878–0.10460 → 0.06177–0.06520 | 0.08737–0.10367 → 0.06033–0.06411 |
| Möbius | 16 | 0.01819–0.01984 → 0.00090–0.00099 | 0.01817–0.01974 → 0.00087–0.00096 | 0.06155–0.06327 → 0.04368–0.04596 | 0.06147–0.06326 → 0.04349–0.04575 |
| Klein | 8 | 0.03223–0.03589 → 0.00213–0.00293 | 0.03181–0.03524 → 0.00207–0.00287 | 0.05980–0.08750 → 0.04150–0.04655 | 0.05771–0.08708 → 0.04043–0.04566 |

12 组配对中四项指标均降低。A、U 各通过 92/92 张图的网格检查，32 张 Möbius 图均通过物理边界检查。最差候选域单点误差为 0.01402。Klein 四个被接受的模型另通过径向、切向、单射和 0.05 近似逆的数值细分检查。两种方法的 K、训练步骤和校准不同，这组比较反映整套方法的效果。

### 用单位分解拼接解码结果

使用原有模型的权重。令 $m=0.5$，$\tau=m/(4\log K)$，用光滑上界 $s$ 代替最大 logit。

$$
s=\tau\log\sum_j e^{\ell_j/\tau},\qquad
t_k=\min\left(1,\max\left(0,\frac{\ell_k-s+m}{3m/4}\right)\right).
$$

$$
b_k=t_k^2(3-2t_k),\qquad
w_k=\frac{b_k}{\sum_j b_j},\qquad
R(x)=\sum_k w_k(x)R_k(x).
$$

由于 $0\le s-\max_j\ell_j\le m/4$，至少一个 $b_k=1$，分母始终为正。当 $w_k>0$ 时，$\max_j\ell_j-\ell_k<m$，即参与解码的专家一定覆盖当前点。三次函数在两端的一阶导数为零。只要 logit 和各图的解码复合映射均为 $C^1$，这个混合映射就为 $C^1$。单专家直接取 $w_1=1$。

若每个候选域内都满足 $\|R_k(x)-x\|\le\epsilon$，凸组合也满足这个误差界。沿单位切向量 $v$，导数的误差还包含权重变化项

$$
DR(x)v-v=\sum_k w_k(DR_k(x)v-v)+\sum_k(Dw_k(x)v)(R_k(x)-x).
$$

另用[稀疏概率映射 entmax](https://aclanthology.org/P19-1146/) 控制权重变化率。取 $p=1.1$，解出唯一的 $c$ 使

$$
w_k=[\ell_k/m-c]_+^p,\qquad \sum_k w_k=1.
$$

每个正权重项都在候选域内，因为 $\max_k \ell_k/m-c\le 1$。正部幂在零点一阶导数连续，归一化方程对 $c$ 的偏导严格为负。记 $a_k=w_k^{1-1/p}$，则

$$
D_\ell w=\frac{p}{m}\left(\mathrm{diag}(a)-\frac{aa^\top}{\sum_k a_k}\right),\qquad \|D_\ell w\|_2\le p/m=2.2.
$$

括号内的矩阵半正定，且不超过对角矩阵 $\mathrm{diag}(a)$。该界只控制对 logit 的导数，输入方向上的导数还取决于门控网络。

[同权重对照](results/partition.csv)使用训练种子 1、2、3，Möbius 取 K16。干净输入用无截断激活，在 $128^2$ 个参数中点测量 $\|(DR-I)B_x\|_F/\sqrt d$。生成使用相同的校准权重、初始噪声、训练激活和 100 步 Euler。下表各格按 Soft / 三次多项式 / 正部幂排列。先在每个模型上取最大切向误差，再对三次训练取算术平均。

| 系统 | NRMSE | 最大切向误差 | W1 |
|---|---:|---:|---:|
| Circle | 0.000608 / 0.000609 / 0.000609 | 0.026 / 0.025 / 0.025 | 0.02517 / 0.02520 / 0.02514 |
| Sphere | 0.001905 / 0.001926 / 0.001927 | 0.048 / 0.120 / 0.066 | 0.04626 / 0.04628 / 0.04631 |
| Torus | 0.001850 / 0.001891 / 0.001893 | 0.059 / 0.316 / 0.167 | 0.06090 / 0.06207 / 0.06224 |
| Möbius | 0.000947 / 0.000971 / 0.000972 | 0.045 / 0.313 / 0.174 | 0.05189 / 0.05191 / 0.05191 |
| Klein | 0.002284 / 0.002328 / 0.002330 | 0.065 / 0.342 / 0.169 | 0.04599 / 0.04700 / 0.04713 |

以特征混合为对照时，三次多项式的 15 次 NRMSE 均降低。以观测空间 Soft 为对照时，仅有 1 次降低。正部幂比三次多项式在 15 次比较中均降低切向均方根误差，12 次降低最大切向误差。但相对 Soft，正部幂没有降低任何一组切向均方根误差。平滑混合本身也无法说明每位专家在切换处能独立重建。

## 迁移

> 当前命令 `fhn` 使用[四核螺旋波](../../data/README.md)。下文 FHN 的图表和已存 CSV 对应平面行波，保留原实验标识。四核螺旋波尚未做图册诊断。

PDE 使用 4,096 帧训练观测，PCA 32 维近似建图，仍在原始场上训练与评测。维度沿用 v7，固定 $K=2d$，无 MDS 对齐。图引导训练 6,000 步，往返微调 3,000 步。带噪校准网络读取按噪声标准化的训练主成分。以下均为 v7 → 图册模型，W1 包含校准。轨迹每次切换取两个端点中较大的双专家解码差，再统计中位数。通过要求两端的两位专家都在归一化误差 0.05 内。

| 系统 | K × d | Hard NRMSE | 接缝中位数 | 通过次数 / 切换次数 | Hard W1 |
|---|---:|---:|---:|---:|---:|
| KS | 4 × 2 | 0.01565 → 0.01605 | 0.07086 → 0.01434 | 1/4 → 5/5 | 0.3775 → 0.3544 |
| LO | 2 × 1 | 0.14066 → 0.16244 | 0.37669 → 0.01138 | 0/11 → 0/11 | 0.3041 → 0.2365 |
| FHN | 2 × 1 | 0.01434 → 0.00594 | 0.02678 → 0.00273 | 14/14 → 14/14 | 0.3011 → 0.2518 |
| Cylinder | 2 × 1 | 0.09829 → 0.01927 | 0.16595 → 0.01076 | 0/9 → 10/10 | 0.2989 → 0.2315 |

LO 两位专家可以同时预测错误。训练集留一近邻、验证集到训练集、测试集到训练集的归一化均方根距离分别为 0.0144、0.0311、0.0670。训练点 40 近邻局部 PCA 的第二与第一奇异值之比中位数为 0.884，FHN 为 0.0116。这提示 LO 的局部厚度与跨时间漂移需要单独检查，近邻距离不能作为神经网络重建误差下界。

给四组 PDE 同时加入 MDS 对齐与独立去噪抽样（`aligned`），Hard NRMSE 依次为 0.02629、0.16239、0.00829、0.02420。这个组合在解析曲面上的改善没有普遍迁移到场数据。

Lorenz 用 16 条训练轨迹以外的 10 条轨迹评估。固定 K4D2、无 MDS 对齐的图册微调使 Hard NRMSE 从 0.02595 增至 0.03763。通过的双侧切换从 153/179 增至 630/634，切换频率也明显增加。K8D2 配合独立去噪抽样和校准（`flowTC8`），Hard NRMSE 为 0.02837，Soft 为 0.02791，Hard W1 从 0.18591 降至 0.08998。1,178 次切换中 1,164 次通过，但最差一次的双侧误差达到 0.802。

[局部增加图中心](results/local_split.csv)保持 $d=2$，从四个中心开始，每次只在边界分裂或距离拟合失败的区域添加一个最远点，保留其余中心。扩展宽度系数取 0.75，上限 K32。初始化 8、1008、2008、3008 中三组通过训练前筛查，同 K 的全局中心对照均未通过。对这三组和同 K 对照分别训练，保留所有结果。

| 初始化 | K | 训练通过数 局部 / 全局 | Hard NRMSE 局部 / 全局 | 最差切换误差 局部 / 全局 |
|---|---:|---:|---:|---:|
| 8 | 22 | 18 / 19 | 0.01667 / 0.01830 | 0.166 / 0.415 |
| 1008 | 23 | 19 / 19 | 0.02633 / 0.02507 | 0.119 / 0.320 |
| 3008 | 30 | 26 / 24 | 0.01748 / 0.02107 | 0.349 / 0.306 |

三次局部增补在训练后均有四位专家未通过。距离拟合残差和边界段数只能筛选候选分区，无法代替训练后的检查。

真实时间序列的图引导训练使用 8,192 个训练样本，重建在至多 8,192 个独立留出样本上比较。模型沿用各自的 MLE 维度。真实序列的近邻边反映有限样本关系，无法直接代替真实的流形切向或轨迹接缝。

另用 [固定骨干的几何微调](results/series_refine.csv) 检查真实序列。由 v7 已学到的专家和门控出发，保留邻居中两个专家都有支持的训练边。对同点重建、邻域割线、门控变化及带噪速度蒸馏共同优化。每步 128 个训练样本和 64 条边的两端，共 2,880 步。对照从同一权重继续用 v7 损失训练 40 轮，样本数相同，前向计算量不同。序列表格逐组记录已完成的实验。

| 系统 | v7 整窗 Hard | 继续训练 v7 | 几何微调 | 微调后双专家通过边 / 跨区边 |
|---|---:|---:|---:|---:|
| Ausgrid | 0.1503 | 0.1498 | 0.1464 | 1,931 / 38,777 |
| London | 0.3019 | 0.3028 | 0.2908 | 245 / 100,989 |
| Pedestrian | 0.2300 | 0.2386 | 0.2187 | 258 / 103,639 |
| Solar | 0.0663 | 0.0664 | 0.0641 | 1,080 / 5,059 |
| Traffic | 0.2241 | 0.2278 | 0.2160 | 252 / 64,932 |
| Appliances | 1.1194 | 1.1475 | 1.1418 | 0 / 17,226 |
| ETTh1 | 0.1106 | 0.1068 | 0.1047 | 4 / 34,214 |
| ETTm1 | 0.0994 | 0.0965 | 0.0938 | 68 / 65,579 |
| Weather | 0.1783 | 0.1810 | 0.1777 | 0 / 43,916 |
| CAMELSH | 0.3379 | 0.3405 | 0.3295 | 0 / 44,677 |
| SDWPF | 0.3040 | 0.3045 | 0.2862 | 0 / 60,766 |

整窗指标是使用训练集标准化后的 RMSE，包含延迟嵌入的全部时间步。跨区边在留出样本上建 40 近邻图，排除重复点，检查两端是否同时能由两位专家以不超过 0.05 的标准化 RMSE 重建。几何微调的 Hard 重建在 10/11 组优于原始 v7，在 11/11 组优于等样本量继续训练，Hard W1 在 7/11 组优于原始 v7。双专家通过率仍低，且这些观测可能带噪或偏离给定维度的流形。

### 逐专家解码与训练目标

记 $y_k=D(A_k(h))$ 为第 $k$ 位专家经共享解码器得到的观测预测，$g_k\ge 0$ 且 $\sum_k g_k=1$。Soft 在每个启用 MoE 的去噪步使用

$$
\hat x_{\mathrm{soft}}=\sum_{k=1}^K g_k y_k .
$$

对于同一个目标 $x$，逐专家加权的平方误差可以分解为

$$
\sum_k g_k\|y_k-x\|^2
=\|\hat x_{\mathrm{soft}}-x\|^2
+\sum_k g_k\|y_k-\hat x_{\mathrm{soft}}\|^2 .
$$

对 $v$ 损失，两侧再乘以相同的时间权重。逐专家损失同时惩罚专家分歧。只看 Soft 重建时，不同专家的误差可以抵消。接缝仍需比较同一点的两路独立解码。

[场与序列的逐专家核验](results/soft_transfer.csv)固定各自的权重和切换时间，在 $t=0.99$ 逐个调用专家与解码器，和采样器的一步输出比较。另用相同初始噪声采样计算 W1。场数据用上表的归一化，序列用训练集标准化后的整窗 RMSE。

下表按 v7 → 图册模型排列。场数据使用带校准的 `chart_cal`，序列使用固定骨干的 `refined`。更多模型的逐专家误差和分歧见表中 `expert_rmse` 与 `disagreement` 列。

| 系统 | Soft 重建 | Soft W1 |
|---|---:|---:|
| KS | 0.01551 → 0.01604 | 0.37614 → 0.35455 |
| LO | 0.14002 → 0.16243 | 0.29615 → 0.23100 |
| FHN | 0.01432 → 0.00593 | 0.30028 → 0.22080 |
| Cylinder | 0.09828 → 0.01924 | 0.28180 → 0.19021 |
| Ausgrid | 0.14972 → 0.14587 | 0.30039 → 0.29919 |
| London | 0.29935 → 0.28842 | 0.71139 → 0.71052 |
| Pedestrian | 0.22737 → 0.21627 | 0.60576 → 0.61175 |
| Solar | 0.06628 → 0.06407 | 0.20277 → 0.19727 |
| Traffic | 0.22303 → 0.21507 | 0.52915 → 0.52761 |
| Appliances | 1.11461 → 1.13715 | 1.59394 → 1.60322 |
| ETTh1 | 0.10939 → 0.10326 | 0.72156 → 0.71864 |
| ETTm1 | 0.09793 → 0.09250 | 0.72010 → 0.71632 |
| Weather | 0.17662 → 0.17595 | 0.67897 → 0.69259 |
| CAMELSH | 0.33749 → 0.32915 | 0.80305 → 0.77828 |
| SDWPF | 0.30348 → 0.28569 | 1.79694 → 1.80128 |

在 20 组场模型、44 组时间序列模型上，采样器和显式循环在标准化输入上的最大绝对差小于 $8.59\times10^{-6}$。时间序列整窗 Soft RMSE 在 10/11 组下降，W1 在 7/11 组下降。KS 和 LO 的 Soft 重建误差仍高于 v7。

### 训练与推理均使用逐专家解码

固定数据种子 1、Phase 1 权重、采样噪声和图册初始化 12。对照 $D(\sum_k g_k A_k(h))$ 和 $\sum_k g_kD(A_k(h))$ 两种辅助重建。两组均保留逐专家主损失，表中 Soft 均指后一种推理。每格先列特征混合辅助项，再列逐专家解码辅助项。两组在第一轮训练后分别评估，未通过的拟合也保留在表中。

| 系统 | K × d | Soft NRMSE | Hard NRMSE | 候选域最大误差 | Soft W1 |
|---|---:|---:|---:|---:|---:|
| Circle | 2 × 1 | 0.000789 → 0.000787 | 0.000790 → 0.000785 | 0.00202 → 0.00182 | 0.02549 → 0.02534 |
| Sphere | 4 × 2 | 0.001692 → 0.001678 | 0.001718 → 0.001706 | 0.00435 → 0.00430 | 0.04618 → 0.04595 |
| Torus | 8 × 2 | 0.001869 → 0.001812 | 0.001924 → 0.001871 | 0.00640 → 0.00535 | 0.06102 → 0.06047 |
| Möbius | 16 × 2 | 0.000932 → 0.000936 | 0.000966 → 0.000969 | 0.00289 → 0.00304 | 0.05273 → 0.05246 |
| Klein | 8 × 2 | 0.051592 → 0.002196 | 0.052961 → 0.002247 | 0.89626 → 0.00896 | 0.04876 → 0.04474 |

[逐次验收](results/unified.csv)中，matched12 五次均直接通过。A 与 U 各有 38/38 张图通过网格检查，Möbius 的物理边界各通过 16/16，所有切换均通过双侧邻域检查。五组的[切向非退化](results/tangent.csv)和[误差不超过 0.05](results/inverse.csv)的区间检查均没有未决单元，四组曲面的[单元对检查](results/pairs.csv)没有未决对，两个域的[径向检查](results/radial.csv)共通过 72/72。这里的检查在解析参数网格与浮点数值区间上进行，接缝误差仍非零。

Klein 的改善集中在初始化 12。加入中点检查的特征混合对照，在初始化 1012 达到 0.002444 的 Hard NRMSE。另测初始化 16 至 19，逐专家解码在 16、1016 两次未通过训练检查，2016 通过，其他三次均直接通过。通过的四组 Hard NRMSE 为 0.002312–0.002670，A 与 U 各通过 32/32。初始化 18 的两种重建均略变差，19 的生成距离略变差。

Möbius 加测 8 和 13 至 15。初始化 8 在训练前被边界筛查拒绝，1008 通过。四组模型的 A、U 在网格和物理边界各通过 64/64。

#### 独立投影、Phase 1 与采样噪声

[12 组配对](results/matched_pairs.csv)采用相同的多尺度邻域选择、边界筛选与中点验收。五组数据各取独立投影种子 4、5，Klein 另取 6、7。每一对共享 Phase 1 和初始采样噪声。下表列出图册模型在各自种子上的范围。

| 系统 | Soft NRMSE | Hard NRMSE | Soft W1 | Hard W1 |
|---|---:|---:|---:|---:|
| Circle | 0.00042–0.00050 | 0.00042–0.00050 | 0.01629–0.02107 | 0.01675–0.02210 |
| Sphere | 0.00183–0.00198 | 0.00186–0.00201 | 0.03953–0.04231 | 0.03969–0.04253 |
| Torus | 0.00165–0.00189 | 0.00170–0.00194 | 0.06050–0.06260 | 0.06211–0.06393 |
| Möbius | 0.00093–0.00097 | 0.00096–0.00099 | 0.04359–0.04619 | 0.04371–0.04643 |
| Klein | 0.00209–0.00284 | 0.00215–0.00296 | 0.03978–0.04505 | 0.04136–0.04533 |

12 组各自的四项指标都低于配对的 v7。A 与 U 各通过 92/92 张图，Möbius 两个域各通过 32/32 张图的物理边界检查，所有接缝均通过双侧邻域检查。候选域最大误差为 0.03106。Klein 种子 7 经过一次训练集拒绝后，采用初始化 1007。配对比较涵盖图册选择、训练与校准的全部差异，含有参与方法设计的数据种子。

#### 场数据与时间序列

[四组场数据](results/matched_fields.csv)固定 $K=2d$，沿用相同训练和校准步数。表中生成包含校准，接缝由 Hard 路由确定。

| 系统 | Soft NRMSE | Soft W1 | 逐专家解码训练后的双侧通过次数 |
|---|---:|---:|---:|
| KS | 0.01604 → 0.01484 | 0.35455 → 0.35401 | 5/5 |
| LO | 0.16243 → 0.16232 | 0.23100 → 0.22780 | 0/11 |
| FHN | 0.00593 → 0.00587 | 0.22080 → 0.21822 | 14/14 |
| Cylinder | 0.01924 → 0.01930 | 0.19021 → 0.22967 | 10/10 |

校准本身也影响生成。KS 在校准前后的 Soft W1 为 0.17787 和 0.35401。校准同时更换了切换时间和带噪特征，单凭这组结果无法区分两个因素。

[时间序列](results/matched_series.csv)保持 v7 骨干固定，更新专家和 Gate。几何微调的 Soft 重建与去噪蒸馏都在观测空间混合。相对 v7，Soft 和 Hard 整窗重建各改善 10/11 组，Soft W1 改善 7/11 组。与特征混合辅助项对照相比，Soft 重建改善 8/11 组，最大绝对变化为 0.00125 以内。下表只列逐专家解码训练的指标。

| 系统 | 整窗 Soft RMSE | 整窗 Hard RMSE | Soft W1 | Hard W1 |
|---|---:|---:|---:|---:|
| Ausgrid | 0.14587 | 0.14637 | 0.29852 | 0.29859 |
| London | 0.28841 | 0.29082 | 0.71044 | 0.71082 |
| Pedestrian | 0.21622 | 0.21866 | 0.61167 | 0.61280 |
| Solar | 0.06405 | 0.06408 | 0.19756 | 0.19755 |
| Traffic | 0.21508 | 0.21601 | 0.52776 | 0.52762 |
| Appliances | 1.13591 | 1.14105 | 1.59932 | 1.60109 |
| ETTh1 | 0.10274 | 0.10413 | 0.71825 | 0.71760 |
| ETTm1 | 0.09270 | 0.09404 | 0.71728 | 0.71748 |
| Weather | 0.17604 | 0.17781 | 0.69300 | 0.69466 |
| CAMELSH | 0.32905 | 0.32948 | 0.77811 | 0.77860 |
| SDWPF | 0.28564 | 0.28612 | 1.80163 | 1.80135 |

### 两张一维图的距离失真下界

在有限观测集合 $X$ 上，把每个点分给覆盖它的一张图。用观测空间的欧氏距离，定义第 $k$ 张图的失真为 $L_k=\mathrm{Lip}(\phi_k)\mathrm{Lip}(\phi_k^{-1})$。在各图内按标量坐标排序，依次连接相邻观测。每张图的路径长度至多为

$$
\mathrm{Lip}(\phi_k^{-1})\,[\max\phi_k-\min\phi_k]\le L_k\,\mathrm{diam}(X).
$$

所有路径组成至多 $K$ 个分量的生成森林。记 $F_K(X)$ 为欧氏最小生成树删去最长的 $K-1$ 条边后的长度。若路径分量不足 $K$，继续删边只会缩短总长，故

$$
\max_k L_k\ \ge\ \frac{F_K(X)}{K\,\mathrm{diam}(X)}.
$$

该式不要求先训练网络，也适用于有重叠的图册，因为给点选择一张图不会增加该图的失真。只在输入相异、编码单射且至少有一对同图点的情形讨论有限失真。对每个集合先合并重复点，表中列出右侧的数值，小于 1 时没有超出平凡下界的信息。

[训练子样本](results/metric_floor.csv)取 $K=2$，各列共享种子 20261213 的一次随机排列，取递增前缀。最后一列在 4,096 点内取 64 个中心和各自最近的 63 个点，对 64 个点块的下界取中位数。

| 系统 | 512 点 | 1,024 点 | 2,048 点 | 4,096 点 | 64 点块中位数 |
|---|---:|---:|---:|---:|---:|
| Circle | 1.54 | 1.55 | 1.56 | 1.57 | 0.48 |
| FHN | 1.62 | 1.63 | 1.64 | 1.65 | 0.49 |
| Cylinder | 2.06 | 2.48 | 3.20 | 4.46 | 1.19 |
| LO | 5.51 | 7.88 | 11.57 | 17.29 | 2.64 |

LO 在两张标量图下至少有一张图需要承受较大的距离失真。该约束针对精确坐标和其逆的稳定性，不给出重建误差下界，也无法单独判定系统的本征维度。

### 哪些误差能够靠改变路由解决

[训练观测的局部几何](results/applicability.csv)记录 1,024 个近邻块中第 $d+1$ 与第 $d$ 个奇异值的比值、图连通性和局部 MDS 残差。PDE 使用 32 维训练主成分。距离拟合通过并不保证局部厚度小，例如 LO 的两个奇异值接近，仍然能通过 MDS 残差筛选。反过来，残差大也可能来自采样稀疏或图距离失真。

[冻结模型诊断](results/coverage.csv)在每个模型自己的固定跨区边上，统计以下逐层收紧的条件。PDE 和 Lorenz 用轨迹相邻帧，时间序列用留出样本近邻边。

1. 两端各有至少一位专家重建误差不超过 0.05。
2. 两端有至少一位共同合格的专家。
3. 两端有至少两位共同合格的专家。
4. 实际入选的两位专家都能重建两端。

同时检查同一点位于两个以上候选域时，所有覆盖它的专家是否都达到误差阈值。`steps=0` 为编码器给出的坐标，`steps=20` 为冻结模型、利用目标观测逐个优化每位专家的坐标后的诊断。后者仅用于判断能否在当前解码器上找到更合适的坐标。它不参与训练和正式评测，也不能提供全局最优保证。这里统计全部轨迹帧，PDE 主表重建列至多取 1,000 帧。

LO 的图册模型在 2,000 帧中没有一帧满足第一步的单点条件。逐帧选择误差最小的专家，坐标优化前后 NRMSE 为 0.16224 和 0.16217。KS 固定路由时则从 0.01612 降到 0.01176。Weather 的 43,916 条跨区边只有 65 条两端各有合格专家，13 条有一位共同专家，0 条有两位。即使只看同点的 98 个重叠样本，仍然没有一例全部合格。

### 切向损失对照

取 40 个训练近邻估计前 $d$ 个主方向，在这个子空间内采样单位向量 $v$，步长 $h$ 为邻居相对邻域中心的均方根半径的四分之一。对候选专家约束

$$
\left\|\frac{R_k(x+hv)-R_k(x-hv)}{2h}-v\right\|^2.
$$

该项乘以 $(1-\sigma_{d+1}/\sigma_d)^2$，降低切空间难以分辨的邻域的影响。两组从相同权重继续训练 2,000 步，均保留重建、门控蒸馏和带噪去噪器蒸馏。`tc` 与 `tg` 的切向项系数分别为 0 和 0.01，见[配对结果](results/tangent_fit.csv)。

KS 的 Hard NRMSE 为 0.01159 和 0.01544，LO 为 0.16551 和 0.16549，FHN 为 0.00503 和 0.00504，Cylinder 均约为 0.01757。Lorenz 的最差切换误差从 0.349 降到 0.223，但两组都是 1,163/1,178 次通过。单独增加该项没有稳定的跨系统收益。

### 同点解码一致性

在相同的初始化上冻结门控和共享骨干，仅训练专家 2,000 步。取两个候选专家在同一观测上的解码差，再用邻近点的解码差估计变化率。给平方差与 0.002 倍的平方变化率之和乘系数 0 或 3，分别记作 `ac` 与 `ag`。两组共享所有抽样和其余损失。

[五个解析流形](results/agreement.csv)的接缝中位数和一阶跳变中位数均下降。例如 Torus 从 0.00195、0.0244 降至 0.00155、0.0210。其最差接缝却从 0.00622 增至 0.00700。除 Circle 外四组 Hard 重建均有退化。Lorenz 固定相同的 1,178 次切换，双侧通过从 1,165 次升至 1,166 次，最差点误差从 0.832 增至 0.928。这里只测一个初始化。

### 最差样本和割线

[尾部损失对照](results/risk.csv)冻结编码器和门控，仅调整专家与共享解码器，训练 3,000 步。每批从候选域的样本与专家组合中抽 120 项，为每项选取同一候选域内的近邻。基础损失含归一化重建误差平方、0.05² 倍的残差割线比平方及去噪蒸馏。试验组再分别取两类几何误差中最大的 6 项求均值并加到损失中。两组沿用相同的抽样序列。

| Lorenz 起点 | 训练通过数 均值 → 加尾部 | 留出 Hard NRMSE | 双侧通过次数 | 留出最差切换误差 |
|---|---:|---:|---:|---:|
| K8 | 5 → 7 | 0.02670 → 0.02761 | 1,157 → 1,163 / 1,178 | 0.882 → 0.874 |
| K22 | 18 → 19 | 0.01515 → 0.01582 | 1,771 → 1,762 / 1,908 | 0.169 → 0.150 |
| K23 | 20 → 20 | 0.02340 → 0.02343 | 1,759 → 1,725 / 1,850 | 0.150 → 0.175 |
| K30 | 28 → 28 | 0.01351 → 0.01330 | 2,022 → 2,021 / 2,123 | 0.315 → 0.263 |

Lorenz 的四组训练最大误差均下降，但没有一组全部通过。解析流形上，五组的最大训练误差也都下降，独立网格上的 Hard NRMSE 却均有增加。Torus 的候选域最差误差从 0.00555 升至 0.00782。统一入口保留均衡抽样和训练后检查。

### 域内割线与困难样本

[点对检查](results/secant_audit.csv)只读取训练观测。对于同在候选域 $U_k$ 的两个不同观测，记 $r_i=R_k(x_i)-x_i$。若残差割线比 $\rho=\|r_i-r_j\|/\|x_i-x_j\|$ 小于 1，则有

$$
\|R_k(x_i)-R_k(x_j)\|\ge (1-\rho)\|x_i-x_j\|>0.
$$

这给出单射的充分条件。$\rho\ge1$ 时需要进一步检查，不能据此认定坐标碰撞。另将域内坐标与观测分别除以各自的 RMS 半径，计算两点的坐标距离与观测距离之比，低于 0.1 记为强压缩。同一对点在两个候选域中分别计数。

取解析流形的 `mdft1` 和带边界的 `edft1`，14,427,892 个域内点对中没有发现强压缩或 $\rho\ge1$。Lorenz 四个拟合的结果如下。远点对表示两个端点都不在对方的 40 近邻中。

| K | Top1 超限点 | 有合格替代专家 | $\rho\ge1$ 的点对 | 其中远点对 | 其中强压缩点对 |
|---|---:|---:|---:|---:|---:|
| 8 | 266 | 226 | 2,604 | 1,882 | 104 |
| 22 | 119 | 91 | 1,116 | 686 | 55 |
| 23 | 126 | 40 | 1,995 | 1,188 | 73 |
| 30 | 102 | 97 | 169 | 7 | 24 |

保持门控与共享编码器固定，在均值损失的 3,000 步训练中，每 250 步扫描当前候选域的点对。以单点误差除以 0.05 和最差割线比的较大者排序，保留至多 120 个超过阈值的锚点及其最差配对，将每批 120 项中的 12 项换成这些样本。其余条件与均值对照相同。[四组训练](results/risk.csv)的最大割线比都下降，留出轨迹的 Hard NRMSE 却都上升。

### 固定专家时，路由能否接好每条边

令 $G$ 为一张有限无向图，$N[i]$ 包括顶点 $i$ 和它的所有邻点。冻结专家和共享骨干，定义归一化重建误差 $e_{jk}$ 和局部最差误差

$$
c_{ik}=\max_{j\in N[i]} e_{jk}, \qquad b_i=\min_k c_{ik}.
$$

要求每个点的 Top1 专家重建达标，并且每条发生切换的边上，两位专家都能重建两个端点。给定阈值 $\epsilon$，存在满足要求的逐点分配，当且仅当 $\max_i b_i\le\epsilon$。

若点 $i$ 分给专家 $k$，邻点也选 $k$ 时由该邻点的单点条件保证达标，邻点换专家时由双侧条件保证。于是 $c_{ik}\le\epsilon$。反过来，给每个点独立选择使 $c_{ik}$ 最小的专家，即可同时满足这些不等式。因此 $\max_i b_i$ 是允许逐点自由分配时的精确最优最差误差。

这个界只涉及固定的解码输出和有限图，不要求分配可以由 Gate 表示，也没有加入连通、单射和过渡可微的条件。计算它需要邻点的实际观测，仅用于诊断。

[固定图上的检查](results/graph_limit.csv)对解析流形使用 16,384 个测试顶点及其网格边，对 PDE 和 Lorenz 只连接同一条留出轨迹的相邻帧。阈值取 0.05。下表中「无单点解」计数 $\min_k e_{ik}>0.05$，「无邻域解」计数 $b_i>0.05$，后者包含前者。「当前失败」统计所选专家在自身或任一邻点不达标的顶点数。

| 模型 | 顶点数 | 无单点解 | 无邻域解 | 当前失败 | 最优最差误差 | 当前最差误差 |
|---|---:|---:|---:|---:|---:|---:|
| Circle matched12 | 16,384 | 0 | 0 | 0 | 0.00182 | 0.00182 |
| Sphere matched12 | 16,384 | 0 | 0 | 0 | 0.00428 | 0.00428 |
| Torus matched12 | 16,384 | 0 | 0 | 0 | 0.00494 | 0.00547 |
| Möbius matched12 | 16,384 | 0 | 0 | 0 | 0.00448 | 0.00448 |
| Klein matched12 | 16,384 | 0 | 0 | 0 | 0.00690 | 0.01088 |
| KS matched | 1,313 | 18 | 20 | 21 | 0.15603 | 0.15603 |
| LO matched | 2,000 | 2,000 | 2,000 | 2,000 | 0.17872 | 0.17872 |
| FHN matched | 1,024 | 0 | 0 | 0 | 0.00813 | 0.00813 |
| Cylinder matched | 100 | 0 | 0 | 0 | 0.02264 | 0.02264 |
| Lorenz K8 | 20,000 | 280 | 595 | 1,307 | 0.07298 | 0.88213 |
| Lorenz K22 | 20,000 | 15 | 25 | 631 | 0.09173 | 0.27042 |
| Lorenz K23 | 20,000 | 285 | 486 | 751 | 0.12396 | 0.62558 |
| Lorenz K30 | 20,000 | 0 | 14 | 681 | 0.05939 | 0.31509 |

KS 的 5 次切换均通过双侧检查，仍有 21 个顶点失败，因为本节也约束没有切换的位置。Lorenz 使用均值损失的四组专家。K30 的单点最优最差误差为 0.04777，同一专家需要覆盖相邻帧时升至 0.05939。只改变路由无法把所有顶点的误差压到 0.05 以内。

![固定专家下的单点最优、邻域最优与实际门控最差误差](results/graph_limit.png)

横轴使用对数刻度。灰色为单点最优，绿色为邻域最优，橙色为当前 Gate 的邻域最差误差。虚线标记 0.05。

### 只更新 Gate

固定上述四组专家及完整共享骨干，训练 3,000 步，初始学习率 0.0005。先在训练观测上计算各专家的重建误差，把原门控分布限制在允许的专家上，再归一化作为 KL 目标。无可选专家时保留原分布。每批各取 128 个均匀样本和 128 个候选域中出现不合格专家的样本，另在带噪观测上蒸馏原门控。

- point 只检查单点误差。graph 进一步检查同域残差割线，按冲突数、原归属和误差的优先级贪心排除冲突点，并保留包含最多原归属点的连通分量。
- 额外的候选域损失为 $\max(0,0.5+\max_{k\notin S_i}\ell_{ik}-\max_{k\in S_i}\ell_{ik})$，其中 $S_i$ 是允许集合。全部允许或全部不合格时该项为零。
- near 和 wide 在无序训练观测的对称 2 近邻图和 8 近邻图上，要求选中的专家可以重建闭邻域。交集为空时退回单点条件。训练不使用留出轨迹或帧顺序。

[同一批轨迹](results/reroute.csv)上，比较原门控、graph、graph 加候选域损失、wide。每个值是失败顶点数，按这个顺序排列。候选域失败指任一距最高 logit 不到 0.5 的专家在当前点超限。邻域失败按上节定义测量。

| K | Top1 单点失败 | 候选域失败 | 邻域失败 |
|---|---:|---:|---:|
| 8 | 928 / 679 / 661 / 660 | 941 / 937 / 901 / 885 | 1,307 / 1,098 / 1,104 / 1,058 |
| 22 | 450 / 34 / 35 / 122 | 488 / 68 / 77 / 260 | 631 / 69 / 78 / 165 |
| 23 | 491 / 793 / 697 / 603 | 508 / 1,008 / 950 / 741 | 751 / 1,092 / 987 / 830 |
| 30 | 382 / 119 / 215 / 106 | 417 / 544 / 532 / 215 | 681 / 219 / 289 / 218 |

单独考察 8 近邻监督时，以 point 为对照，保持其余设置一致。K8、K22、K23、K30 的 Top1 失败数分别为 664 → 660、29 → 122、1,068 → 603、151 → 106。不同初始化和专家数之间没有一致优势。

K30 使用 wide 后，相对原门控修复 283 个不合格单点，同时新增 7 个不合格点。原 2,123 条切换边中有 1,333 条仍在相同帧间切换，其中 1,332 条通过，不要求专家编号相同。取消的 790 条中，789 条由同一专家准确重建两端。新增的 808 条中有 741 条通过。训练图册的合格专家数却从 28/30 变为 27/30。K23 的三种改动在留出轨迹上均增加邻域失败数。

### 固定路由，扩展专家的训练邻域

[邻域实验](results/extension.csv)与均值对照共用初始权重、3,000 步训练、批量大小、随机数和去噪蒸馏。对照在同一候选域的 40 近邻中抽样，在锚点上计算重建误差。扩展组从 8 或 40 个近邻中抽一个，允许跨越候选域，并同时计算两个端点的平均重建误差。这里联合改变了采样范围和重建目标。

| Lorenz | 无邻域解的顶点数 | 当前邻域失败数 | 通过的切换边数 |
|---|---:|---:|---:|
| K8 | 595 / 545 / 486 | 1,307 / 1,348 / 1,250 | 1,157 / 1,164 / 1,163 |
| K22 | 25 / 46 / 88 | 631 / 641 / 653 | 1,771 / 1,774 / 1,780 |
| K23 | 486 / 499 / 452 | 751 / 782 / 757 | 1,759 / 1,755 / 1,776 |
| K30 | 14 / 16 / 13 | 681 / 697 / 708 | 2,022 / 2,024 / 2,028 |

每格依次为均值对照、8 近邻、40 近邻。40 近邻在四组上都增加了通过的切换边数，只有 K8 的整体邻域失败数降低。五组解析流形另测 8 近邻，全部网格顶点均通过邻域检查。扩大专家监督范围不能单独解决 Lorenz 的覆盖问题。

## 运行设置

每项实验用独立的标签保存到本目录的 out 下。PyTorch 模型文件、数据和逐批日志均留在运行目录。

### 逐专家解码实验

以下命令在 `experiments/atlas` 执行。需要相应的 Phase 1、v7 和独立投影权重。独立投影与常规训练的数据目录设置见下节。通过验收后才在独立网格上评测。

```bash
names="circle sphere torus mobius klein"
fields="ks lo fhn cylinder"
series="ausgrid london pedestrian solar traffic appliances etth1 ettm1 weather camel sdwpf"
for seed in 12 8 13 14 15 16 17 18 19; do
  tag=matched$seed
  subset="$names"
  if [ "$seed" -ne 12 ]; then
    if [ "$seed" -ge 16 ]; then subset=klein; else subset=mobius; fi
  fi
  for name in $subset; do
    python train_atlas.py "$tag" "$name" --seed "$seed" --fine-boundary --check-midpoints
    test -s "out/$tag/$name.pth" || continue
    python score.py "$tag" --n 128 --names "$name"
    python disk.py "$tag" --n 256 --names "$name"
    python output_mix.py "$tag" --names "$name"
    if [ "$name" = mobius ]; then python strip_edge.py "$tag"; fi
  done
done
mkdir -p out/jobs
for name in $names; do
  python certify.py matched12 "$name" --start 64 | tee "out/jobs/verifyD_$name.log"
  python secant_audit.py matched12 "$name"
done
python domain.py matched12
python sphere_bound.py matched12
python pair_bound.py matched12 torus mobius klein
python inverse.py matched12 $names
for seed in 4 5 6 7; do
  tag=cross$seed
  subset="$names"
  if [ "$seed" -ge 6 ]; then subset=klein; fi
  for name in $subset; do
    python train_atlas.py "$tag" "$name" --seed "$seed" --data-seed "$seed" \
      --log-root out/general/log --fine-boundary --check-midpoints
    test -s "out/$tag/$name.pth" || continue
    python holdout.py "$name" --seed "$seed" --evaluate-tag "$tag"
    if [ "$name" = mobius ]; then python strip_edge.py "$tag"; fi
  done
done
python pde_transfer.py matched $fields --source ../.. --refine-steps 3000 --noise .0001
python field_noise.py matched_cal matched $fields --source ../..
python real_refine.py matched $series --source ../..
python metric_floor.py circle lo fhn cylinder --source ../..
```

### 固定图上的诊断与训练对照

从均值损失对照、局部中心和解析流形对照的权重出发。每次对照复用相同的源权重。

```bash
python graph_limit.py $names lorenz $fields --source ../..
python secant_audit.py mdft1 circle sphere torus klein
python secant_audit.py edft1 mobius
src=(split8/local split1008/local split3008/local flow8R)
for i in 0 1 2 3; do
  base=risk$i/r0
  start=${src[$i]}
  python risk_fit.py "replay$i" "$start" lorenz --strength 0 --replay
  python flow_test.py "replay$i" --output "replay$i/flow.csv"
  for k in 8 40; do
    python risk_fit.py "extend$i/n$k" "$start" lorenz --strength 0 --extend "$k"
  done
  python flow_test.py "extend$i/n8" "extend$i/n40" --output "extend$i/flow.csv"
  for run in "$start" "$base" "replay$i"; do python secant_audit.py "$run" lorenz; done
  for run in "route$i" "route_safe$i" "route_edge$i"; do
    case "$run" in
      route_edge*) a=near; b=wide; left="--neighbors 2"; right="--neighbors 8" ;;
      route_safe*) a=point; b=graph; left="--protect"; right="--connected --protect" ;;
      *) a=point; b=graph; left=""; right="--connected" ;;
    esac
    python reroute.py "$run/$a" "$base" lorenz $left
    python reroute.py "$run/$b" "$base" lorenz $right
    python flow_test.py "$run/$a" "$run/$b" --output "$run/flow.csv"
    python secant_audit.py "$run/$a" lorenz
    python secant_audit.py "$run/$b" lorenz
    python fixed_switches.py "$run" --kinds "$a" "$b"
  done
done
for name in circle sphere torus klein; do
  python risk_fit.py extendS/n8 mdft1 "$name" --strength 0 --extend 8
done
python risk_fit.py extendS/n8 edft1 mobius --strength 0 --extend 8
python graph_limit.py $names lorenz --extension
python score.py extendS/n8 --n 128
python disk.py extendS/n8 --n 256
python report.py --replicates --feature-controls
python plot_limits.py
```

上述汇总命令用于包含特征混合辅助项对照的完整归档，`--feature-controls` 将该归档中先混合特征的评测列标为 feature。只执行某个子实验时，直接查看对应的 out 子目录。

### 特征混合辅助项对照

特征混合辅助项的脚本对应提交 [227857d](https://github.com/lrk612/ManifoldAE/tree/227857d445bd7ff9d7f5781740cde600f0c4ae48/experiments/atlas)。按仓库依赖和数据生成方式准备模型，已有权重时可直接从图册训练开始。

```bash
names="circle sphere torus mobius klein"
for x in $names lorenz; do python -m manifolds.run "$x" --seed 1; done
cd experiments/atlas
python train_atlas.py unified8 $names lorenz --seed 8
python score.py unified8 --n 128
python disk.py unified8 --n 256
python strip_edge.py unified8
python edge_zoom.py
python output_mix.py unified8
for seed in 8 12 13 14 15; do
  tag=fine$seed
  python train_atlas.py "$tag" mobius --seed "$seed" --fine-boundary
  if test -s "out/$tag/mobius.pth"; then
    python score.py "$tag" --n 128 --names mobius
    python disk.py "$tag" --n 256 --names mobius
    python strip_edge.py "$tag"
    python output_mix.py "$tag" --names mobius
  fi
done
python train_atlas.py fine12 circle sphere torus klein --seed 12 --fine-boundary
python score.py fine12 --n 128 --names circle sphere torus klein
python disk.py fine12 --n 256 --names circle sphere torus klein
python output_mix.py fine12 --names circle sphere torus klein
for x in $names; do python certify.py fine12 "$x" --start 64; done
python domain.py fine12
python sphere_bound.py fine12
python pair_bound.py fine12 torus mobius klein
python inverse.py fine12 $names
python bridges.py fine12 --nn 40
python bridges.py fine12 --nn 120
for seed in 12 16 17 18 19; do
  tag=probe$seed
  python train_atlas.py "$tag" klein --seed "$seed" --fine-boundary --check-midpoints
  if test -s "out/$tag/klein.pth"; then
    python score.py "$tag" --n 128 --names klein
    python disk.py "$tag" --n 256 --names klein
    python output_mix.py "$tag" --names klein
  fi
done
python gap_map.py
```

固定 K 和消融实验使用以下配置。

```bash
python learn.py local $names --factor 4 --align 0
python refine.py cvel local $names --noise .0001
python noise.py timescale cvel $names --local-time
python generate.py base cvel timescale
python output_mix.py base timescale
python score.py base cvel --n 256
for tag in base cvel; do python disk.py "$tag" --n 256; done
python verify.py base cvel --n 128
python certify.py cvel circle --start 512
python certify.py cvel sphere --start 32
for x in torus mobius klein; do python certify.py cvel "$x" --start 64; done
python injective.py cvel sphere
python sphere_bound.py cvel
python pair_bound.py cvel torus mobius klein
python domain.py cvel
python strip_edge.py cvel
python inverse.py cvel $names
python figure.py
```

自适应 K 实验沿用上述数据与 Phase 1。每个种子更换 MoE 和图中心的初始化。

```bash
for s in 1 2 3; do
  python learn.py md$s $names --auto --seed $s
  python refine.py mdft$s md$s $names --uniform --noise .0001 --seed $s
  python noise.py adapt$s mdft$s $names --local-time --seed $s
  python score.py mdft$s --n 128
  python disk.py mdft$s --n 256
  python verify.py mdft$s --n 96
  python generate.py mdft$s adapt$s
  python domain.py mdft$s
  python sphere_bound.py mdft$s
  python pair_bound.py mdft$s torus mobius klein
  python inverse.py mdft$s $names
  python strip_edge.py mdft$s
done
```

物理边界筛选适用于全部解析流形。在数据种子 1 上仅 Möbius 的 K 改变。

```bash
python edge_cover.py --seeds 1 2 3
for s in 1 2 3; do
  python learn.py ed$s mobius --auto --edge-aware --seed $s
  python refine.py edft$s ed$s mobius --uniform --noise .0001 --seed $s
  python noise.py edgecal$s edft$s mobius --local-time --seed $s
  python score.py edft$s --n 128 --names mobius
  python disk.py edft$s --n 256 --names mobius
  python verify.py edft$s --n 96 --names mobius
  python generate.py edgecal$s --names mobius
  python strip_edge.py edft$s
  python domain.py edft$s --names mobius
  python pair_bound.py edft$s mobius
  python certify.py edft$s mobius --start 64
  python inverse.py edft$s mobius
done
python edge_plot.py
```

独立投影实验在仓库根目录训练基线，再从实验目录执行配对训练。省略 `--multiscale` 时仅按距离选 K，加 `--edge-aware` 使用固定 40 近邻的物理边界筛选。以下以 Klein 为例。

```bash
root=experiments/atlas/out/general/log
for stage in phase1 phase2; do
  python -m manifolds.run klein --stage "$stage" --seed 4 --log-root "$root"
done
cd experiments/atlas
python holdout.py klein --seed 4 --edge-aware
python holdout.py klein --seed 4 --multiscale
python output_mix.py v7 general/scale4/calibrated --seed 4 --names klein
```

对数据种子 5 使用相同流程，训练前两步完成后可检查图内割线并按需重新初始化。后两条绘图命令依赖上文对应的实验标签。

```bash
python holdout.py klein --seed 5 --retry-from general/scale5/refined
python admission.py --tags mdft1 mdft2 mdft3 edft1 edft2 edft3 ar2 flow8R --existing
python bridges.py general/scale5/refined general/edge5/refined general/retry5_1/refined
python analytic.py mdft1 mdft2 mdft3 edft1 edft2 edft3
for s in 1 2 3; do
  python partition.py adapt$s circle sphere torus klein
  python partition.py edgecal$s mobius
  python sparse.py adapt$s --names circle sphere torus klein
  python sparse.py edgecal$s --names mobius
  python output_mix.py adapt$s
  python output_mix.py edgecal$s --names mobius
done
python figure.py
python selection_plot.py
```

PDE 与时间序列的 source 指向含对应训练数据和 v7 权重的仓库根目录。

```bash
fields="ks lo fhn cylinder"
python pde_transfer.py uniform $fields --source ../.. --refine-steps 3000 --noise .0001
python pde_transfer.py aligned $fields --source ../.. --refine-steps 3000 --noise .0001 --align .05 --uniform
python field_noise.py chart_cal uniform $fields --source ../..
python field_noise.py aligned_cal aligned $fields --source ../..
python field_probe.py --source ../..
python learn.py flow lorenz --align 0
python refine.py flow_ft flow lorenz --noise .0001
python learn.py flow8 lorenz --factor 4 --align 0
python refine.py flow8R flow8 lorenz --uniform --noise .0001
python noise.py flowTC8 flow8R lorenz --local-time
python flow_test.py base flow flow_ft flow8R flowTC8
python output_mix.py base flowTC8 --names lorenz
for seed in 8 1008 2008 3008; do
  tag=split$seed
  python local_split.py "$tag" lorenz --seed "$seed" --spread .75
  if test -s "out/$tag/global/lorenz.pth"; then
    python flow_test.py "$tag/local" "$tag/global" --output "$tag/flow.csv"
  fi
done
series="ausgrid london pedestrian solar traffic appliances etth1 ettm1 weather camel sdwpf"
python real_check.py uniform $series --source ../..
python real_refine.py keep $series --source ../.. --control-epochs 40
python soft_transfer.py $fields $series --source ../..
python applicability.py $names lorenz $fields $series --source ../..
python coverage_probe.py $fields lorenz $series --source ../..
```

切向对照两组使用相同数据和优化步数。

```bash
for tag in tc tg; do
  coeff=0
  if [ "$tag" = tg ]; then coeff=.01; fi
  python tangent_fit.py "$tag" mdft1 circle sphere torus klein --tangent "$coeff"
  python tangent_fit.py "$tag" edft1 mobius --tangent "$coeff"
  python tangent_fit.py "$tag" flow8R lorenz --tangent "$coeff"
  python tangent_fit.py "$tag" uniform $fields --tangent "$coeff" --batch 24 --source ../..
  python score.py "$tag" --n 128
  python disk.py "$tag" --n 256
done
python flow_test.py tc tg --output lorenz_tan.csv
```

固定门控的同点解码和尾部误差对照从校准前的权重开始。

```bash
for tag in ac ag; do
  c=0
  if [ "$tag" = ag ]; then c=3; fi
  python agreement.py "$tag" mdft1 circle sphere torus klein --adapter adapt1 --strength "$c"
  python agreement.py "$tag" edft1 mobius --adapter edgecal1 --strength "$c"
  python agreement.py "$tag" flow8R lorenz --strength "$c"
  python flow_test.py "$tag" --output "lorenz_$tag.csv"
  python score.py "$tag" --n 128
  python disk.py "$tag" --n 256
  python partition.py "${tag}_cal" $names
  python sparse.py "${tag}_cal"
done
src=(split8/local split1008/local split3008/local flow8R)
for j in 0 1 2 3; do
  for c in 0 1; do
    python risk_fit.py "risk$j/r$c" "${src[$j]}" lorenz --strength "$c"
  done
  python flow_test.py "risk$j/r0" "risk$j/r1" --output "risk$j/flow.csv"
done
for c in 0 1; do
  for name in circle sphere torus klein; do
    python risk_fit.py "riskS/r$c" mdft1 "$name" --strength "$c"
  done
  python risk_fit.py "riskS/r$c" edft1 mobius --strength "$c"
  python score.py "riskS/r$c" --n 128
  python disk.py "riskS/r$c" --n 256
done
```

结果中的 `base` 为 v7，`local` 为图引导，`cvel` 追加往返微调，`calibrated` 保留原切换时刻，`timescale` 采用局部时刻。`ar1` 至 `ar3` 是自动选 K 且无 MDS 对齐的对照。`paired`、`plainU2` 和 `plainU3` 只改变去噪抽样，`align1` 至 `align3` 只加 MDS 对齐。`mdft1` 至 `mdft3` 同时使用 MDS 对齐和独立去噪抽样，`adapt1` 至 `adapt3` 为相应的校准模型。

[重建与接缝](results/geometry.csv) · [候选域检查](results/domains.csv) · [割线与三图一致性](results/compatibility.csv) · [区间细分](results/pairs.csv) · [生成](results/generation.csv) · [场数据](results/fields.csv) · [跨时间分布](results/field_probe.csv) · [Lorenz](results/lorenz.csv) · [时间序列](results/series.csv)
