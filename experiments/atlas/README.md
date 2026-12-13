# 图册学习实验

对应 [FORMULATION.md](../../FORMULATION.md)。每个专家的输出坐标维度固定为 $d$。训练使用观测样本和给定的 $d$，不读取流形参数、真实投影、动力学方程或人工划分的 chart 标签。解析坐标仅用于独立评测。

![Torus 和 Klein 的路由、二维坐标及切换处解码间隙](results/charts.png)

每个系统的上行为 v7，下行为近邻图引导加往返微调（`cvel`）。左列在参数矩形里显示路由，周期边要按流形的拼接规则理解。中列按专家分别平移和等比缩放二维坐标，颜色与左列对应。右列在路由边界的同一点比较两个专家的解码，四行共用对数色标。Torus 上 v7 的两个环形坐标域在新模型中被分成八个盘状区域。

## 训练

1. 从 v7 的 Phase 1 开始。使用相同的 64 维隐藏层和 query-key 门控。解析流形实验将骨干和专家的 ReLU 模块分别换成 $\beta=18$ 和 $6$ 的 Softplus。
2. 在观测上建对称 40 近邻图，边长为欧氏距离。用图最短路做最远点采样，再做五次中心更新。设 $D_{ik}$ 是点 $i$ 到中心 $k$ 的图距离，$r_i=\min_k D_{ik}$，$\delta_{ik}=(D_{ik}-r_i)/Q_{0.9}(r)$。门控交叉熵的目标正比于 $\exp(-12\delta_{ik})$。每个专家独立重建时的权重为 $\min(1,\max(0,2-6\delta_{ik}))$。这样相邻专家都收到边界附近的监督。推理时仅使用网络。
3. 固定共享编码器，训练门控、专家和共享解码器 6,000 步。同时优化逐专家和 Soft 重建、局部割线、隐藏层重建与去噪蒸馏。可选的局部多维尺度分析（MDS）用子图最短路初始化坐标方向，对齐损失的权重从 0.05 在前半程内衰减到零。
4. 解冻整个模型，再优化 6,000 步。每批几何样本一半来自边界附近。对局部坐标加长度 0.008 的随机扰动，经过 $i\to j\to i$ 的坐标变换，匹配往返前后的位置和位移。另约束同点的两次解码、重建残差的局部割线、门控分布和扩散 v 损失。独立均匀采样去噪目标可避免把边界的过采样带入生成分布。
5. 冻结图册，用带噪输入训练 5,000 步校准网络。只在编码器输出加 $(0.99-t)A(x_t,t)$。在 $t=0.99$ 校正严格为零，训练后逐元素检查干净编码。监督取训练集经验分布在高斯扰动下的条件均值，采样时无需访问训练集。每张 chart 内计算训练观测的第 $d$ 个主成分标准差，记跨专家中位数为 $s$。将 MoE 的开始时刻设为 $\max(t_{\rm global},1/(1+s))$。该规则让噪声与信号之比降到局部尺度后再启用专家。

自适应选 $K$ 时依次检查 $2d,4d,8d$。在每个扩展区域内用局部 MDS 拟合图距离，允许一个整体比例。取最差区域的相对距离残差不超过 0.10 的第一档。0.10 是实验阈值。若都失败则报告失败。

## 解析流形

固定 $K=4d$ 的实验使用 seed 1，无 MDS 对齐。v7 使用 $K=2d$。下表均按 v7 → 图册模型排列。生成列包含带噪校准及局部切换时刻。

| 系统 | Hard NRMSE | 接缝中位数 | 一阶跳变中位数 | Soft W1 | Hard W1 |
|---|---:|---:|---:|---:|---:|
| Circle | 0.01610 → 0.00043 | 0.02364 → 0.00013 | 0.4295 → 0.0032 | 0.0620 → 0.0223 | 0.0617 → 0.0222 |
| Sphere | 0.01803 → 0.00147 | 0.02580 → 0.00102 | 0.3396 → 0.0136 | 0.0546 → 0.0453 | 0.0542 → 0.0453 |
| Torus | 0.02415 → 0.00170 | 0.08137 → 0.00169 | 0.4722 → 0.0233 | 0.0810 → 0.0603 | 0.0802 → 0.0606 |
| Möbius | 0.01552 → 0.00126 | 0.02913 → 0.00075 | 0.2607 → 0.0122 | 0.0609 → 0.0533 | 0.0615 → 0.0534 |
| Klein | 0.03085 → 0.00218 | 0.05379 → 0.00141 | 0.4907 → 0.0257 | 0.0635 → 0.0457 | 0.0649 → 0.0478 |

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
- 几何改善不会自动改善生成。Torus 的 Soft W1 在图册微调后为 0.1212，校准后为 0.0807，按局部尺度切换并重新训练校准网络后为 0.0603。自适应 K 的 Circle 上，仅把去噪目标从边界偏置抽样改为独立均匀抽样，Soft W1 从 0.2923 降至 0.0265。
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
| Circle | 0.02372–0.02706 | 0.02392–0.02687 |
| Sphere | 0.04536–0.04693 | 0.04552–0.04677 |
| Torus | 0.06011–0.06346 | 0.06065–0.06589 |
| Möbius | 0.05413–0.05535 | 0.05382–0.05511 |
| Klein | 0.04486–0.04622 | 0.04689–0.04783 |

### 分离坐标对齐与去噪抽样的影响

全部使用自动选 K，固定数据、Phase 1 和每个种子内的其余随机输入。以下使用校准前权重，切换时间均取全局值。最大单点误差取 15 个模型的最坏值，按各自点云均方根半径归一化。

| 局部 MDS 对齐 | 去噪独立抽样 | 通过的 A / U 各自数量 | Hard 最大单点误差 | Circle 的 Soft W1 范围 |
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

### 独立投影与 Phase 1

[配对实验](results/independent.csv)同时改变数据生成种子、64 维投影、Phase 1、图册学习和初始采样噪声。同组内 v7 和图册模型共享完全相同的 Phase 1 权重和初始噪声。数据生成器中固定的参数轨迹不会因为更换投影而变成另一种流形。

Klein 的种子 4 暴露了邻域尺度的问题。仅凭图距离筛选，到 K16 时最差残差仍为 0.103，无法通过 0.10 的阈值。允许选 K32 后，Hard NRMSE 为 0.00757，但最差点误差达到 0.175，网格仅通过 30/32。这个模型不满足整张图都有效的要求。

另测一种多尺度规则。若 40 近邻中有至少 $d+1$ 个疑似边界点，再看这些点在 120 近邻中是否仍表现为单侧。若持续满足条件的点少于 $d+1$，改用 120 近邻生成图距离、选 K 和学习初始坐标，往返微调仍用 40 近邻。这个选择只用训练观测。采样密度不均和真实边界都可能产生单侧邻域，多尺度检验仍然可能误判。

## 迁移

PDE 使用 4,096 帧训练观测，PCA 32 维近似建图，仍在原始场上训练与评测。维度沿用 v7，固定 $K=2d$，无 MDS 对齐。图引导训练 6,000 步，往返微调 3,000 步。带噪校准网络读取按噪声标准化的训练主成分。以下均为 v7 → 图册模型，W1 包含校准。轨迹每次切换取两个端点中较大的双专家解码差，再统计中位数。通过要求两端的两位专家都在归一化误差 0.05 内。

| 系统 | K × d | Hard NRMSE | 接缝中位数 | 通过次数 / 切换次数 | Hard W1 |
|---|---:|---:|---:|---:|---:|
| KS | 4 × 2 | 0.01565 → 0.01605 | 0.07086 → 0.01434 | 1/4 → 5/5 | 0.3775 → 0.3544 |
| LO | 2 × 1 | 0.14066 → 0.16244 | 0.37669 → 0.01138 | 0/11 → 0/11 | 0.3041 → 0.2365 |
| 周期 FHN | 2 × 1 | 0.01434 → 0.00594 | 0.02678 → 0.00273 | 14/14 → 14/14 | 0.3011 → 0.2518 |
| Cylinder | 2 × 1 | 0.09829 → 0.01927 | 0.16595 → 0.01076 | 0/9 → 10/10 | 0.2989 → 0.2315 |

LO 两位专家可以同时预测错误。训练集留一近邻、验证集到训练集、测试集到训练集的归一化均方根距离分别为 0.0144、0.0311、0.0670。训练点 40 近邻局部 PCA 的第二与第一奇异值之比中位数为 0.884，周期 FHN 为 0.0116。这提示 LO 的局部厚度与跨时间漂移需要单独检查，近邻距离不能作为神经网络重建误差下界。

给四组 PDE 同时加入 MDS 对齐与独立去噪抽样（`aligned`），Hard NRMSE 依次为 0.02629、0.16239、0.00829、0.02420。这个组合在解析曲面上的改善没有普遍迁移到场数据。

Lorenz 用 16 条训练轨迹以外的 10 条轨迹评估。固定 K4D2、无 MDS 对齐的图册微调使 Hard NRMSE 从 0.02595 增至 0.03763。通过的双侧切换从 153/179 增至 630/634，切换频率也明显增加。K8D2 配合独立去噪抽样和校准（`flowTC8`），Hard NRMSE 为 0.02837，Soft 为 0.02371，Hard W1 从 0.18591 降至 0.08998。1,178 次切换中 1,164 次通过，但最差一次的双侧误差达到 0.802。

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

### 哪些误差能够靠改变路由解决

[训练观测的局部几何](results/applicability.csv)记录 1,024 个近邻块中第 $d+1$ 与第 $d$ 个奇异值的比值、图连通性和局部 MDS 残差。PDE 使用 32 维训练主成分。距离拟合通过并不保证局部厚度小，例如 LO 的两个奇异值接近，仍然能通过 MDS 残差筛选。反过来，残差大也可能来自采样稀疏或图距离失真。

[冻结模型诊断](results/coverage.csv)在每个模型自己的固定跨区边上，统计以下逐层收紧的条件。PDE 和 Lorenz 用轨迹相邻帧，时间序列用留出样本近邻边。

1. 两端各有至少一位专家重建误差不超过 0.05。
2. 两端有至少一位共同合格的专家。
3. 两端有至少两位共同合格的专家。
4. 实际入选的两位专家都能重建两端。

同时检查同一点位于两个以上候选域时，所有覆盖它的专家是否都达到误差阈值。`steps=0` 为编码器给出的坐标，`steps=20` 为冻结模型、利用目标观测逐个优化每位专家的坐标后的诊断。后者仅用于判断能否在当前解码器上找到更合适的坐标。它不参与训练和正式评测，也不能提供全局最优保证。这里统计全部轨迹帧，PDE 主表重建列至多取 1,000 帧。

LO 的图册模型在 2,000 帧中没有一帧满足第一步的单点条件。逐帧选择误差最小的专家，坐标优化前后 NRMSE 为 0.16224 和 0.16217。KS 固定路由时则从 0.01612 降到 0.01176。Weather 的 43,916 条跨区边只有 65 条两端各有合格专家，13 条有一位共同专家，0 条有两位。即使只看同点的 98 个重叠样本，仍然没有一例全部合格。

## 运行设置

按仓库的依赖和数据生成方式准备模型。解析流形在仓库根目录执行以下命令。已有权重时可直接从图册训练开始。每项实验用独立的标签保存到本目录的 out 下。

```bash
names="circle sphere torus mobius klein"
for x in $names; do python -m manifolds.run "$x" --seed 1; done
cd experiments/atlas
python learn.py local $names --factor 4 --align 0
python refine.py cvel local $names --noise .0001
python noise.py timescale cvel $names --local-time
python generate.py base cvel timescale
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

独立投影实验在仓库根目录训练基线，再从实验目录执行配对训练。省略 `--multiscale` 时仅按距离选 K，加 `--edge-aware` 使用固定 40 近邻的物理边界筛选。

```bash
root=experiments/atlas/out/general/log
for stage in phase1 phase2; do
  python -m manifolds.run klein --stage "$stage" --seed 4 --log-root "$root"
done
cd experiments/atlas
python holdout.py klein --seed 4 --edge-aware
python holdout.py klein --seed 4 --multiscale
```

PDE 与时间序列的 source 指向含对应训练数据和 v7 权重的仓库根目录。

```bash
fields="ks lo fhn_stable cylinder"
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
series="ausgrid london pedestrian solar traffic appliances etth1 ettm1 weather camel sdwpf"
python real_check.py uniform $series --source ../..
python real_refine.py keep $series --source ../.. --control-epochs 40
python applicability.py $names lorenz $fields $series --source ../..
python coverage_probe.py $fields lorenz $series --source ../..
```

结果中的 `base` 为 v7，`local` 为图引导，`cvel` 追加往返微调，`calibrated` 保留原切换时刻，`timescale` 采用局部时刻。`ar1` 至 `ar3` 是自动选 K 且无 MDS 对齐的对照。`paired`、`plainU2` 和 `plainU3` 只改变去噪抽样，`align1` 至 `align3` 只加 MDS 对齐。`mdft1` 至 `mdft3` 同时使用 MDS 对齐和独立去噪抽样，`adapt1` 至 `adapt3` 为相应的校准模型。

[重建与接缝](results/geometry.csv) · [候选域检查](results/domains.csv) · [割线与三图一致性](results/compatibility.csv) · [区间细分](results/pairs.csv) · [生成](results/generation.csv) · [场数据](results/fields.csv) · [跨时间分布](results/field_probe.csv) · [Lorenz](results/lorenz.csv) · [时间序列](results/series.csv)
