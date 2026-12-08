# Temporal Fanout 项目规格

## 使用者与输入

供时序图学习系统构造可重复邻域批。可将返回的局部层图交给外部 GNN，或使用库中等权均值聚合得到种子向量。

## 核心实体

- 有向带时间的边
- CSR 邻接索引
- 种子节点与截点
- 局部节点时间上下文
- 分层邻接块
- 节点特征
- 种子向量批

## 行为与边界

- 节点和时间使用整数。每行邻接边按时间和邻居 ID 排序。截点是严格上界，候选边时间必须小于当前上下文的截点，下一跳沿边时间继续收紧。
- 每跳从合法边中无放回采样。随机子流由总种子、跳数、节点和截点决定。图中平行边作为各自的候选，采样顺序按原索引位置稳定。
- 局部节点以节点加截点去重。不同截点保留不同上下文。重复根沿用局部 ID，返回时保留输入顺序和重复位置。每层目标连同邻居进入下一层，支持聚合中的自向量。
- 特征必须有限且统一维度，所需节点缺特征则本批拒绝。反向应用各层，平均聚合邻居后按 self_weight 混合根自身向量，孤点保持自身特征。
- 批读取按给定大小顺序流式产生，单个根的采样随机性与切批方式独立。重复根可能影响不同批的共享计数，根输出仍对应同一局部语义。

## 职责

- `graph` 负责构建并查询按时间排列的稀疏邻接索引。
- `sampling` 负责截点约束、随机子流、无放回抽样与逐跳扩展。
- `mapping` 负责时态上下文、根次序及局部层图。
- `aggregation` 负责特征连接、逐层均值和根向量回读。
- `runtime` 负责批次和采样计数。

## 工作流与验证

| ID | 接口 | 成功结果 | 拒绝或边界 |
| --- | --- | --- | --- |
| `index` | `TemporalGraph.build` | 乱序输入按节点和时间形成稳定窗口 | 拒绝未知节点，严格截点剔除同时间边 |
| `fanout` | `Sampler.sample` | 固定种子复现逐跳采样且不访问未来边 | 度数为零及预算为零时保留种子映射 |
| `remap` | `Sampler.sample` | 共享节点可因不同截止时间产生独立局部节点 | 重复输入根复用局部 ID 并保留原输入位置 |
| `aggregate` | `embed` | 从外层向内层聚合得到按种子排列的向量 | 缺少任一被采样节点特征时拒绝整个批次 |
| `partition` | `BatchLoader.run` | 同一个种子上下文在不同批尺寸下得到相同向量 | 非法批尺寸拒绝，空输入返回零批 |

每个工作流由 `.project-runtime.json` 中的命令以实际公开接口执行，并输出结构化观察值。`compileall` 检查字节码构建。独立测试套件暂缓。

## 近期优先抽样与概率交付（recency 模式）

- `Sampler(graph, fanouts, seed=0, mode='uniform')` 的 `mode` 取 `uniform`（默认，原行为）或 `recency`（别名 `recent`；亦可传入 `RecencyPolicy` 实例或使用 `RecencySampler`）。`recency_strength`（默认 2.0，有限非负）控制时间倾斜；非法模式或强度拒绝。
- 两种模式都沿用按跳 `min(预算, 合法边数)` 的无放回预算、严格截点（候选时间小于当前上下文 cutoff）以及下一跳 `Context(邻居, 抽中边时间)`；CSR 中同邻居同时间的并行边是不同偏移位置，各自独立参与并保留独立审计记录。
- recency 设计为固定大小 WOR 系统网格设计：按窗口归一化时间构造正分数 `1 + strength·r`，校准出 `0 < π_i ≤ 1`、`Σπ_i = k` 的入样概率向量，再由 `random_for(seed, depth, context)` 的单个 `random()` 相位映射 `U+j` 网格。邻域超预算且存在不同时刻时，最新事件 `π` 严格大于最早事件，所有合法事件 `π > 0`；同时间并行事件概率相等。
- recency 块的 `LayerBlock.weighted=True` 且携带与边对齐的 `probabilities` 与 `weights=1/(N·π)`；`embed` 对加权块使用 `weighted_mean_vectors`（`fsum`）计算 HT 邻域均值 `(1/N)Σ y_i/π_i`，自身混合与孤点规则不变。各跳预算为正、特征齐全时，单跳与两跳输出的设计期望等于同一严格因果全邻域（大预算 uniform 参考），逐分量误差不超过 `1e-10`（仓库枚举检查实测 `≤ 5e-16`）。
- 交付结果 `SampledGraph.neighborhoods` 为每个展开的目标邻域给出 `NeighborhoodAudit`（depth、target Context、size=N、budget=k、mode、全部候选 positions/probabilities、selected 及选中概率）；`LayerBlock.event_audits`/`SampledGraph.records()` 为每条入样事件给出 `EventAudit`（事件身份、`inclusion_probability`、`neighborhood_size`、`budget`、`ht_weight`）。`AuditTrail`（`sample.audit`）支持按 `(node, cutoff, depth)` 查询；`reproduce_vectors(sample, features)` 与 `AuditTrail.reproduce` 仅依赖交付结果和特征表重现内置聚合；`delivery_payload`/`delivery_json` 提供 JSON 交付。
- 同种子结果按 `(seed, depth, node, cutoff)` 可重放；根顺序、批次切分尺寸与重复根不改变任一上下文的选中事件和输出向量。`BatchLoader` 经由 Sampler 选择模式；`RevisionView.loader` 与 `BatchReplay` 透传 `mode`/`recency_strength`，回放游标请求键包含模式。
- 新增有界工作流 `recency`（概率序、800 种子频率核对、重放/批/序不变、均匀模式一致、审计查询）、`unbiased`（相位分布枚举的单跳/两跳期望对全邻域参考 `≤1e-10` 加 2000 种子蒙特卡洛健全性）、`delivery`（JSON 交付与仅靠交付字段的独立重建），命令登记于 `.project-runtime.json`。

## 图和特征的原子修订及绑定快照的回放

- `RevisionView.loader` 执行按根上下文读取特征。各根按自身窗口选择特征。边界为排除恰好等于 cutoff 的版本。
- `TemporalLedger.commit` 执行迟到修正的读者隔离。新旧读者得到各自修订的聚合结果。边界为旧读者不得看到新内容。
- `TemporalLedger.commit` 执行边撤回失败时保留整批状态。保持原修订及邻接表。边界为陈旧提交或无效特征使整批失败。
- `BatchReplay.read` 执行历史视图分页续读。旧视图可继续剩余页且向量保持一致。边界为游标拒绝绑定到不同的修订或查询。
- `FeatureHistory.get_for` 执行特征删除的时间边界。删除时刻可读旧值，严格之后拒绝缺失。边界为旧快照仍保留历史特征。
