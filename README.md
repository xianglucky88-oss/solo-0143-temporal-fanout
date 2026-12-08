# Temporal Fanout

时序 GNN 邻居采样与局部聚合。供时序图学习系统构造可重复邻域批。可将返回的局部层图交给外部 GNN，或使用库中等权均值聚合得到种子向量。

## 构建与样例

使用 Linux 和 Python 3.11.2。库只依赖 Python 标准库，从仓库根目录可直接导入 `temporalfanout`。

```bash
python3 --version
python3 -m compileall -q temporalfanout scripts
python3 -B -m scripts.verify
```

`scripts.verify` 默认运行全部 13 个有界工作流（原 10 个修订/采样检查加 `recency`、`unbiased`、`delivery`）并输出 JSON；也可 `python3 -B -m scripts.verify recency` 单独运行。

容器构建会确认 Python 补丁版本并编译字节码。容器默认执行全部可重放工作流并输出 JSON。

```bash
docker build -t temporal-fanout .
docker run --rm --network none temporal-fanout
```

## 嵌入 Python 程序

```python
from temporalfanout import BatchLoader, Context, Fanouts, Sampler
from temporalfanout.fixtures import temporal_fixture

graph, features = temporal_fixture()
sampler = Sampler(graph, Fanouts((2, 1)), seed=4)
loader = BatchLoader(sampler, features)
for batch in loader.run([Context(10, 5), Context(50, 1), Context(10, 6)], 2):
    print(batch.counts, batch.vectors)
```

## 近期优先的无偏抽样（recency 模式）

默认 `mode="uniform"` 保持原行为：合法边等概率无放回抽取、抽中邻居等权聚合。需要近期优先时显式选择 `mode="recency"`（别名 `"recent"`，或传入 `RecencyPolicy(strength=...)` / `RecencySampler`）：

```python
from temporalfanout import Sampler, Fanouts, Context, embed, RecencySampler
from temporalfanout.fixtures import recency_fixture

graph, features, roots = recency_fixture()
sampler = RecencySampler(graph, Fanouts((2, 2)), seed=4, strength=2.0)
sample = sampler.sample([Context(1, 100)])
vectors = embed(sample, features)  # recency 块自动使用 1/(N*pi) 的 HT 加权均值
```

设计与核对契约：

- **同预算无放回**：每跳仍只抽取 `min(预算, 合法事件数)` 个 CSR 候选位置；候选范围仍是严格早于当前截点的边，下一跳上下文沿用抽中边的事件时刻；同邻居同时间的并行边各自占用独立 CSR 位置并携带独立概率与权重。
- **近期单调概率**：以窗口内归一化时间 `r∈[0,1]` 构造分数 `1 + strength·r`，经上限校准得到满足 `0<π_i≤1`、`Σπ=k` 的入样概率；用单个种子相位的系统网格实现该固定大小设计。超预算且含不同时刻事件时，最新事件的 `π` 严格大于最早事件，所有合法事件 `π>0`。
- **可核对的无偏聚合**：recency 模式的 `embed` 对每层使用 Horvitz–Thompson 邻域均值 `(1/N)·Σ_{i∈S} y_i/π_i`（`math.fsum` 求和），其单跳与两跳期望（含库内逐跳前沿重展开与自身混合结构）等于同一严格因果全邻域参考；`scripts.verify unbiased` 用相位分布枚举逐场景运行生产聚合，实测每分量误差约 `1e-16`（规格阈值 `1e-10`）。
- **脱离原图的交付审计**：`SampledGraph` 自带 `neighborhoods`（每个目标邻域的完整候选位置、全部 `π`、选中集合）与 `blocks[*].event_audits`（每个入样事件的 `inclusion_probability`、`neighborhood_size`、`budget`、`ht_weight` 及事件身份）。消费者无需图对象即可查询并用 `temporalfanout.reproduce_vectors(sample, features)` 或 `sample.audit.reproduce(features)` 重现内置聚合；`delivery_json(sample)` 输出可 JSON 序列化的完整交付。
- **可重放与批/序无关**：随机子流仍由 `blake2b(seed:depth:node:cutoff)` 决定，同一根与截点在同种子下逐跳结果一致；按批切分、根顺序或重复根不改变任一上下文的选中事件与输出。`BatchLoader`、`RevisionView.loader`、`BatchReplay` 均接受 `mode`/`recency_strength`，分页游标请求键包含模式。
- **均匀模式继续可用**：`mode="uniform"`（默认）走原 `draw.choose` 随机流与等权 `mean_vectors` 路径，既有工作流输出逐值不变。

`python3 -B -m scripts.verify recency|unbiased|delivery` 分别覆盖概率序与频率、期望无偏性、交付重建。

## 工作流

| 入口 | 结果 | 边界 |
| --- | --- | --- |
| `TemporalGraph.build` | 乱序输入按节点和时间形成稳定窗口 | 拒绝未知节点，严格截点剔除同时间边 |
| `Sampler.sample` | 固定种子复现逐跳采样且不访问未来边 | 度数为零及预算为零时保留种子映射 |
| `Sampler.sample` | 共享节点可因不同截止时间产生独立局部节点 | 重复输入根复用局部 ID 并保留原输入位置 |
| `embed` | 从外层向内层聚合得到按种子排列的向量 | 缺少任一被采样节点特征时拒绝整个批次 |
| `BatchLoader.run` | 同一个种子上下文在不同批尺寸下得到相同向量 | 非法批尺寸拒绝，空输入返回零批 |

`python3 -B -m scripts.verify <workflow>` 可独立运行一个工作流。完整接口、数据契约和验证边界见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。独立测试套件暂缓，仓库提供生产接口的有界工作流检查。

### 快照隔离与时态回放

```python
from temporalfanout import BatchReplay, Context, Edge, EdgeUpdate, Fanouts, FeatureUpdate, TemporalLedger

ledger = TemporalLedger([10, 20], feature_width=1, retain=2)
view = ledger.commit(expected=0, edges=[EdgeUpdate("transfer", Edge(10, 20, 2))],
                     features=[FeatureUpdate(10, 0, (1,)), FeatureUpdate(20, 0, (3,))])
reader = BatchReplay(view, [Context(10, 4), Context(10, 5)], Fanouts((1,)))
page = reader.read(page_size=1, batch_size=1)
ledger.commit(expected=view.revision, edges=[EdgeUpdate("transfer", None)])
remaining = reader.read(page_size=1, batch_size=1, cursor=page.next_cursor)
```

修订同时包含事件边与特征，失败不发布部分改动。查询使用严格早于 `cutoff` 的边和特征版本。`retain` 约束可查询的历史索引，已取得的视图仍可使用。页游标绑定当前进程的修订视图、根序列及采样配置。
