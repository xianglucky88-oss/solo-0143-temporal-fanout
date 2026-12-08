# Temporal Fanout

时序 GNN 邻居采样与局部聚合。供时序图学习系统构造可重复邻域批。可将返回的局部层图交给外部 GNN，或使用库中等权均值聚合得到种子向量。

## 构建与样例

使用 Linux 和 Python 3.11.2。库只依赖 Python 标准库，从仓库根目录可直接导入 `temporalfanout`。

```bash
python3 --version
python3 -m compileall -q temporalfanout scripts
python3 -B -m scripts.verify
```

容器构建会确认 Python 补丁版本并编译字节码。容器默认执行五个可重放的工作流并输出 JSON。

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

### 首次有向连边的带标签训练批

`FirstEdgeBatchLoader`（或函数 `deliver_first_edge_batch`）分别绑定**预测修订**与**标签核验修订**，按 `(source, cutoff, window_length, watermark)` 交付一个首连预测训练批。两个修订用途隔离：预测修订只决定候选集合与源/候选向量，标签核验修订只决定标签与不可监督标记。

```python
from temporalfanout import (
    TemporalLedger, Edge, EdgeUpdate, FeatureUpdate,
    FirstEdgeBatchLoader, FirstEdgeQuery,
)

nodes = (1, 2, 3, 4, 5, 6, 7)
pred = TemporalLedger(nodes, feature_width=2)
pred_view = pred.commit(expected=0,
    edges=[EdgeUpdate('p12', Edge(1, 2, 1)), EdgeUpdate('p13', Edge(1, 3, 8))],
    features=[FeatureUpdate(n, 0, (float(n), 1.0)) for n in nodes])

label = TemporalLedger(nodes, feature_width=2)
label_view = label.commit(expected=0,
    edges=[EdgeUpdate('late14', Edge(1, 4, 6)),   # 补录截点前同向边 -> 不可监督
           EdgeUpdate('win15', Edge(1, 5, 10)),   # 窗口左闭：cutoff 时刻算正
           EdgeUpdate('win16', Edge(1, 6, 12)),
           EdgeUpdate('end17', Edge(1, 7, 15))],  # 窗口右开：cutoff+5 排除
    features=[FeatureUpdate(n, 0, (float(n), 1.0)) for n in nodes])

loader = FirstEdgeBatchLoader(pred_view, label_view, seed=123, negative_count=2)
batch = loader.deliver(FirstEdgeQuery(source=1, cutoff=10, window_length=5, watermark=15))
# batch.candidate_nodes == (4, 5, 6, 7)（2、3 已有截点前同向边，源 1 除外）
# batch.unsupervised_nodes == (4,)；batch.positive_nodes == (5, 6)
# batch.negative_pool_nodes == (7,)；batch.negative_candidate_count == 1
# batch.inclusion_probability == 1.0（请求 2 但池仅 1，无放回取 min）
```

契约要点：

- 候选 = 预测修订已知节点中，除源外、且在预测修订内严格早于 `cutoff` 未与源建立同向边的节点；候选按节点 ID 稳定排序。
- 源与候选向量取预测修订中严格早于 `cutoff` 的最新特征版本（恰好等于 `cutoff` 的版本排除），缺失或宽度不一致拒绝整批。
- 标签窗口为 `[cutoff, cutoff + window_length)`；水位作为排他覆盖前沿，`watermark >= cutoff + window_length` 才算覆盖整个窗口。覆盖后，合格候选中在窗口内发生首次同向连边的全部标正；其余具备完整观测且仍未首连的候选进入负例池，按种子无放回抽取 `negative_count` 个负例（缺省抽取全池）。
- 负标签以完整观测且仍未首连为前提；水位不足时不产生负例（`coverage_complete=False`，无见证边的候选为 `unobserved`），传 `strict_coverage=True` 则抛 `LabelWindowNotCovered`。
- 标签修订若补录截点前同向边，对应候选标记 `unsupervised`，但 `candidates` 的预测集合与 `source_vector`/`candidate_vectors` 保持预测修订结果并可复核。
- 结果暴露 `negative_candidate_count`（负例池大小）、`negative_count`（实际交付负例数）与 `inclusion_probability = drawn / pool_size`；概率与向量可与独立参考按 `1e-10` 绝对误差比对。同一查询在相同种子下可复现，且不随边/节点输入顺序、提交顺序或分批方式变化。
- 除 `TemporalLedger` 快照（`RevisionView`）外，也接受 `FirstEdgeRevision(nodes, edges, features)` 原始束、`TemporalLedger` 本身或 `(nodes, edges, features)` 元组；关键词别名如 `num_negatives`、`horizon`、`label_watermark`、`rng_seed` 均被接受。独立检查：`python3 -B -m scripts.verify first_edge` 与 `python3 -B -m unittest discover -s tests`。
