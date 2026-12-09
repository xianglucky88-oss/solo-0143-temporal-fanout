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

### 跨修订增量订正

已交付的批次可固化为 `FrozenQuery`；新修订发布后，用 `build_correction` 生成订正包（变化清单始终包含，邻接/特征载荷按需附带），再由 `IncrementalQuery` 按原请求位置返回增量结果。

```python
from temporalfanout import (Context, EdgeUpdate, Fanouts, build_correction,
                            freeze_query, IncrementalQuery)

frozen = freeze_query(view, roots, Fanouts((2, 1)), seed=7)
newer = ledger.commit(expected=view.revision, edges=[EdgeUpdate('e1', None)])
package = build_correction(view, newer, adjacency_payload=True, feature_payload=True)
for delta in IncrementalQuery(frozen, package).read():
    print(delta.position, delta.status, delta.vector, delta.hop_events)
```

- `unchanged` 根返回固化向量与逐跳事件，无需任何载荷；订正在各跳均不可见且特征版本未变时同样适用。
- `feature_corrected` 根复用旧邻接，仅读取受污染上下文的新特征，不供应邻接载荷即可完成。
- `edge_corrected` 根在新修订图上独立重采样，逐跳事件与直接查询新修订完全一致，向量按位置对齐、切批与重排不变。
- 缺少必要载荷或订正包基准与固化修订不符时明确拒绝。`scripts/verify.py incremental` 以计量读数验证部分受影响批次的字节与 CPU 均低于直接查询。
