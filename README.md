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

### 时序约束的汇合路径特征

逐跳邻查返回邻边；`temporalfanout.confluence` 在冻结修订上交付两条两跳路径汇合同一终点的特征。调用方按路径槽位指定四个互不相同的关系：

```python
from temporalfanout import (
    Context, EdgeUpdate, FeatureUpdate, RelationPattern, TemporalLedger,
    ConfluenceReplay, confluence_vectors,
)

# 根 1；甲中间 2；乙中间 3；汇合终点 4
ledger = TemporalLedger([1, 2, 3, 4], feature_width=2, retain=8)
view = ledger.commit(expected=0, edges=[
    EdgeUpdate('jia_first', Edge(1, 2, 40, 'jia_first')),  # 甲首：最新
    EdgeUpdate('yi_first',  Edge(1, 3, 30, 'yi_first')),    # 乙首
    EdgeUpdate('yi_last',  Edge(3, 4, 20, 'yi_last')),    # 乙末
    EdgeUpdate('jia_last', Edge(2, 4, 10, 'jia_last')),     # 甲末：最早
], features=[
    FeatureUpdate(4, 0, (10.0, 1.0)),   # 起点前基线
    FeatureUpdate(4, 10, (20.0, 3.0)),
    FeatureUpdate(4, 25, (40.0, 5.0)),
])

pattern = RelationPattern('jia_first', 'jia_last', 'yi_first', 'yi_last')
roots = [Context(1, 50)]

# 一次性按根取向量（根次序与重复项保留）
vectors = confluence_vectors(view, roots, pattern)
# => ((20.0, 3.0),)

# 或像 BatchReplay 一样分页续读，游标绑定修订与查询
reader = ConfluenceReplay(view, roots, pattern)
page = reader.read(page_size=1, batch_size=1)
rest = reader.read(page_size=1, batch_size=1, cursor=page.next_cursor) if page.next_cursor else None
```

匹配契约：根、两个中间点、终点两两互异；四个边位置分别匹配调用方指定的四种不同关系；四边时间均严格小于截点，并满足
`甲首 > 乙首 > 乙末 > 甲末`。每个终点在多条候选证据中取**最晚完成（最大边时刻）、再最早开始（最小边时刻）**的一条。

特征计算：对每个选中终点，取其 `FeatureHistory` 在左闭右开区间
`[最早边时刻, 最晚边时刻)` 内按各特征版本生效时长加权的平均向量，减去该终点开始前（严格早于起点的最新版本）基线；各终点差值再按终点等权合并。无根汇合时返回宽度一致的零向量；任一选中终点缺失基线，或区间内存在正时长未覆盖/删除空档，整批抛出 `ValueError`（`ConfluenceRejected`）。

关系就是 `Edge` 的可选第四字段 `relation`（也接受 `kind=`/`rel=`/`type=`/`label=` 别名）；关系事件可经 `TemporalLedger.commit` 登记、以同一 `event_id` 更正、以 `EdgeUpdate(event_id, None)` 撤销。不带关系的旧边 `relation is None`，`TemporalGraph.candidates` 的原邻查语义不变。`ConfluenceReplay` 的分页/切批不改变结果，游标拒绝绑定到不同修订或模式；`python3 -B -m scripts.verify confluence` 运行有界工作流检查。
