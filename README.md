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

## 驻站历史的联邦扇出

边事件和特征记录保存在各自站点，不需要先汇集成一份历史视图。每个站点公布归属节点及各修订的历史范围（`VersionCoverage(start, horizon)`），调用方逐站钉选版本；多跳邻域跨站时由联邦路由到邻居归属站，原始记录不出站，只回传采样句柄与所需特征向量。

```python
from temporalfanout import Context, Edge, EdgeUpdate, Fanouts, FeatureUpdate
from temporalfanout import DataSite, Federation

nodes = (10, 20, 30, 40)
alpha = DataSite('alpha', [10, 40], nodes, feature_width=1, min_tick=-1, initial_horizon=10)
beta = DataSite('beta', [20, 30], nodes, feature_width=1, min_tick=-1, initial_horizon=10)
alpha.commit(expected=0, as_of=9,
             edges=[EdgeUpdate('a0', Edge(10, 20, 3))],
             features=[FeatureUpdate(10, -1, (1.,)), FeatureUpdate(40, -1, (7.,))])
beta.commit(expected=0, as_of=9,
            edges=[EdgeUpdate('b0', Edge(20, 30, 2))],
            features=[FeatureUpdate(20, -1, (3.,)), FeatureUpdate(30, -1, (5.,))])

# 逐站选定修订；未知或已淘汰修订在此处直接拒绝
federation = Federation([alpha, beta], selection={'alpha': 1, 'beta': 1})
for batch in federation.loader(Fanouts((2, 1)), seed=4).run([Context(10, 9), Context(10, 4)], 2):
    for result in batch.results:
        if result.available:
            print(result.root, result.vector)
        else:
            print(result.root, '暂不可用:', result.kind, result.reason)
```

同一节点在批内带不同截点时保留各自的时态上下文；站点离线或钉选修订的视界无法覆盖某截点时，只有缺少必要历史资料的根被标记为暂不可用，同批其余根照常交付，恢复后同配置结果一致。与把同组修订汇集成完整视图（`federation.merged_baseline()`）相比，相同查询配置和种子下根向量逐分量绝对误差不超过 1e−10。

`python3 -B -m scripts.verify federation` 运行联邦的五个有界工作流（数值等价、跨站多跳、离线隔离、版本与视界、批切分）。
