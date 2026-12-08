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

## 可训练的年龄注意力聚合

`embed` 对同一父上下文的采样边做等权均值。`temporalfanout.attention` 在**冻结修订**（`RevisionView` 的图与 `FeatureHistory`）上交付可训练的年龄档注意力，采样与逐跳严格截点完全沿用 `Sampler` 既有语义，不修改任何既有工作流。

每条采样边 `e` 在其所属父上下文行内做 softmax（并行边作为各自条目分别参与）：

```
age(e)      = 父上下文 cutoff - 边事件时刻
bin(e)      = AgeBins(boundaries, boundary).bin_of(age)   # 档界与边界归属由调用方给定
logit(e)    = dot(h_parent, h_child) + bias[layer][bin(e)]
weight(e)   = softmax(同一父行内各边 logit)
pooled      = Σ_e weight(e) * h_child
output      = self_weight * h_parent + (1 - self_weight) * pooled
```

无邻边的父行原样回传自身向量；`self_weight` 默认 `0.5`，与 `embed` 的混合语义一致。层数与 `Fanouts.sizes`（即 `SampledGraph.blocks` 的深度顺序）对齐，`biases[l]` 是第 `l` 层每个年龄档一个标量偏置。

整组根按**每次出现的输入位置**与各自标签计算 MSE（默认 `reduction='mean'`，按根×维度取均；另支持 `'sum'`、`'root'`）。重复根共用局部向量但监督分别计入；反向传播返回：

- `result.bias_gradients`：各层年龄档偏置梯度，形状与 `biases` 一致；
- `result.feature_gradients`：被选中物理特征版本的梯度，键为 `(node, effective_time)`（普通 `FeatureTable` 为 `(node, None)`）；同一物理版本被多个上下文或多个微批使用时，贡献已合计；
- `result.vectors` / `result.loss` / `result.context_gradients` / `result.weights` / `result.selected_versions` 等明细；结果对象也可按 `(vectors, loss, bias_gradients, feature_gradients)` 解包。

```python
from temporalfanout import (
    TemporalLedger, EdgeUpdate, FeatureUpdate, Context, Edge, Fanouts, AgeBins,
)

ledger = TemporalLedger([10, 20, 30], feature_width=2, retain=8)
view = ledger.commit(
    expected=0,
    edges=[EdgeUpdate('e1', Edge(10, 20, 1)),
           EdgeUpdate('e2', Edge(10, 20, 3)),
           EdgeUpdate('e3', Edge(20, 30, 2))],
    features=[FeatureUpdate(10, 0, (2.0, 0.0)),
              FeatureUpdate(20, 0, (0.0, 2.0)),
              FeatureUpdate(30, 0, (4.0, 2.0))],
)
roots = [Context(10, 5), Context(10, 5)]          # 重复根：同向量，监督分别计入
labels = [(1.0, 1.0), (2.0, 0.0)]
bins = AgeBins((1, 3), boundary='upper')         # 边界值归入较高档；'lower' 归入较低档
biases = [[0.0, 0.1, -0.1]] * 2                  # 2 个跳层 × 3 个档

result = view.attention(roots, labels, Fanouts((2, 1)), bins,
                        seed=4, biases=biases, microbatch_size=1)
result.vectors             # 按根出现顺序排列的向量
result.loss                # 整组 MSE
result.bias_gradients      # 各层年龄偏置梯度
result.feature_gradients   # {(node, effective): 梯度向量}，同版本贡献已合计
```

固定同一次采样结果做独立参考比对时，可直接使用低层入口：

```python
from temporalfanout import Sampler, attention_loss_and_gradients
sample = Sampler(view.graph, Fanouts((8, 8)), seed=4).sample(roots)
out = attention_loss_and_gradients(
    sample, view.features, labels, bins, biases, graph=view.graph)
```

`AttentionTrainer(view, fanouts, bins, ...).evaluate(roots, labels, microbatch_size=k)`（或 `view.attention(..., microbatch_size=k)`）按连续位置切微批并按整组归一化累积，`k=None/1/2/...` 的向量、损失与梯度一致。验收检查（独立标量参考 1e−8、有限差分梯度率 1e−6、微批不变、并行边与边界归属、严格版本截点、重复根与版本合计）运行：

```bash
python3 -B -m scripts.verify_attention
# 或经既有注册表：python3 -B -m scripts.verify attention
```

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
