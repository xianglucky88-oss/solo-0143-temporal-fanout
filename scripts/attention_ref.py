"""Independent scalar reference for the age-binned attention contract.

This module is deliberately written as a straightforward from-the-spec
implementation with plain loops and naive summation.  It does not import
:mod:`temporalfanout.attention`; the verification script compares the
production engine against the numbers produced here for the *same*
:class:`~temporalfanout.sampled.SampledGraph`.
"""

import math


def bin_index(age, boundaries, ownership):
    """Boundary assignment: ``upper`` puts an exact boundary in the higher bin
    (equivalent to bisect_right); ``lower`` puts it in the lower bin
    (bisect_left)."""
    if ownership == 'upper':
        i = 0
        while i < len(boundaries) and boundaries[i] <= age:
            i += 1
        return i
    if ownership == 'lower':
        i = 0
        while i < len(boundaries) and boundaries[i] < age:
            i += 1
        return i
    raise ValueError(ownership)


def select_versions_independent(history, contexts):
    """Strict as-of selection implemented directly on the history tables."""
    from bisect import bisect_left

    leaves, keys = [], []
    for context in contexts:
        ticks, values = history._histories.get(context.node, ((), ()))
        pos = bisect_left(ticks, context.cutoff) - 1
        if pos < 0 or values[pos] is None:
            raise ValueError('missing feature')
        leaves.append(tuple(float(v) for v in values[pos]))
        keys.append((context.node, ticks[pos]))
    return leaves, keys


def reference_attention(sampled, times, leaves, keys, labels, boundaries,
                        ownership='upper', biases=None, self_weight=0.5,
                        reduction='mean'):
    """Compute reference vectors, loss and analytic gradients.

    ``times`` is the CSR event-time tuple indexed by ``edge_positions``.
    ``leaves``/``keys`` are the per-context selected leaf vectors and version
    keys.  Returns a plain dict.
    """
    contexts = sampled.contexts
    blocks = sampled.blocks
    m = len(contexts)
    layers = len(blocks)
    width = len(leaves[0])
    roots = sampled.root_ids
    r_count = len(roots)
    bin_count = len(boundaries) + 1
    if biases is None:
        biases = [[0.0] * bin_count for _ in range(layers)]
    labels = [tuple(float(v) for v in label) for label in labels]
    leaves = [tuple(float(v) for v in vector) for vector in leaves]

    def factor():
        if reduction == 'mean':
            return 1.0 / (r_count * width)
        if reduction == 'sum':
            return 1.0
        if reduction in ('root', 'root_mean'):
            return 1.0 / r_count if r_count else 0.0
        raise ValueError(reduction)

    loss_factor = factor()

    # ---------------- forward (outermost block first) ----------------
    state = [list(vector) for vector in leaves]
    caches = [None] * layers
    all_weights = [None] * layers
    all_ages = [None] * layers

    for layer in range(layers - 1, -1, -1):
        block = blocks[layer]
        new_state = [row[:] for row in state]
        layer_cache = [None] * len(block.targets)
        weight_rows = []
        age_rows = []
        for row_index, target in enumerate(block.targets):
            start = block.offsets[row_index]
            end = block.offsets[row_index + 1]
            neighbors = block.neighbors[start:end]
            positions = block.edge_positions[start:end]
            ages = [int(contexts[target].cutoff - times[int(p)]) for p in positions]
            bin_ids = [bin_index(age, boundaries, ownership) for age in ages]
            age_rows.append(tuple(ages))
            parent = state[target]
            degree = len(neighbors)
            if degree == 0:
                new_state[target] = parent[:]
                weight_rows.append(())
                continue
            children = [state[n] for n in neighbors]
            logits = []
            for k in range(degree):
                dot = 0.0
                for d in range(width):
                    dot += parent[d] * children[k][d]
                logits.append(dot + float(biases[layer][bin_ids[k]]))
            peak = max(logits)
            exponentials = [math.exp(z - peak) for z in logits]
            denominator = sum(exponentials)
            weights = [value / denominator for value in exponentials]
            pooled = []
            for d in range(width):
                acc = 0.0
                for k in range(degree):
                    acc += weights[k] * children[k][d]
                pooled.append(acc)
            output = [self_weight * parent[d] + (1.0 - self_weight) * pooled[d]
                      for d in range(width)]
            new_state[target] = output
            layer_cache[row_index] = (target, tuple(neighbors), tuple(bin_ids),
                                      tuple(weights), children, parent)
            weight_rows.append(tuple(weights))
        caches[layer] = layer_cache
        all_weights[layer] = tuple(weight_rows)
        all_ages[layer] = tuple(age_rows)
        state = new_state

    vectors = tuple(tuple(state[local]) for local in roots)
    sse = 0.0
    for p, local in enumerate(roots):
        for d in range(width):
            diff = vectors[p][d] - labels[p][d]
            sse += diff * diff
    loss = sse * loss_factor

    # ---------------- backward ----------------
    upstream = [[0.0] * width for _ in range(m)]
    seed = 2.0 * loss_factor
    for occurrence, local in enumerate(roots):
        for d in range(width):
            upstream[local][d] += seed * (vectors[occurrence][d] - labels[occurrence][d])

    bias_grads = [[0.0] * bin_count for _ in range(layers)]
    for layer in range(layers):
        downstream = [[0.0] * width for _ in range(m)]
        block = blocks[layer]
        for row_index, target in enumerate(block.targets):
            go = upstream[target]
            entry = caches[layer][row_index]
            if entry is None:
                for d in range(width):
                    downstream[target][d] += go[d]
                continue
            _, neighbors, bin_ids, weights, children, parent = entry
            degree = len(neighbors)
            grad_pooled = [(1.0 - self_weight) * go[d] for d in range(width)]
            grad_parent = [self_weight * go[d] for d in range(width)]
            grad_weight = []
            for k in range(degree):
                acc = 0.0
                for d in range(width):
                    acc += grad_pooled[d] * children[k][d]
                grad_weight.append(acc)
            weighted = 0.0
            for k in range(degree):
                weighted += weights[k] * grad_weight[k]
            for k in range(degree):
                grad_logit = weights[k] * (grad_weight[k] - weighted)
                bias_grads[layer][bin_ids[k]] += grad_logit
                neighbor = neighbors[k]
                for d in range(width):
                    downstream[neighbor][d] += (
                        weights[k] * grad_pooled[d] + grad_logit * parent[d]
                    )
                    grad_parent[d] += grad_logit * children[k][d]
            for d in range(width):
                downstream[target][d] += grad_parent[d]
        upstream = downstream

    context_grads = [tuple(row) for row in upstream]
    version_grads = {}
    for i, key in enumerate(keys):
        bucket = version_grads.setdefault(key, [0.0] * width)
        for d in range(width):
            bucket[d] += context_grads[i][d]

    return {
        'vectors': vectors,
        'loss': loss,
        'sse': sse,
        'bias_gradients': tuple(tuple(row) for row in bias_grads),
        'context_gradients': tuple(context_grads),
        'feature_gradients': {key: tuple(values) for key, values in version_grads.items()},
        'weights': all_weights,
        'ages': all_ages,
    }


def max_abs_diff(a, b):
    """Max absolute difference over nested tuples/lists/dicts of numbers."""
    if isinstance(a, dict) or isinstance(b, dict):
        keys = set(a) | set(b)
        return max((max_abs_diff(a.get(k), b.get(k)) for k in keys), default=0.0)
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        return max((max_abs_diff(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    return abs(float(a) - float(b))
