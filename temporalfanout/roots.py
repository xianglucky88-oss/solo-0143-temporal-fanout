from .context import Context


def map_roots(graph, table, contexts):
    local = []
    for context in contexts:
        if not isinstance(context, Context):
            raise ValueError('roots must be Context values')
        graph.require(context.node)
        local.append(table.add(context))
    return tuple(local)
