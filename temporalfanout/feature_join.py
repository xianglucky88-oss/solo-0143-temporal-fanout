def join_features(contexts, table):
    by_node = {node: table.get(node) for node in dict.fromkeys(context.node for context in contexts)}
    return {i: by_node[context.node] for i, context in enumerate(contexts)}
