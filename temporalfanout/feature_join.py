def join_features(contexts, table):
    lookup = getattr(table, 'get_for', None)
    if lookup is not None:
        by_context = {context: lookup(context) for context in dict.fromkeys(contexts)}
        return {index: by_context[context] for index, context in enumerate(contexts)}
    by_node = {node: table.get(node) for node in dict.fromkeys(context.node for context in contexts)}
    return {i: by_node[context.node] for i, context in enumerate(contexts)}
