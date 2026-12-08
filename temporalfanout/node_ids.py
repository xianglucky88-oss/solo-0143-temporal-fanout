from types import MappingProxyType


def positions(nodes):
    ids = tuple(nodes)
    if not ids or any(type(node) is not int for node in ids) or len(set(ids)) != len(ids):
        raise ValueError('node IDs must be unique integers')
    return MappingProxyType({node: index for index, node in enumerate(ids)})
