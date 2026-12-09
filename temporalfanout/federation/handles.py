"""Opaque edge handles shared between federated sampling and site routing.

A handle encodes (site slot, local CSR offset). Handles are integers so the
existing stable, index-based sampling machinery works unchanged; their order
within one row matches the owning site's CSR order, which is also the merged
CSR order because every edge of a row lives on exactly one home site.
"""

_BASE = 1 << 64


def encode_handle(slot, offset):
    if type(slot) is not int or type(offset) is not int or slot < 0 or offset < 0:
        raise ValueError('handle parts must be nonnegative integers')
    return slot * _BASE + offset


def decode_handle(handle):
    if type(handle) is not int or handle < 0:
        raise ValueError('edge handle must be a nonnegative integer')
    return divmod(handle, _BASE)
