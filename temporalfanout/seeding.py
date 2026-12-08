from hashlib import blake2b
from random import Random


def random_for(seed, depth, context):
    value = f'{seed}:{depth}:{context.node}:{context.cutoff}'.encode('ascii')
    return Random(blake2b(value, digest_size=16, person=b'temporal-fanout').digest())
