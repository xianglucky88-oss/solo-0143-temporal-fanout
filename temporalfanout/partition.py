from itertools import islice


def split(items, size):
    if type(size) is not int or size < 1:
        raise ValueError('batch size must be a positive integer')

    pending = iter(items)
    while batch := tuple(islice(pending, size)):
        yield batch
