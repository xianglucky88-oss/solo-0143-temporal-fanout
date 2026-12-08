from bisect import bisect_left


def before(csr, row, cutoff):
    start, end = csr.row(row)
    return range(start, bisect_left(csr.times, cutoff, start, end))
