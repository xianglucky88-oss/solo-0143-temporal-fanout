def choose(candidates, count, generator):
    if count >= len(candidates):
        return candidates
    return tuple(sorted(generator.sample(candidates, count)))
