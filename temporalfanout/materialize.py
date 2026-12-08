from .audit import EventAudit, NeighborhoodAudit
from .blocks import LayerBlock
from .policy import MODE_RECENCY


def materialize_block(depth, rows, weighted):
    offsets, neighbors, positions = [0], [], []
    probabilities, weights, audits = [], [], []
    neighborhoods = []
    for row in rows:
        selection = row.selection
        total = selection.total
        budget = selection.budget
        neighborhoods.append(NeighborhoodAudit(
            depth=depth,
            target=row.target,
            size=total,
            budget=budget,
            mode=selection.mode,
            positions=selection.positions,
            probabilities=selection.probabilities,
            selected=tuple(edge.position for edge in row.edges),
            selected_probabilities=tuple(edge.probability for edge in row.edges),
        ))
        for edge in row.edges:
            neighbors.append(edge.local)
            positions.append(edge.position)
            probabilities.append(edge.probability)
            if selection.mode == MODE_RECENCY and edge.probability > 0.0 and total > 0:
                # Horvitz-Thompson coefficient for the unbiased neighborhood mean:
                # pooled = sum(weight * feature), weight = 1 / (N * pi_i).
                weight = 1.0 / (total * edge.probability)
            elif row.edges:
                weight = 1.0 / len(row.edges)
            else:
                weight = 0.0
            weights.append(weight)
            audits.append(EventAudit(
                depth=depth,
                target=row.target,
                position=edge.position,
                neighbor=edge.neighbor,
                time=edge.time,
                inclusion_probability=edge.probability,
                neighborhood_size=total,
                budget=budget,
                ht_weight=weight,
            ))
        offsets.append(len(neighbors))
    block = LayerBlock(
        targets=tuple(row.target_local for row in rows),
        offsets=tuple(offsets),
        neighbors=tuple(neighbors),
        edge_positions=tuple(positions),
        weighted=weighted,
        probabilities=tuple(probabilities),
        weights=tuple(weights),
        event_audits=tuple(audits),
    )
    return block, tuple(neighborhoods)
