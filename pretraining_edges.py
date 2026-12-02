import numpy as np
import torch
from torch_geometric.utils import negative_sampling


def mask_base_pair_edges(graph, mask_ratio, nucleotide_features=None):
    """Hide both directions of each selected pair and return balanced edge targets."""
    source, target = graph.edge_index
    is_base_pair = graph.edge_attr == 1
    pair_edges = graph.edge_index[:, is_base_pair & (source < target)]
    pair_count = pair_edges.size(1)
    if pair_count == 0 or mask_ratio <= 0:
        return graph.edge_index.new_empty((2, 0)), graph.x.new_empty(0)

    count = min(pair_count, max(1, int(pair_count * mask_ratio)))
    if nucleotide_features is None:
        indices = torch.randperm(pair_count, device=pair_edges.device)[:count]
    else:
        nucleotide_ids = nucleotide_features.argmax(dim=1)
        first, second = nucleotide_ids[pair_edges].sort(dim=0).values
        weights = graph.x.new_full((pair_count,), 0.1)
        weights[(first == 2) & (second == 3)] = 1.5
        weights[(first == 0) & (second == 1)] = 1.0
        weights[(first == 1) & (second == 2)] = 0.5
        probabilities = weights.cpu().numpy().astype(np.float64)
        selected = np.random.choice(pair_count, size=count, replace=False, p=probabilities / probabilities.sum())
        indices = torch.as_tensor(selected, device=pair_edges.device)

    adjacent = torch.arange(graph.num_nodes - 1, device=source.device)
    forward_edges = torch.stack((torch.minimum(source, target), torch.maximum(source, target)))
    excluded = torch.cat((forward_edges, torch.stack((adjacent, adjacent + 1))), dim=1).unique(dim=1)
    negatives = negative_sampling(excluded, num_nodes=graph.num_nodes, num_neg_samples=count * 2,
                                  force_undirected=True)
    negatives = negatives[:, negatives[0] < negatives[1]]
    count = negatives.size(1)
    positives = pair_edges[:, indices[:count]]

    pair_keys = forward_edges[0] * graph.num_nodes + forward_edges[1]
    masked_keys = positives[0] * graph.num_nodes + positives[1]
    keep = ~(is_base_pair & torch.isin(pair_keys, masked_keys))
    graph.edge_index = graph.edge_index[:, keep]
    graph.edge_attr = graph.edge_attr[keep]

    candidates = torch.cat((positives, negatives), dim=1)
    labels = graph.x.new_zeros(count * 2)
    labels[:count] = 1
    return candidates, labels
