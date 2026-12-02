import random
from contextlib import contextmanager

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import DataParallel
from tqdm import tqdm


@contextmanager
def fixed_validation_randomness():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        random.seed(42)
        np.random.seed(42)
        torch.random.default_generator.manual_seed(42)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


class MaskedGraphPredictor(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, batch):
        return (
            self.encoder.predict_nodes(batch.x, batch.edge_index, batch.edge_attr, batch.masked_node_index),
            self.encoder.predict_edges(batch.x, batch.edge_index, batch.edge_attr, batch.candidate_edge_index),
        )


class PretrainingTrainer:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
        self.node_loss = nn.CrossEntropyLoss(reduction='sum')
        self.edge_loss = nn.BCELoss(reduction='sum')

    def _predict_masked_batch(self, graphs):
        if isinstance(graphs, Batch):
            graphs = graphs.to_data_list()
        masked_graphs = []
        node_labels = []
        edge_labels = []
        for graph in graphs:
            masked, nodes, node_targets, edges, edge_targets = self.create_masked_data(graph)
            masked.masked_node_index = nodes
            masked.candidate_edge_index = edges
            masked_graphs.append(masked)
            node_labels.append(node_targets)
            edge_labels.append(edge_targets)

        if isinstance(self.model, DataParallel):
            node_logits, edge_predictions = self.model(masked_graphs)
        else:
            node_logits, edge_predictions = self.model(Batch.from_data_list(masked_graphs).to(self.device))
        return node_logits, torch.cat(node_labels).to(self.device), edge_predictions, torch.cat(edge_labels).to(self.device)

    def train_epoch(self, dataloader):
        return self._run_epoch(dataloader, training=True)

    def validate(self, dataloader):
        with fixed_validation_randomness():
            return self._run_epoch(dataloader, training=False)

    def _run_epoch(self, dataloader, training):
        self.model.train(training)
        total_node_loss = total_edge_loss = 0.0
        node_labels = []
        node_predictions = []
        edge_labels = []
        edge_predictions = []
        with torch.set_grad_enabled(training):
            for graphs in tqdm(dataloader, desc='Training' if training else 'Validating'):
                logits, nodes, predictions, edges = self._predict_masked_batch(graphs)
                node_count, edge_count = nodes.numel(), edges.numel()
                if node_count + edge_count == 0:
                    continue
                node_loss = self.node_loss(logits, nodes)
                edge_loss = self.edge_loss(predictions, edges)
                if training:
                    self.optimizer.zero_grad()
                    loss = node_loss / max(node_count, 1) + edge_loss / max(edge_count, 1)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                total_node_loss += node_loss.item()
                total_edge_loss += edge_loss.item()
                node_labels.extend(nodes.cpu().tolist())
                node_predictions.extend(logits.detach().softmax(dim=1).cpu().tolist())
                edge_labels.extend(edges.cpu().tolist())
                edge_predictions.extend(predictions.detach().cpu().tolist())

        if not node_labels and not edge_labels:
            raise ValueError('No masked targets were produced for this epoch.')
        node_average = total_node_loss / max(len(node_labels), 1)
        edge_average = total_edge_loss / max(len(edge_labels), 1)
        metrics = {
            'node_loss': node_average,
            'edge_loss': edge_average,
            'total_loss': node_average + edge_average,
            'node_acc': 0.0,
            'node_auc': 0.0,
            'node_aupr': 0.0,
            'edge_acc': 0.0,
            'edge_auc': 0.0,
            'edge_aupr': 0.0,
        }
        if node_labels:
            scores = np.asarray(node_predictions)
            labels = np.asarray(node_labels)
            metrics['node_acc'] = accuracy_score(labels, scores.argmax(axis=1))
            target_matrix = labels[:, None] == np.arange(scores.shape[1])
            valid = target_matrix.any(axis=0) & ~target_matrix.all(axis=0)
            if valid.any():
                metrics['node_auc'] = roc_auc_score(target_matrix[:, valid], scores[:, valid], average='macro')
                metrics['node_aupr'] = average_precision_score(target_matrix[:, valid], scores[:, valid], average='macro')
        if len(set(edge_labels)) == 2:
            metrics['edge_acc'] = accuracy_score(edge_labels, np.round(edge_predictions))
            metrics['edge_auc'] = roc_auc_score(edge_labels, edge_predictions)
            metrics['edge_aupr'] = average_precision_score(edge_labels, edge_predictions)
        return metrics
