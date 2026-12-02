import argparse
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import TransformerConv, global_mean_pool
import pandas as pd
import numpy as np
import RNA
from downstream_evaluation import DEFAULT_SEEDS, run_repeated_splits, split_graphs
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent
PRETRAINED_CHECKPOINT = PROJECT_ROOT / 'checkpoints' / 'utrg_adaptive_pretrained.pth'
LOCALIZATION_OUTPUT = PROJECT_ROOT / 'runs' / 'best_localization_model.pth'


class RNAGraphTransformer(nn.Module):
    def __init__(self, node_dim=4, edge_dim=2, hidden_dim=128, num_layers=4, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.node_embedding = nn.Linear(node_dim, hidden_dim)
        self.edge_embedding = nn.Embedding(edge_dim, hidden_dim)

        self.convs = nn.ModuleList([
            TransformerConv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                            edge_dim=hidden_dim, dropout=0.1)
            for _ in range(num_layers)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(0.1)

    def forward(self, x, edge_index, edge_attr, batch=None):
        x = self.node_embedding(x)
        edge_emb = self.edge_embedding(edge_attr)

        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, edge_index, edge_emb)
            x_new = norm(x_new)
            x = x + self.dropout(x_new)
            x = F.relu(x)

        if batch is not None:
            graph_emb = global_mean_pool(x, batch)
        else:
            graph_emb = None

        return x, graph_emb


class RNAGraphBuilder:
    def __init__(self):
        self.nucleotide_to_idx = {'A': 0, 'U': 1, 'G': 2, 'C': 3}
        self.edge_types = {'backbone': 0, 'pair': 1}

    def sequence_to_graph(self, sequence):
        sequence = sequence.upper().replace('T', 'U')
        fragment_length = 35
        if len(sequence) < 2 * fragment_length:
            raise ValueError("Localization sequences must contain at least 70 nucleotides.")

        first = self._fold_fragment(sequence[:fragment_length])
        last = self._fold_fragment(sequence[-fragment_length:])
        return Data(
            x=torch.cat((first.x, last.x)),
            edge_index=torch.cat((first.edge_index, last.edge_index + first.num_nodes), dim=1),
            edge_attr=torch.cat((first.edge_attr, last.edge_attr)),
        )

    def _fold_fragment(self, sequence):
        structure, _ = RNA.fold(sequence)

        node_features = []
        for nt in sequence:
            one_hot = [0] * 4
            one_hot[self.nucleotide_to_idx[nt]] = 1
            node_features.append(one_hot)
        node_features = torch.tensor(node_features, dtype=torch.float)

        edge_list = []
        edge_types = []

        for i in range(len(sequence) - 1):
            edge_list.append([i, i + 1])
            edge_types.append(self.edge_types['backbone'])
            edge_list.append([i + 1, i])
            edge_types.append(self.edge_types['backbone'])

        stack = []
        pairs = []
        for i, (nt, ss) in enumerate(zip(sequence, structure)):
            if ss == '(':
                stack.append(i)
            elif ss == ')':
                j = stack.pop()
                pairs.append((j, i))
                pairs.append((i, j))

        for i, j in pairs:
            edge_list.append([i, j])
            edge_types.append(self.edge_types['pair'])

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_types, dtype=torch.long)

        return Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)


class DownstreamClassifier(nn.Module):
    def __init__(self, pretrained_model, hidden_dim=128, num_classes=1):
        super().__init__()
        self.encoder = pretrained_model
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_classes)
        )

    def forward(self, x, edge_index, edge_attr, batch):
        _, graph_emb = self.encoder(x, edge_index, edge_attr, batch)
        logits = self.classifier(graph_emb)
        return torch.sigmoid(logits).squeeze(-1)


class DownstreamTrainer:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-5)
        self.criterion = nn.BCELoss()

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []

        for batch in tqdm(dataloader, desc="Training"):
            batch = batch.to(self.device)
            self.optimizer.zero_grad()

            preds = self.model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch
            )
            loss = self.criterion(preds, batch.y.float())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            all_preds.extend(preds.cpu().detach().numpy())
            all_labels.extend(batch.y.cpu().numpy())

        avg_loss = total_loss / len(dataloader)
        preds_binary = np.round(all_preds)
        acc = accuracy_score(all_labels, preds_binary)
        f1 = f1_score(all_labels, preds_binary)
        auc = roc_auc_score(all_labels, all_preds) if len(np.unique(all_labels)) > 1 else 0.0
        aupr = average_precision_score(all_labels, all_preds) if len(np.unique(all_labels)) > 1 else 0.0

        return {
            'loss': avg_loss,
            'acc': acc,
            'f1': f1,
            'auc': auc,
            'aupr': aupr
        }

    def evaluate(self, dataloader):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                batch = batch.to(self.device)

                preds = self.model(
                    batch.x,
                    batch.edge_index,
                    batch.edge_attr,
                    batch.batch
                )
                loss = self.criterion(preds, batch.y.float())

                total_loss += loss.item()
                all_preds.extend(preds.cpu().detach().numpy())
                all_labels.extend(batch.y.cpu().numpy())

        avg_loss = total_loss / len(dataloader)
        preds_binary = np.round(all_preds)
        acc = accuracy_score(all_labels, preds_binary)
        f1 = f1_score(all_labels, preds_binary)
        auc = roc_auc_score(all_labels, all_preds) if len(np.unique(all_labels)) > 1 else 0.0
        aupr = average_precision_score(all_labels, all_preds) if len(np.unique(all_labels)) > 1 else 0.0

        return {
            'loss': avg_loss,
            'acc': acc,
            'f1': f1,
            'auc': auc,
            'aupr': aupr
        }


def load_pretrained_model(pretrained_path, device):
    """Load pretrained model and remove prediction head"""
    checkpoint = torch.load(pretrained_path, map_location=device, weights_only=True)
    config = checkpoint['config']

    model = RNAGraphTransformer(
        node_dim=config['node_dim'],
        edge_dim=config['edge_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads']
    )

    encoder_state = {
        name: value for name, value in checkpoint['model_state_dict'].items()
        if not name.startswith(('node_predictor.', 'edge_predictor.'))
    }
    model.load_state_dict(encoder_state)
    return model


def load_graphs(csv_path, sequence_col='Sequence', label_col='Label'):
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded downstream data with {len(df)} samples")

    valid_seqs = []
    graph_builder = RNAGraphBuilder()

    for _, row in df.iterrows():
        seq = row[sequence_col]
        label = row[label_col]
        if isinstance(seq, str):
            try:
                graph = graph_builder.sequence_to_graph(seq)
                graph.y = torch.tensor([label], dtype=torch.long)
                valid_seqs.append(graph)
            except Exception as e:
                logger.warning(f"Skipping invalid sequence: {e}")

    logger.info(f"Prepared {len(valid_seqs)} valid graphs")

    return valid_seqs


def prepare_data(csv_path, sequence_col='Sequence', label_col='Label', seed=42):
    graphs = load_graphs(csv_path, sequence_col, label_col)
    return split_graphs(graphs, seed, labels=[graph.y.item() for graph in graphs])


def fine_tune(pretrained_model_path, loc_csv_path,
              model_save_path=LOCALIZATION_OUTPUT):
    fit_split(pretrained_model_path, *prepare_data(loc_csv_path), model_save_path=model_save_path)
    return model_save_path


def fit_split(pretrained_model_path, train_data, val_data, test_data, model_save_path):
    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

    pretrained_model = load_pretrained_model(pretrained_model_path, device)
    model = DownstreamClassifier(pretrained_model)

    trainer = DownstreamTrainer(model, device)

    best_val_auc = -1
    patience = 10
    no_improve_epochs = 0
    max_epochs = 50

    logger.info("Starting fine-tuning...")
    for epoch in range(max_epochs):
        train_metrics = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)

        logger.info(
            f"Epoch {epoch + 1}/{max_epochs}:\n"
            f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['acc']:.4f}, "
            f"F1: {train_metrics['f1']:.4f}, AUC: {train_metrics['auc']:.4f}, AUPR: {train_metrics['aupr']:.4f}\n"
            f"  Valid - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['acc']:.4f}, "
            f"F1: {val_metrics['f1']:.4f}, AUC: {val_metrics['auc']:.4f}, AUPR: {val_metrics['aupr']:.4f}"
        )

        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            no_improve_epochs = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_auc': best_val_auc
            }, model_save_path)
            logger.info(f"Saved best model with Val AUC: {best_val_auc:.4f}")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

    logger.info("Evaluating on test set...")
    best_model = DownstreamClassifier(pretrained_model)
    best_model.load_state_dict(torch.load(model_save_path, map_location=device)['model_state_dict'])
    best_model.to(device)
    test_trainer = DownstreamTrainer(best_model, device)
    test_metrics = test_trainer.evaluate(test_loader)

    logger.info(
        f"Test Set Results:\n"
        f"  Loss: {test_metrics['loss']:.4f}, Acc: {test_metrics['acc']:.4f}, "
        f"F1: {test_metrics['f1']:.4f}, AUC: {test_metrics['auc']:.4f}, AUPR: {test_metrics['aupr']:.4f}"
    )

    return test_metrics


def main():
    parser = argparse.ArgumentParser(description='Fine-tune UTRGTF for mRNA subcellular localization.')
    parser.add_argument('--checkpoint', type=Path, default=PRETRAINED_CHECKPOINT,
                        help='Pre-trained checkpoint (defaults to the included weights).')
    parser.add_argument('--loc-csv', type=Path, required=True, help='CSV with Sequence and Label columns.')
    parser.add_argument('--output', type=Path, default=LOCALIZATION_OUTPUT, help='Fine-tuned checkpoint path.')
    parser.add_argument('--evaluate-checkpoint', type=Path, help='Evaluate a fine-tuned checkpoint on the supplied test data.')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS, help='Seeds for 80/10/10 splits.')
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f'--checkpoint file not found: {args.checkpoint}')
    if not args.loc_csv.is_file():
        parser.error(f'--loc-csv file not found: {args.loc_csv}')
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error('--seeds must contain distinct integers from 0 to 4294967295')
    if args.evaluate_checkpoint is not None and not args.evaluate_checkpoint.is_file():
        parser.error(f'--evaluate-checkpoint file not found: {args.evaluate_checkpoint}')

    graphs = load_graphs(args.loc_csv)
    if args.evaluate_checkpoint is not None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = DownstreamClassifier(load_pretrained_model(args.checkpoint, device))
        checkpoint = torch.load(args.evaluate_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        metrics = DownstreamTrainer(model, device).evaluate(DataLoader(graphs, batch_size=16))
        logger.info("Fixed test set (%d graphs): ACC %.4f, F1 %.4f, AUC %.4f, AUPR %.4f",
                    len(graphs), metrics['acc'], metrics['f1'], metrics['auc'], metrics['aupr'])
        return

    fit = partial(fit_split, args.checkpoint)
    run_repeated_splits(graphs, args.seeds, args.output, fit, labels=[graph.y.item() for graph in graphs])


if __name__ == "__main__":
    main()
