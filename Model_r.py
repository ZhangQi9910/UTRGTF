import argparse
from functools import partial
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import TransformerConv, global_mean_pool, global_max_pool
import pandas as pd
import numpy as np
import RNA
import pickle
from downstream_evaluation import DEFAULT_SEEDS, run_repeated_splits, split_graphs
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import kendalltau
import os
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent
PRETRAINED_CHECKPOINT = PROJECT_ROOT / 'checkpoints' / 'utrg_adaptive_pretrained.pth'
STABILITY_OUTPUT = PROJECT_ROOT / 'runs' / 'best_stability_model.pth'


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
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, edge_index, edge_attr, batch=None):
        x = self.node_embedding(x)
        edge_emb = self.edge_embedding(edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, edge_index, edge_emb)
            x_new = norm(x_new)
            x = x + self.dropout(x_new)
            x = F.relu(x)
        graph_emb = global_mean_pool(x, batch) if batch is not None else None
        return x, graph_emb


class RNAGraphBuilder:
    def __init__(self):
        self.nucleotide_to_idx = {'A': 0, 'U': 1, 'G': 2, 'C': 3}
        self.edge_types = {'backbone': 0, 'pair': 1}

    def sequence_to_graph(self, sequence):
        sequence = sequence.replace('T', 'U')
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
            edge_list.extend([[i, i + 1], [i + 1, i]])
            edge_types.extend([self.edge_types['backbone']] * 2)

        stack = []
        pairs = []
        for i, ss in enumerate(structure):
            if ss == '(':
                stack.append(i)
            elif ss == ')':
                j = stack.pop()
                pairs.extend([(j, i), (i, j)])
        for i, j in pairs:
            edge_list.append([i, j])
            edge_types.append(self.edge_types['pair'])

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_types, dtype=torch.long)
        return Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)


class FeatureAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )

    def forward(self, x):
        attn_weights = self.attention_layer(x)
        attn_weights = F.softmax(attn_weights, dim=1)
        return x * attn_weights


class SpatialNodeAttention(nn.Module):
    def __init__(self, hidden_dim, max_seq_len=3000):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pos_encoder = nn.Embedding(max_seq_len, hidden_dim)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, node_emb, batch):
        seq_lengths = torch.bincount(batch)
        pos_indices = torch.cat([torch.arange(l, device=node_emb.device) for l in seq_lengths])
        pos_emb = self.pos_encoder(pos_indices)

        fused = torch.cat([node_emb, pos_emb], dim=1)
        attn_weights = self.attention(fused)
        weighted_node_emb = node_emb * attn_weights
        return global_mean_pool(weighted_node_emb, batch)


class MemoryEfficientCrossAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // num_heads

        self.graph_proj = nn.Linear(hidden_dim, hidden_dim)
        self.node_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.scale = torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))

    def forward(self, node_emb, graph_emb, batch):
        B, N = graph_emb.shape[0], node_emb.shape[0]

        unique_batches = torch.unique(batch)
        cross_embs = []

        for b in unique_batches:
            batch_mask = (batch == b)
            batch_node_emb = node_emb[batch_mask]
            batch_graph_emb = graph_emb[b:b + 1]

            graph_expanded = batch_graph_emb.expand(batch_node_emb.size(0), -1)

            graph_proj = self.graph_proj(graph_expanded)
            node_proj = self.node_proj(batch_node_emb)

            attn_scores = (node_proj * graph_proj).sum(dim=1, keepdim=True) / self.scale
            attn_weights = torch.sigmoid(attn_scores)

            attended = batch_node_emb * attn_weights
            cross_emb = self.out_proj(attended)

            cross_embs.append(
                global_mean_pool(cross_emb, torch.zeros(len(cross_emb), dtype=torch.long, device=node_emb.device)))

        return torch.cat(cross_embs, dim=0)


class MemoryEfficientDownstreamRegressor(nn.Module):
    def __init__(self, pretrained_model, hidden_dim=128):
        super().__init__()
        self.encoder = pretrained_model
        self.hidden_dim = hidden_dim

        self.encoder.node_embedding.requires_grad_(False)
        self.encoder.edge_embedding.requires_grad_(False)

        self.cross_attn = MemoryEfficientCrossAttention(hidden_dim, num_heads=4)
        self.node_attn = SpatialNodeAttention(hidden_dim, max_seq_len=3000)
        self.graph_attn = FeatureAttention(hidden_dim)

        self.node_stats = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        self.interaction_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU()
            ) for _ in range(3)
        ])

        self.feature_gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, 1),
                nn.Sigmoid()
            ) for _ in range(6)
        ])

        self.fusion_proj = nn.Sequential(
            nn.Linear(hidden_dim * 6, hidden_dim * 3),
            nn.LayerNorm(hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2)
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.length_proj = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )

    def forward(self, x, edge_index, edge_attr, batch):
        node_emb, graph_emb = self.encoder(x, edge_index, edge_attr, batch)

        cross_emb = self.cross_attn(node_emb, graph_emb, batch)
        attn_node_emb = self.node_attn(node_emb, batch)
        attn_graph_emb = self.graph_attn(graph_emb)

        node_mean = global_mean_pool(node_emb, batch)
        node_max = global_max_pool(node_emb, batch)
        node_var = self.global_var_pool(node_emb, batch)

        stats_emb = self.node_stats(torch.cat([
            node_mean, node_max, node_var, attn_node_emb, cross_emb
        ], dim=1))

        seq_lengths = torch.bincount(batch).float() / 3000.0
        length_emb = self.length_proj(seq_lengths.unsqueeze(1))

        graph_node_inter = self.interaction_layers[0](torch.cat([attn_graph_emb, attn_node_emb], dim=1))
        cross_stats_inter = self.interaction_layers[1](torch.cat([cross_emb, stats_emb], dim=1))
        node_length_inter = self.interaction_layers[2](torch.cat([attn_node_emb, length_emb], dim=1))

        features = [
            attn_graph_emb, attn_node_emb, cross_emb,
            stats_emb, length_emb, graph_node_inter
        ]

        gated_features = []
        for i, (feat, gate) in enumerate(zip(features, self.feature_gates)):
            gate_weight = gate(feat)
            gated_features.append(feat * gate_weight)

        fused = self.fusion_proj(torch.cat(gated_features, dim=1))

        return self.regressor(fused).squeeze(-1)

    @staticmethod
    def global_var_pool(x, batch, size=None):
        if size is None:
            size = int(batch.max().item() + 1)
        mean = global_mean_pool(x, batch, size)
        squared_mean = global_mean_pool(x ** 2, batch, size)
        return squared_mean - mean ** 2


class MemoryEfficientTrainer:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-4,
            weight_decay=1e-5,
            betas=(0.9, 0.999)
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=15,
            eta_min=1e-6
        )

        self.criterion_mse = nn.MSELoss()

    def train_epoch(self, dataloader, grad_accum_steps=2):
        self.model.train()
        all_preds, all_labels = [], []
        accumulated_samples = 0
        self.optimizer.zero_grad()

        for idx, batch in enumerate(tqdm(dataloader, desc="Training")):
            batch = batch.to(self.device)
            preds = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            targets = batch.y.float()

            loss = self.criterion_mse(preds, targets)
            accumulated_samples += targets.numel()
            (loss * targets.numel()).backward()

            if (idx + 1) % grad_accum_steps == 0 or idx + 1 == len(dataloader):
                for parameter in self.model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulated_samples)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.scheduler.step()
                accumulated_samples = 0

            all_preds.extend(preds.cpu().detach().numpy())
            all_labels.extend(targets.cpu().numpy())

        current_lr = self.optimizer.param_groups[0]['lr']
        logger.info(f"Current learning rate: {current_lr:.6f}")

        mse = mean_squared_error(all_labels, all_preds)
        return {
            'loss': mse,
            'mse': mse,
            'r2': r2_score(all_labels, all_preds),
            'ci': self.concordance_index(all_labels, all_preds)
        }

    def concordance_index(self, y_true, y_pred):
        total_pairs = len(y_true) * (len(y_true) - 1) // 2
        true_counts = np.unique(y_true, return_counts=True)[1]
        predicted_counts = np.unique(y_pred, return_counts=True)[1]
        comparable = total_pairs - np.sum(true_counts * (true_counts - 1) // 2)
        untied_predictions = total_pairs - np.sum(predicted_counts * (predicted_counts - 1) // 2)
        if not comparable or not untied_predictions:
            return 0.5
        tau = kendalltau(y_true, y_pred).statistic
        concordance_difference = tau * np.sqrt(untied_predictions / comparable)
        return float(np.clip((1 + concordance_difference) / 2, 0, 1))

    def evaluate(self, dataloader):
        self.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                batch = batch.to(self.device)
                preds = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                targets = batch.y.float()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(targets.cpu().numpy())
        mse = mean_squared_error(all_labels, all_preds)
        return {
            'loss': mse,
            'mse': mse,
            'r2': r2_score(all_labels, all_preds),
            'ci': self.concordance_index(all_labels, all_preds)
        }


def load_pretrained_model(pretrained_path, device):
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


def load_graphs(sequences_path, degradation_path, graph_save_path='rna_graphs.pkl', sample_fraction=1.0):
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be between 0 and 1")

    cache_path = Path(graph_save_path) if graph_save_path is not None else None
    if cache_path is not None:
        sources = [Path(sequences_path), Path(degradation_path)]
        if any(source.resolve() == cache_path.resolve() for source in sources):
            raise ValueError("Graph cache path must differ from both input files.")
        source_digests = []
        for source in sources:
            with source.open('rb') as handle:
                source_digests.append(file_digest(handle, 'sha256').hexdigest())
        cache_key = (1, RNA.__version__, tuple(source_digests), sample_fraction)
        if cache_path.is_file():
            try:
                with cache_path.open('rb') as handle:
                    cached = pickle.load(handle)
            except (EOFError, pickle.UnpicklingError):
                cached = None
            if isinstance(cached, dict) and cached.get('key') == cache_key:
                logger.info("Loaded %d graphs from %s", len(cached['graphs']), cache_path)
                return cached['graphs']

    seq_df = pd.read_csv(sequences_path, sep='\t', header=None, names=['name', 'sequence'])
    seq_df['sequence'] = seq_df['sequence'].str.replace('T', 'U')
    deg_df = pd.read_excel(degradation_path)
    deg_df = deg_df.iloc[:, [0, 1]]
    deg_df.columns = ['name', 'avg']
    merged_df = pd.merge(seq_df, deg_df, on='name', how='inner')
    logger.info(f"Loaded and merged data with {len(merged_df)} samples")

    if 0 < sample_fraction < 1.0:
        merged_df = merged_df.sample(frac=sample_fraction, random_state=42)
        logger.info(f"Sampled {sample_fraction * 100:.1f}% of data, remaining {len(merged_df)} samples")

    valid_seqs = []
    graph_builder = RNAGraphBuilder()
    for _, row in tqdm(merged_df.iterrows(), total=len(merged_df), desc="Processing sequences"):
        seq = row['sequence']
        value = row['avg']
        if isinstance(seq, str) and 10 <= len(seq) <= 3000:
            try:
                graph = graph_builder.sequence_to_graph(seq)
                graph.y = torch.tensor([value], dtype=torch.float)
                valid_seqs.append(graph)
            except Exception as e:
                if len(valid_seqs) % 1000 == 0:
                    logger.warning(f"Skipping invalid sequence: {e}")
        else:
            if len(valid_seqs) % 1000 == 0:
                logger.warning(f"Sequence length {len(seq)} is out of range (10-3000)")

    logger.info(f"Prepared {len(valid_seqs)} valid graphs")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(dir=cache_path.parent, delete=False)
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                pickle.dump({'key': cache_key, 'graphs': valid_seqs}, temporary)
            temporary_path.replace(cache_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        logger.info("Saved graph data to %s", cache_path)
    return valid_seqs


def prepare_data(sequences_path, degradation_path, graph_save_path='rna_graphs.pkl', sample_fraction=1.0,
                 seed=42):
    graphs = load_graphs(sequences_path, degradation_path, graph_save_path, sample_fraction)
    return split_graphs(graphs, seed)


def fine_tune(pretrained_model_path, sequences_path, degradation_path,
              model_save_path=STABILITY_OUTPUT,
              graph_save_path='rna_graphs.pkl',
              sample_fraction=1.0):
    data = prepare_data(sequences_path, degradation_path, graph_save_path, sample_fraction)
    fit_split(pretrained_model_path, *data, model_save_path=model_save_path)
    return model_save_path


def fit_split(pretrained_model_path, train_data, val_data, test_data, model_save_path):
    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False, num_workers=2)

    pretrained_model = load_pretrained_model(pretrained_model_path, device)
    model = MemoryEfficientDownstreamRegressor(pretrained_model)
    trainer = MemoryEfficientTrainer(model, device)

    best_val_r2 = -float('inf')
    patience = 25
    no_improve_epochs = 0
    max_epochs = 100

    logger.info("Starting memory-efficient fine-tuning...")

    for epoch in range(max_epochs):
        train_metrics = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)

        logger.info(
            f"Epoch {epoch + 1}/{max_epochs}:\n"
            f"  Train - Loss: {train_metrics['loss']:.4f}, MSE: {train_metrics['mse']:.4f}, "
            f"R2: {train_metrics['r2']:.4f}, CI: {train_metrics['ci']:.4f}\n"
            f"  Valid - Loss: {val_metrics['loss']:.4f}, MSE: {val_metrics['mse']:.4f}, "
            f"R2: {val_metrics['r2']:.4f}, CI: {val_metrics['ci']:.4f}"
        )

        if val_metrics['r2'] > best_val_r2:
            best_val_r2 = val_metrics['r2']
            no_improve_epochs = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_r2': best_val_r2,
                'val_ci': val_metrics['ci']
            }, model_save_path)
            logger.info(f"Saved best model (R2: {best_val_r2:.4f}, CI: {val_metrics['ci']:.4f})")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

        if epoch % 5 == 0:
            torch.cuda.empty_cache()

    logger.info("Evaluating on test set...")
    best_model = MemoryEfficientDownstreamRegressor(pretrained_model)
    checkpoint = torch.load(model_save_path, map_location=device, weights_only=True)
    best_model.load_state_dict(checkpoint['model_state_dict'])
    best_model.to(device)
    test_trainer = MemoryEfficientTrainer(best_model, device)
    test_metrics = test_trainer.evaluate(test_loader)

    logger.info(
        f"Test Set Results:\n"
        f"  Loss: {test_metrics['loss']:.4f}, MSE: {test_metrics['mse']:.4f}, "
        f"R2: {test_metrics['r2']:.4f}, CI: {test_metrics['ci']:.4f}"
    )

    return test_metrics


def main():
    parser = argparse.ArgumentParser(description='Fine-tune UTRGTF for 3′ UTR stability prediction.')
    parser.add_argument('--checkpoint', type=Path, default=PRETRAINED_CHECKPOINT,
                        help='Pre-trained checkpoint (defaults to the included weights).')
    parser.add_argument('--sequences', type=Path, required=True, help='Tab-separated sequence file.')
    parser.add_argument('--scores', type=Path, required=True, help='Excel workbook with stability scores.')
    parser.add_argument('--output', type=Path, default=STABILITY_OUTPUT, help='Fine-tuned checkpoint path.')
    parser.add_argument('--evaluate-checkpoint', type=Path, help='Evaluate a fine-tuned checkpoint on the supplied test data.')
    parser.add_argument('--graph-cache', type=Path, help='Optional graph cache for these exact inputs.')
    parser.add_argument('--sample-fraction', type=float, default=1.0, help='Fraction of merged data to use.')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS, help='Seeds for 80/10/10 splits.')
    args = parser.parse_args()

    for option, path in (('--checkpoint', args.checkpoint), ('--sequences', args.sequences), ('--scores', args.scores)):
        if not path.is_file():
            parser.error(f'{option} file not found: {path}')
    if not 0 < args.sample_fraction <= 1:
        parser.error('--sample-fraction must be greater than 0 and at most 1')
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error('--seeds must contain distinct integers from 0 to 4294967295')
    if args.evaluate_checkpoint is not None:
        if not args.evaluate_checkpoint.is_file():
            parser.error(f'--evaluate-checkpoint file not found: {args.evaluate_checkpoint}')
        if args.sample_fraction != 1.0:
            parser.error('--evaluate-checkpoint requires the complete supplied test data')

    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    graphs = load_graphs(
        args.sequences,
        args.scores,
        graph_save_path=args.graph_cache,
        sample_fraction=args.sample_fraction,
    )
    if args.evaluate_checkpoint is not None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        encoder = load_pretrained_model(args.checkpoint, device)
        model = MemoryEfficientDownstreamRegressor(encoder)
        checkpoint = torch.load(args.evaluate_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        metrics = MemoryEfficientTrainer(model, device).evaluate(DataLoader(graphs, batch_size=64))
        logger.info("Fixed test set (%d graphs): MSE %.4f, R2 %.4f, CI %.4f",
                    len(graphs), metrics['mse'], metrics['r2'], metrics['ci'])
        return

    run_repeated_splits(graphs, args.seeds, args.output, partial(fit_split, args.checkpoint))


if __name__ == "__main__":
    main()
