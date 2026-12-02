import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataListLoader
from torch_geometric.nn import TransformerConv, global_mean_pool
from torch_geometric.nn import DataParallel as GeoDataParallel
import pandas as pd
import numpy as np
import RNA
from pretraining_edges import mask_base_pair_edges
from sklearn.model_selection import train_test_split
from pretraining_trainer import MaskedGraphPredictor, PretrainingTrainer
from tqdm import tqdm
import logging
import random


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).parent
PRETRAINED_CHECKPOINT = PROJECT_ROOT / 'checkpoints' / 'utrg_adaptive_pretrained.pth'
PRETRAINING_OUTPUT = PROJECT_ROOT / 'runs' / 'utrg_adaptive_pretrained.pth'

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

        self.node_predictor = nn.Linear(hidden_dim, 4)
        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )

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

    def predict_nodes(self, x, edge_index, edge_attr, masked_nodes):

        node_embeddings, _ = self.forward(x, edge_index, edge_attr)
        return self.node_predictor(node_embeddings[masked_nodes.to(node_embeddings.device)])

    def predict_edges(self, x, edge_index, edge_attr, candidate_edges):
        node_embeddings, _ = self.forward(x, edge_index, edge_attr)
        device = node_embeddings.device
        
        src_emb = node_embeddings[candidate_edges[0].to(device)]
        dst_emb = node_embeddings[candidate_edges[1].to(device)]
        edge_feat = torch.cat([src_emb, dst_emb], dim=1)
        return torch.sigmoid(self.edge_predictor(edge_feat)).squeeze(-1)

class RNAGraphBuilder:
    def __init__(self):
        self.nucleotide_to_idx = {'A': 0, 'U': 1, 'G': 2, 'C': 3}
        self.edge_types = {'backbone': 0, 'pair': 1}
        self.idx_to_nucleotide = {v: k for k, v in self.nucleotide_to_idx.items()}

    def sequence_to_graph(self, sequence):
        sequence = sequence.upper().replace('T', 'U')
        if not all(nt in self.nucleotide_to_idx for nt in sequence):
             raise ValueError("Sequence contains non-canonical nucleotides.")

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

        edge_index = torch.tensor(edge_list, dtype=torch.long).reshape(-1, 2).t().contiguous()
        edge_attr = torch.tensor(edge_types, dtype=torch.long)

        return Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr, seq=sequence)


class MaskedGraphPreTrainer(PretrainingTrainer):
    def create_masked_data(self, graph_data, node_mask_ratio=0.15, edge_mask_ratio=0.15):
        data = graph_data.clone()
        sequence = data.seq 
        
        if not sequence:
            logger.warning("Sequence string missing, reverting to uniform masking.")
            return self._uniform_masked_data(graph_data, node_mask_ratio, edge_mask_ratio)

        try:
            structure, _ = RNA.fold(sequence)
        except Exception as e:
            logger.warning(f"RNA folding failed for sequence: {sequence[:10]}... Error: {e}. Reverting to uniform masking.")
            return self._uniform_masked_data(graph_data, node_mask_ratio, edge_mask_ratio)

        num_nodes = data.x.size(0)
        weights = np.ones(num_nodes) * 0.5 

        for i, ss in enumerate(structure):
            if ss == '(' or ss == ')':
                weights[i] = 1.0
            elif ss == '.':
                weights[i] = 0.5
        
        weights = weights / np.sum(weights)

        num_mask_nodes = max(1, int(num_nodes * node_mask_ratio))
        
        num_mask_nodes = min(num_mask_nodes, num_nodes)

        masked_nodes_np = np.random.choice(
            a=np.arange(num_nodes), 
            size=num_mask_nodes, 
            replace=False, 
            p=weights
        )
        masked_nodes = torch.tensor(masked_nodes_np, dtype=torch.long)
        
        original_node_labels = torch.argmax(data.x[masked_nodes], dim=1)
        mask_vector = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float)
        data.x[masked_nodes] = mask_vector.unsqueeze(0).repeat(num_mask_nodes, 1)


        candidate_edges, edge_labels = mask_base_pair_edges(data, edge_mask_ratio, graph_data.x)
        return data, masked_nodes, original_node_labels, candidate_edges, edge_labels

    def _uniform_masked_data(self, graph_data, node_mask_ratio=0.15, edge_mask_ratio=0.15):
        data = graph_data.clone()
        
        num_nodes = data.x.size(0)
        num_mask_nodes = max(1, int(num_nodes * node_mask_ratio))
        num_mask_nodes = min(num_mask_nodes, num_nodes)
        
        masked_nodes = torch.randperm(num_nodes)[:num_mask_nodes]
        
        original_node_labels = torch.argmax(data.x[masked_nodes], dim=1)
        mask_vector = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float)
        data.x[masked_nodes] = mask_vector.unsqueeze(0).repeat(num_mask_nodes, 1)
        
        candidate_edges, edge_labels = mask_base_pair_edges(data, edge_mask_ratio)
        return data, masked_nodes, original_node_labels, candidate_edges, edge_labels


def pre_train_model(csv_file, sequence_column='Sequence', model_save_path=PRETRAINING_OUTPUT,
                    max_sequences=1000000):
    
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        device_ids = [0, 1]
        main_device = torch.device(f'cuda:{device_ids[0]}')
        logger.info(f"Using {len(device_ids)} GPUs: {device_ids}")
    elif torch.cuda.is_available():
        device_ids = [0]
        main_device = torch.device('cuda:0')
        logger.warning(f"Only 1 GPU available. Using single GPU: {device_ids}")
    else:
        device_ids = []
        main_device = torch.device('cpu')
        logger.warning("CUDA not available. Using CPU.")


    logger.info("Loading data...")
    df = pd.read_csv(csv_file)
    sequences = df[sequence_column].tolist()[:max_sequences]

    logger.info("Building RNA graphs...")
    graph_builder = RNAGraphBuilder()
    graph_data_list = []

    for seq in tqdm(sequences, desc="Building graphs"):
        if isinstance(seq, str) and 10 <= len(seq) <=3000:
            try:
                graph_data = graph_builder.sequence_to_graph(seq)
                graph_data_list.append(graph_data)
            except Exception as e:
                continue

    logger.info(f"Successfully built {len(graph_data_list)} graphs")

    if len(graph_data_list) == 0:
        raise ValueError("No valid graphs were built. Check your data and sequence lengths.")

    train_data, temp_data = train_test_split(graph_data_list, test_size=0.2, random_state=42)
    val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=42)
    
    logger.info(f"train: {len(train_data)}, Validation: {len(val_data)}, test: {len(test_data)}")
    
    batch_size = 18 * len(device_ids) if len(device_ids) > 0 else 18
    logger.info(f"Using batch size: {batch_size}")
    
    train_loader = DataListLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataListLoader(val_data, batch_size=batch_size, shuffle=False)

    encoder = RNAGraphTransformer()
    model = MaskedGraphPredictor(encoder).to(main_device)
    
    if len(device_ids) > 1:
        model = GeoDataParallel(model, device_ids=device_ids)
        logger.info(f"Distributing graph batches across GPUs: {device_ids}")
    else:
        logger.info(f"Model moved to single device: {main_device}")

    trainer = MaskedGraphPreTrainer(model, main_device)

    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    logger.info("Starting pre-training with Adaptive Importance Masking...")
    best_loss = float('inf')
    no_improve_epochs = 0
    max_patience = 15  
    min_epochs = 50    

    for epoch in range(100):
        train_metrics = trainer.train_epoch(train_loader)
        val_metrics = trainer.validate(val_loader)

        logger.info(
            f"Epoch {epoch + 1}:\n"
            f"  Train - Node Loss: {train_metrics['node_loss']:.4f}, Edge Loss: {train_metrics['edge_loss']:.4f}, "
            f"Total Loss: {train_metrics['total_loss']:.4f}, Node Acc: {train_metrics['node_acc']:.4f}, "
            f"Node AUC: {train_metrics['node_auc']:.4f}, Node AUPR: {train_metrics['node_aupr']:.4f}, "
            f"Edge AUC: {train_metrics['edge_auc']:.4f}, Edge AUPR: {train_metrics['edge_aupr']:.4f}, "
            f"Edge Acc: {train_metrics['edge_acc']:.4f}\n"
            f"  Valid - Node Loss: {val_metrics['node_loss']:.4f}, Edge Loss: {val_metrics['edge_loss']:.4f}, "
            f"Total Loss: {val_metrics['total_loss']:.4f}, Node Acc: {val_metrics['node_acc']:.4f}, "
            f"Node AUC: {val_metrics['node_auc']:.4f}, Node AUPR: {val_metrics['node_aupr']:.4f}, "
            f"Edge AUC: {val_metrics['edge_auc']:.4f}, Edge AUPR: {val_metrics['edge_aupr']:.4f}, "
            f"Edge Acc: {val_metrics['edge_acc']:.4f}"
        )

        state_to_save = encoder.state_dict()

        if epoch + 1 >= min_epochs:
            if val_metrics['total_loss'] < best_loss:
                best_loss = val_metrics['total_loss']
                no_improve_epochs = 0
                torch.save({
                    'model_state_dict': state_to_save,
                    'config': {
                        'node_dim': 4,
                        'edge_dim': 2,
                        'hidden_dim': 128,
                        'num_layers': 4,
                        'num_heads': 8
                    },
                    'epoch': epoch,
                    'loss': best_loss
                }, model_save_path)
                logger.info("Saved best model!")
            else:
                no_improve_epochs += 1
                logger.info(f"No improvement for {no_improve_epochs} epochs")
                if no_improve_epochs >= max_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break
        else:
            if val_metrics['total_loss'] < best_loss:
                best_loss = val_metrics['total_loss']
                torch.save({
                    'model_state_dict': state_to_save,
                    'config': {
                        'node_dim': 4,
                        'edge_dim': 2,
                        'hidden_dim': 128,
                        'num_layers': 4,
                        'num_heads': 8
                    },
                    'epoch': epoch,
                    'loss': best_loss
                }, model_save_path)
                logger.info("Saved best model!")

    logger.info("Pre-training completed!")
    return model_save_path


class RNAFeatureExtractor:
    def __init__(self, model_path, device='cuda:0' if torch.cuda.is_available() else 'cpu'):
        self.device = torch.device(device)

        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint['config']

        self.model = RNAGraphTransformer(
            node_dim=config['node_dim'],
            edge_dim=config['edge_dim'],
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            num_heads=config['num_heads']
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        self.graph_builder = RNAGraphBuilder()


    def get_sequence_embedding(self, sequence):
        if not isinstance(sequence, str) or len(sequence) < 1:
            raise ValueError("Sequence must be a non-empty string")

        with torch.no_grad():
            graph_data = self.graph_builder.sequence_to_graph(sequence)
            graph_data = graph_data.to(self.device)

            batch = torch.zeros(graph_data.x.size(0), dtype=torch.long, device=self.device)
            _, graph_embedding = self.model(
                graph_data.x,
                graph_data.edge_index,
                graph_data.edge_attr,
                batch
            )

            return graph_embedding.cpu().numpy().squeeze()

    def get_node_embeddings(self, sequence):
        if not isinstance(sequence, str) or len(sequence) < 1:
            raise ValueError("Sequence must be a non-empty string")

        with torch.no_grad():
            graph_data = self.graph_builder.sequence_to_graph(sequence)
            graph_data = graph_data.to(self.device)

            node_embeddings, _ = self.model(
                graph_data.x,
                graph_data.edge_index,
                graph_data.edge_attr
            )

            return node_embeddings.cpu().numpy()

    def get_batch_embeddings(self, sequences):
        embeddings = []
        for seq in tqdm(sequences, desc="Extracting embeddings"):
            try:
                emb = self.get_sequence_embedding(seq)
                embeddings.append(emb)
            except Exception as e:
                logger.warning(f"Failed to process sequence: {e}")
                embeddings.append(np.zeros(128))

        return np.array(embeddings)


def main():
    parser = argparse.ArgumentParser(description='Extract RNA embeddings or pre-train UTRGTF.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--checkpoint', type=Path, default=PRETRAINED_CHECKPOINT,
                      help='Checkpoint to use for feature extraction.')
    mode.add_argument('--input-csv', type=Path, help='Training CSV for a new pre-training run.')
    parser.add_argument('--sequence-column', default='Sequence', help='Sequence column in the training CSV.')
    parser.add_argument('--output', type=Path, default=PRETRAINING_OUTPUT, help='New checkpoint path.')
    parser.add_argument('--sequence', default='AUGCCGAAUACCGGAU', help='Sequence for feature extraction.')
    args = parser.parse_args()

    model_path = args.checkpoint
    if args.input_csv is not None:
        if not args.input_csv.is_file():
            parser.error(f'--input-csv file not found: {args.input_csv}')
        model_path = pre_train_model(args.input_csv, args.sequence_column, model_save_path=args.output)
    elif not model_path.is_file():
        parser.error(f'checkpoint file not found: {model_path}')

    device_for_extraction = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    extractor = RNAFeatureExtractor(model_path, device=device_for_extraction)

    graph_emb = extractor.get_sequence_embedding(args.sequence)
    node_embs = extractor.get_node_embeddings(args.sequence)

    print(f"Graph embedding shape: {graph_emb.shape}")
    print(f"Node embeddings shape: {node_embs.shape}")


if __name__ == "__main__":
    main()
