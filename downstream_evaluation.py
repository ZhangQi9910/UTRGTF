import logging
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split


DEFAULT_SEEDS = (42, 43, 44, 45, 46)
logger = logging.getLogger(__name__)


def split_graphs(graphs, seed, labels=None):
    train, holdout = train_test_split(graphs, test_size=0.2, random_state=seed, stratify=labels)
    holdout_labels = [graph.y.item() for graph in holdout] if labels is not None else None
    validation, test = train_test_split(holdout, test_size=0.5, random_state=seed, stratify=holdout_labels)
    logger.info("Seed %d split: %d training, %d validation, %d test", seed, len(train), len(validation), len(test))
    return train, validation, test


def run_repeated_splits(graphs, seeds, output, fit_split, labels=None):
    output = Path(output)
    results = []
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        checkpoint = output
        if len(seeds) > 1:
            checkpoint = output.with_name(f'{output.stem}_seed{seed}{output.suffix}')
        results.append(fit_split(*split_graphs(graphs, seed, labels), model_save_path=checkpoint))

    for metric in results[0]:
        values = [metrics[metric] for metrics in results]
        logger.info("Test %s across %d splits: %.4f ± %.4f", metric, len(values), np.mean(values), np.std(values))
