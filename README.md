# UTRGTF: Adaptive Structure-Aware Graph Pre-training for mRNA Untranslated Region Function Prediction

## 🎯 Overview

UTRGTF is a novel framework that integrates graph structure awareness with adaptive pre-training to deeply analyze the relationship between the structure and function of RNA.

![UTRGTF architecture](./figure1.png)

*Overview of the UTRGTF architecture.*

## ✨ Key Features

- **🕸️ Graph-Structure-Aware Encoder**: Heterogeneous graph construction involves modeling RNA sequences as a graph, including covalent main chains and secondary structure pairing bonds
- **🎛️ Adaptive Structure Masking Mechanism**: This mechanism incorporates the topological structure of RNA secondary structure and the thermal stability of base pairing
- **🤝 Dual-Task Collaborative Pre-training Strategy**: Predicts the nucleotide identities of masked nodes and whether candidate base-pairing edges exist.
- **📤 Downstream Task Transfer Learning Method**: This framework transfers the general RNA "language" learned during the pre-training process to specific tasks

## 📁 Datasets

Some files provided in this repository contain only the test split. The translation efficiency test file contains 10,652 records. The complete translation efficiency dataset used in the paper contains approximately 100,000 sequences.

The 3′ UTR stability files provide 9,000 labeled test records. The sequence file contains 90,000 rows. Match the IDs in the score workbook to select the labeled test records.

| Dataset | Files in this repository | Source |
|---------|--------------------------|--------|
| 3′ UTR stability | [`data/stability_score_test.xlsx`](./data/stability_score_test.xlsx) and [`data/stability_seq_test.txt`](./data/stability_seq_test.txt) | NCBI GEO (GSE106677) |
| 5′ UTR translation efficiency | [`data/tf_test.csv`](./data/tf_test.csv) | NCBI GEO (GSE114002, GSM3130435, and GSM3130436) |
| 3′ UTR RBP binding sites | [`data/rbp/dataset_test/`](./data/rbp/dataset_test/) | CLIP and eCLIP experiments |
| mRNA subcellular localization | [`data/loc/`](./data/loc/) | RNALocate v1.0 |

## 🗂️ Project Structure

| File | Description |
|------|-------------|
| `Model_r.py` | Fine-tuning script for 3′ UTR stability prediction |
| `Model_c.py` | Fine-tuning script for mRNA subcellular localization prediction |
| `pre_adaptive.py` | Pre-training script with adaptive structure masking |
| `pre_path.py` | Pre-training script with path-aware masking |
| `pre_random.py` | Pre-training script with random masking |
| `pre_span.py` | Pre-training script with span masking |

## ⚙️ Installation

### 1. Create a Python 3.11 environment

```bash
conda create -n UTRGTF python=3.11
conda activate UTRGTF
```

### 2. Install core dependencies

For the CUDA 12.8 setup below, use the PyTorch CUDA 12.8 package index.

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install torch-geometric==2.7.0
pip install pandas==2.3.3
pip install numpy==1.26.4
pip install ViennaRNA==2.7.0
pip install scikit-learn==1.7.2
pip install scipy==1.16.3
pip install tqdm==4.67.1
pip install openpyxl==3.1.5
```

### 3. Use the included checkpoint

Run these commands from the repository root. The scripts use the included [adaptive pre-training checkpoint](./checkpoints/utrg_adaptive_pretrained.pth) by default. To extract graph and node embeddings for the built-in example sequence, run:

```bash
python pre_adaptive.py
```

Use `--sequence` to supply a sequence or `--checkpoint` to load a different checkpoint.

### 4. Fine-tune on downstream tasks

Replace the example paths with your full task datasets. Both scripts run repeated 80/10/10 training, validation, and test splits and report the mean and standard deviation of test metrics. The repository defaults to seeds 42 through 46. Pass `--seeds` followed by the seeds from your experiment to reproduce specific splits. Reserve the published test splits for evaluation.

```bash
python Model_r.py --sequences "path/to/stability_sequences.txt" --scores "path/to/stability_scores.xlsx"
python Model_c.py --loc-csv "path/to/localization.csv"
```

- For stability, the tab-separated sequence file contains IDs and sequences with no header. The score workbook uses its first two columns for matching IDs and stability scores. The included weights initialize four graph Transformer layers, and the input embeddings stay frozen during fine-tuning. Use `--graph-cache` to cache graphs for a specific pair of input files.
- For localization, the CSV contains `Sequence` and `Label` columns. The first and last 35 nucleotides are folded separately and represented as disconnected subgraphs.
- Use `--checkpoint` to load a different pre-trained checkpoint or `--output` to change the output path. Multiple runs append their seed to the filename, for example `runs/best_stability_model_seed42.pth` and `runs/best_localization_model_seed42.pth`.

Use `--evaluate-checkpoint` to score a fine-tuned checkpoint on a fixed test dataset.

```bash
python Model_r.py --sequences data/stability_seq_test.txt --scores data/stability_score_test.xlsx --evaluate-checkpoint "runs/best_stability_model_seed42.pth"
python Model_c.py --loc-csv "path/to/localization_test.csv" --evaluate-checkpoint "runs/best_localization_model_seed42.pth"
```

Use a checkpoint trained and selected without the fixed test set. Pass its original pre-training checkpoint with `--checkpoint` if it differs from the included weights.

### 5. Run pre-training with your own data

Supply a training CSV with a `Sequence` column. Use `--sequence-column` if your file uses a different column name.

```bash
python pre_adaptive.py --input-csv "path/to/pretraining.csv"
```

The new checkpoint defaults to `runs/utrg_adaptive_pretrained.pth`. Use `--output` to change the destination.

Adaptive pre-training uses the first two visible GPUs when available. It also runs on a single GPU or CPU.

For each sampled base pair, pre-training removes both directed edges from the input graph and pairs the positive example with one non-paired, non-adjacent negative example.
The four scripts use fixed validation masks and report node and edge reconstruction losses averaged over their respective targets.

Run the masking ablations with the same training CSV.

```bash
python pre_random.py --input-csv "path/to/pretraining.csv"
python pre_path.py --input-csv "path/to/pretraining.csv"
python pre_span.py --input-csv "path/to/pretraining.csv"
```

Each ablation writes its own checkpoint under `runs/`. Use `--sequence-column` or `--output` to choose a different CSV column or output path.

## 🔄 Experimental Environment

- Operating system is Ubuntu 22.04
- CPU is Intel Core i9-14900KF
- GPUs are two NVIDIA GeForce RTX 5090 cards with 32 GB of VRAM each
- CUDA version is 12.8

## 📎 Supplementary Material

[UTRGTF Supplementary Material (PDF)](./UTRGTF_Supplement.pdf)

## 📧 Contact
If you have any questions about the code or the paper, you can contact me.
**📨 Email:** [225106011307@njiust.edu.cn](mailto:225106011307@njiust.edu.cn)
