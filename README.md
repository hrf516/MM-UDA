<h1 align="center">MM-UDA</h1>

<p align="center">
  <strong>Unsupervised Domain Specialization for Multimodal Embeddings</strong><br>
  EMNLP 2026
</p>

<p align="center">
  <a href="https://acl-demo-anonymous.github.io">Interactive Demo</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#data-and-models">Data &amp; Models</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.6">
</p>

## Overview

MM-UDA specializes general-purpose multimodal embeddings for a target domain through unsupervised, two-stage contrastive learning. The implementation supports **Omni**, **GME**, and **BGE**, with experiments across games, movies, and books.

1. **Initial specialization.** Construct positive and negative training pairs from pretrained embeddings, fine-tune with LoRA, and update the embedding database across training rounds.
2. **Comparative refinement.** Compare retrieval results from the base and fine-tuned models to select training samples for further specialization.

The [interactive demo](https://acl-demo-anonymous.github.io) presents retrieval examples before and after fine-tuning.

| Backend | Pretrained model | Implementation | Transformers |
|:--|:--|:--|:--|
| **Omni** | [OmniEmbed-v0.1](https://huggingface.co/Tevatron/OmniEmbed-v0.1) | [`Omni/`](Omni/) | 4.52.4 |
| **GME** | [GME-Qwen2-VL-7B-Instruct](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-7B-Instruct) | [`GME/`](GME/) | 4.51.3 |
| **BGE** | [BGE-VL-MLLM-S2](https://huggingface.co/BAAI/BGE-VL-MLLM-S2) | [`BGE/`](BGE/) | 4.51.3 |

## Installation

Use Python 3.10+ and a CUDA-capable GPU. Create a separate environment for each backend to keep its Transformers version compatible with the model implementation.

```bash
git clone https://github.com/hrf516/MM-UDA.git
cd MM-UDA

python -m venv .venv-gme
source .venv-gme/bin/activate
pip install -r GME/requirements.txt
```

For another backend, install `Omni/requirements.txt` or `BGE/requirements.txt` in its own environment. The requirements pin PyTorch 2.6.0; use a CUDA build compatible with your driver. Model computation runs on GPU, while FAISS indexes run on CPU. FlashAttention is optional, with PyTorch SDPA used when it is unavailable.

## Data and Models

### Datasets

Download the datasets from their original sources and prepare a metadata CSV with `id`, `name`, and `description` columns. For fused text–image embeddings, image filenames should match the item ID, such as `123.jpg` or `123.png`.

| Dataset | Domain | Visual content | Source |
|:--|:--|:--|:--|
| Steam | Games | Game covers | [Steam Games Dataset](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset) |
| Letterboxd | Movies | Movie posters | [Letterboxd Dataset](https://www.kaggle.com/datasets/gsimonx37/letterboxd) |
| Goodreads | Books | Book covers | [Goodreads Book Graph](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html) |

The training scripts use the following layout relative to the repository root. Update their paths to match your local files.

```text
MM-UDA/
├── models/                         # Model checkpoints and processor files
├── Steam/
│   ├── images/
│   └── detailed_description.csv
├── Letterboxd/
│   ├── posters_cleaned/
│   └── movies.csv
├── Goodreads/
│   ├── book_covers/
│   └── merged_set.csv
├── BGE/
├── GME/
└── Omni/
```

### Model checkpoints

Place each model's checkpoint and processor files under `models/`, and set `MODEL_PATH` in the corresponding training script.

For Omni, the training code expects a complete Thinker checkpoint. The [OmniEmbed-v0.1 release](https://huggingface.co/Tevatron/OmniEmbed-v0.1) contains an adapter; merge it with its [base Thinker model](https://huggingface.co/Tevatron/Qwen2.5-Omni-7B-Thinker) and save the processor files before using it as the initial model.

### Initial embeddings

Stage 1 starts from an existing embedding database. Generate it with the selected backend before launching training. For example, using **GME on Steam**:

```bash
cd GME

CUDA_VISIBLE_DEVICES=0 python generate_embedding_gme.py \
    --model_path ../models/gme-Qwen2-VL-7B-Instruct \
    --csv_file ../Steam/detailed_description.csv \
    --image_dir ../Steam/images \
    --output_dir ./embeddings/Steam \
    --generate_text \
    --generate_image \
    --generate_fused
```

The initial database must include `text_embeddings.pkl`, `text_metadata.json`, `image_embeddings.pkl`, and `image_metadata.json`. Set `BASE_DATA_PATH` in the training script to this directory.

For Omni and BGE, use `generate_embedding.py` and `generate_embedding_bge.py`, respectively. Run each script with `--help` for its model and data arguments.

## Training

Run commands from the selected backend's directory. Before launching, configure `MODEL_PATH`, `IMAGE_DIR`, `CSV_FILE`, `BASE_DATA_PATH`, and the output directories in the chosen script.

| Dataset | Training entry point |
|:--|:--|
| Steam | `run_main_steam.sh` |
| Letterboxd | `run_main_letterboxd.sh` |
| Goodreads | `run_main_goodreads.sh` |

For example, from `GME/`:

```bash
CUDA_VISIBLE_DEVICES=0 bash run_main_steam.sh
```

Each script runs both stages. Adjust the round counts, epochs, batch sizes, and learning rate in the script, or use `python main.py --help` to inspect the available options.

Outputs are organized by stage and round, including training pairs, LoRA weights, final checkpoints, and embeddings used by subsequent rounds. Merged checkpoints can be enabled with `--save_merged_model` or disabled with `--no-save_merged_model`.

## Evaluation

Configure `run_evaluate.sh` with the model checkpoint, embedding directory, query files, and output path, then run it from the backend directory:

```bash
CUDA_VISIBLE_DEVICES=0 bash run_evaluate.sh
```

To evaluate a fine-tuned adapter, use the script's LoRA example and set `LORA_PATH` to the saved adapter directory. Generate the retrieval database with the same model and adapter used for query encoding.

The evaluation scripts support fused, text, image, and cross-modal retrieval, and write JSON reports with **Hit@1/3/5/10** and **MRR**.

<details>
<summary><strong>Repository guide</strong></summary>

Each backend follows the same structure:

| File or directory | Purpose |
|:--|:--|
| `main.py` | Two-stage training pipeline |
| `data/` | Dataset loading and batch collation |
| `model/` | Contrastive training interface |
| `data_preparation.py` | Initial training-pair construction |
| `data_preparation_enhance.py` | Comparative sample selection |
| `generate_embedding*.py` | Text, image, and fused embedding export |
| `evaluate_model*.py` | Retrieval evaluation |
| `run_main_*.sh` | Dataset-specific training examples |
| `run_evaluate.sh` | Evaluation example |
| `requirements.txt` | Backend-specific dependencies |

</details>

## Acknowledgements

This implementation builds on [OmniEmbed](https://huggingface.co/Tevatron/OmniEmbed-v0.1), [GME](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-7B-Instruct), [BGE](https://huggingface.co/BAAI/BGE-VL-MLLM-S2), and the [Hugging Face](https://huggingface.co/) ecosystem. We thank the model and dataset authors for making their work available.
