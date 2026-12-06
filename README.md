# 🎯 Unsupervised Domain Specialization for Multimodal Embeddings

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-red.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <a href="https://acl-demo-anonymous.github.io"><img src="https://img.shields.io/badge/Demo-Online-brightgreen.svg" alt="Demo"></a>
</p>

A unified training framework for multi-modal embedding models with two-stage contrastive learning pipeline. Supports **Omni**, **GME**, and **BGE** models across multiple datasets.

## 🌐 Demo

👉 **[Online Demo](https://acl-demo-anonymous.github.io)** - Compare retrieval results before and after fine-tuning!

## ✨ Features

- 🎛️ **Multiple Models**: Support for Qwen2.5-OmniEmbed-v0.1, GME-Qwen2-VL-7B-Instruct, and BGE-VL-MLLM-S2
- 📊 **Multiple Datasets**: Steam, Letterboxd, and Goodreads
- ⚡ **LoRA Fine-tuning**: Parameter-efficient training with PEFT

## 📁 Project Structure

```
├── Omni/                    # Qwen2.5-OmniEmbed-v0.1
│   ├── main.py              # Main training script
│   ├── run_main_steam.sh    # Steam dataset training
│   ├── run_main_letterboxd.sh
│   ├── run_main_goodreads.sh
│   └── run_evaluate.sh      # Evaluation script
├── GME/                     # GME-Qwen2-VL-7B-Instruct
│   ├── main.py
│   ├── run_main_steam.sh
│   ├── run_main_letterboxd.sh
│   ├── run_main_goodreads.sh
│   └── run_evaluate.sh
├── BGE/                     # BGE-VL-MLLM-S2
│   ├── main.py
│   ├── run_main_steam.sh
│   ├── run_main_letterboxd.sh
│   ├── run_main_goodreads.sh
│   └── run_evaluate.sh
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Installation

# Install dependencies
```bash
pip install -r requirements.txt
```

### Training

```bash
# Navigate to model directory
cd Omni  # or GME / BGE

# Run training on specific dataset
bash run_main_steam.sh
bash run_main_letterboxd.sh
bash run_main_goodreads.sh
```

### Evaluation

```bash
# Run evaluation after training
bash run_evaluate.sh
```

## 📊 Datasets

| Dataset | Domain | Images |
|---------|--------|--------|
| [Steam](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset) | Games | Game covers |
| [Letterboxd](https://www.kaggle.com/datasets/gsimonx37/letterboxd) | Movies | Movie posters |
| [Goodreads](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html) | Books | Book covers |

### Data Preparation

Organize your data as follows:

```
├── Steam/
│   ├── images/
│   └── detailed_description.csv
├── Letterboxd/
│   ├── posters_cleaned/
│   └── movies.csv
└── Goodreads/
    ├── book_covers/
    └── merged_set.csv
```

## 🙏 Acknowledgements

- [Qwen](https://huggingface.co/Tevatron/OmniEmbed-v0.1) for Qwen2.5-OmniEmbed-v0.1
- [GME](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-7B-Instruct) for GME-Qwen2-VL-7B-Instruct
- [BGE](https://huggingface.co/BAAI/BGE-VL-MLLM-S2) for BGE-VL-MLLM-S2
