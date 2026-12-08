# Golpo GPT 2.0 📖

**Golpo GPT 2.0** is a **24.4M-parameter** GPT-style decoder-only language model trained to write short English stories — either steered by a structured prompt (`Topic | Theme | Style`) or generated freely from scratch.

Every component of this project — the byte-level BPE tokenizer, token and sinusoidal positional embeddings, causal multi-head self-attention, pre-LayerNorm transformer blocks, weight-tied language model head, and training loop — is built **from scratch in PyTorch**, without Hugging Face `transformers` or any pre-trained weights.

---

## Highlights & What's New in 2.0

- **3.6× larger model** than Golpo GPT 1.0: scaled from `6.8M` → **`24,440,064` parameters** (`12` layers, `384` embedding dim, `6` attention heads, `512`-token context window).
- **Modern GPT-2 style blocks**: Pre-LayerNorm residuals, `4×` GELU feed-forward networks (`1,536` hidden dim), and **weight tying** between the token embedding table and output projection.
- **Controlled story generation**: trained on **[SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories)** with an 80/20 mix of conditioned (`Topic | Theme | Style`) and unprompted stories.
- **Laptop-GPU friendly training pipeline**: `uint16` memory-mapped token cache, `bfloat16` + TF32 mixed precision, automatic VRAM probing (`find_micro_batch_size`) with gradient accumulation, warmup + cosine LR decay, and atomic resumable checkpoints.
- **Stronger convergence**: best validation loss dropped to **`1.8493`** (perplexity **`6.36`**) at step `18,500`, fitting comfortably in **`2.77 / 4.3 GB`** VRAM on an **NVIDIA GeForce RTX 3050 Ti Laptop GPU**.

---

## Architecture

```mermaid
flowchart TD
    IN["Input Token IDs (B, T) — up to 512 tokens"] --> EMB["Token Embedding (8,192 → 384)"]
    EMB --> POS["+ Sinusoidal Positional Encoding (512 × 384, fixed buffer)"]
    POS --> DROP["Dropout (p = 0.1)"]

    subgraph BLOCKS["12 × Pre-LayerNorm Transformer Block"]
        direction TB
        LN1["LayerNorm (384)"] --> MHA["Causal Multi-Head Attention (6 heads × 64 dim, tril mask)"]
        MHA --> RES1["Residual Add (+)"]
        RES1 --> LN2["LayerNorm (384)"]
        LN2 --> FFN["Feed-Forward MLP (384 → 1,536 → 384, GELU + Dropout)"]
        FFN --> RES2["Residual Add (+)"]
    end

    DROP --> LN1
    RES2 --> FLN["Final LayerNorm (384)"]
    FLN --> HEAD["LM Head Linear (384 → 8,192, bias=False, weight-tied)"]
    HEAD --> OUT["Logits (B, T, 8,192) → Cross-Entropy / Top-k Sampling"]
```

### Parameter Breakdown

| Component | Configuration | Parameters | Share |
|---|---|---:|---:|
| Token Embedding (tied with LM Head) | `8,192 × 384` | 3,145,728 | 12.87% |
| Positional Encoding | Fixed sinusoidal buffer (`512 × 384`) | 0 | 0.00% |
| 12 × Transformer Blocks | `12 × 1,774,464` (MHA + GELU FFN + 2× LayerNorm) | 21,293,568 | 87.13% |
| Final LayerNorm | `384` weight + `384` bias | 768 | <0.01% |
| **Total Trainable Parameters** | **Tied weights counted once** | **24,440,064** | **100.00%** |

---

## What I Built

### 1. Byte-Level BPE Tokenizer (`Modules/tokenizer.py`)
A GPT-2 style **byte-level Byte Pair Encoding (BPE)** tokenizer built from scratch (`BPETokenizer` and `Helpers`):
- Starts from the **256** raw UTF-8 bytes (`0–255`), learns **7,933** merges on `Data/train.txt` (in ~20.3 minutes), and reserves **3 special tokens** at the end of the vocabulary for a total size of **8,192** tokens:
  - `<|user|>` → ID `8189`
  - `<|assistant|>` → ID `8190`
  - `<|endoftext|>` → ID `8191` (marks story boundaries)
- Uses a custom regex pre-tokenizer (`WORD_PATTERN`) that handles English words, punctuation, and whitespace (and also supports Bengali Unicode `\u0980-\u09FF` plus ZWNJ/ZWJ), while splitting around special tokens so merges never cross document or turn boundaries.
- Includes word-level caching (`word_cache`), lossless round-trip verification (`decode(encode(text)) == text`), and achieves **4.34 bytes/token** compression on validation text (`200,000 bytes → 46,118 tokens`).
- Trained via `Train/train_tokenizer.ipynb`, saved to `weights/vocab.json` & `weights/merges.json`, and inspected via `Inference/inference_tokenizer.ipynb`.

### 2. Embeddings & Positional Encoding (`Modules/embeddings.py`)
- **`EmbeddingLayer`**: maps token IDs to `384`-dimensional learned vectors.
- **`PositionalEmbedding`**: precomputes a fixed sinusoidal positional encoding matrix (`PEM`) up to `max_len = 512` and registers it as a non-persistent buffer moved automatically with the model.

### 3. Causal Multi-Head Attention (`Modules/MHA.py`)
- **`MultiHeadAttention`**: projects inputs with `W_q`, `W_k`, `W_v` (`384 → 384`), splits into **6 heads** (`64` dims per head), computes scaled dot-product attention with a lower-triangular causal mask (`torch.tril`) to block future tokens, applies attention dropout (`0.1`), merges heads, and projects through `W_o` with residual dropout (`0.1`).

### 4. Transformer Block (`Modules/transformer.py`)
- **`FeedForward`**: `384 → 1,536 → 384` (`4×` expansion) with **GELU** activation and dropout (`0.1`).
- **`TransformerBlock`**: Pre-LayerNorm residual block (`X + Attention(LN(X))` followed by `X + FFN(LN(X))`).

### 5. Full GPT Model (`Modules/gpt.py`)
- **`GPT`**: combines `EmbeddingLayer`, `PositionalEmbedding`, dropout, `N` stacked `TransformerBlock`s (`12` in the trained config), `final_norm`, and bias-free `lm_head`.
- Initializes `Linear` and `Embedding` weights from $\mathcal{N}(0, 0.02)$ (biases to `0`), then ties `lm_head.weight` directly to `token_embedding.embedding.weight`.
- Provides `forward(token_ids, targets=None)` for cross-entropy training and `generate(token_ids, max_new_tokens, temperature=1.0, top_k=None)` for context-cropped autoregressive sampling.

### 6. Training & Monitoring Pipeline (`Train/train_gpt.ipynb`)
- **One-time binary token cache**: encodes `train.txt` and `val.txt` into `uint16` binary streams (`Data/tokens/train.bin`, `validation.bin`) and samples random `512`-token windows via `np.memmap`.
- **Automatic GPU memory fitting**: probes real forward+backward passes (`find_micro_batch_size`, `VRAM_SAFETY = 0.85`) to pick the largest micro-batch that fits VRAM, then accumulates gradients up to effective `BATCH_SIZE = 32` sequences (**16,384 tokens/step**).
- **Optimization**: fused `AdamW` ($\beta_1 = 0.9, \beta_2 = 0.95$, weight decay `0.1` on ≥2D tensors only, `0.0` on biases and LayerNorms), gradient clipping at `1.0`, `bfloat16` autocast + TF32, linear warmup (`500` steps) to `6e-4`, followed by cosine decay down to `6e-5` over `20,000` steps.
- **Resumable checkpoints & export**: writes atomic checkpoints to `checkpoints/last.pt` (model, optimizer, history, RNG states) and `checkpoints/best.pt`, records a live 3-panel training dashboard into `final_gpt_model/training_animation.gif`, and exports the best checkpoint to `final_gpt_model/`.

---

## Dataset

Golpo GPT 2.0 is trained on **[SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories)**, a dataset of synthetic short stories generated with `gpt-4o-mini-2024-07-18` and annotated with `topic`, `theme`, and `style` metadata.

`Train/dataprep.ipynb` converts the Parquet shards (`7` train + `1` test) into `Data/train.txt` and `Data/val.txt`, formatting **80%** of stories with conditioning headers and **20%** unprompted (`UNPROMPTED_CHANCE = 0.20`, `seed = 42`):

```text
# Prompted (80%)
Topic: friendship | Theme: Kindness | Style: playful
Story: ...<|endoftext|>

# Unprompted (20%)
Story: ...<|endoftext|>
```

| Split | Source Shards | Prompted Stories | Unprompted Stories | Total Stories | Text Size | Cached Tokens (`.bin`) |
|---|---|---:|---:|---:|---:|---:|
| **Train** | `train-00000..00006` | 1,692,613 | 423,083 | **2,115,696** | ~2.66 GB | 160,309,358 *(first 700M chars)* |
| **Validation** | `test-00000` | 17,007 | 4,364 | **21,371** | ~26.8 MB | 6,394,549 *(full split)* |

---

## Training Results & Visualizations

The model completed all **`20,000` steps** (~**327.68M tokens seen**, ~**2.04 epochs** over `train.bin`) on a single **NVIDIA GeForce RTX 3050 Ti Laptop GPU (4.3 GB VRAM)** in ~**4.5 hours** (`~744 ms/step`, peak VRAM **`2.77 / 4.3 GB`**).

| Metric | Value |
|---|---|
| **Parameters** | 24,440,064 (24.44M) |
| **Random Guessing Baseline** ($\ln 8192$) | 9.0109 (PPL 8,192) |
| **Best Validation Loss** | **1.8493** at step **18,500** (**PPL 6.36**) |
| **Training Loss at Best Step** | **1.8305** (**PPL 6.24**) |
| **Final Step (20,000) Train / Val Loss** | 1.8238 / 1.8502 (Val PPL 6.36) |
| **Effective Batch Size** | 32 sequences × 512 tokens = 16,384 tokens/step |
| **Peak VRAM / Speed** | 2.77 / 4.3 GB · ~744 ms/step |
| **Stop Reason** | Reached `MAX_STEPS` (`20,000`) |

### Training Dashboard Animation

Live progression of **Loss** (vs. random-guessing baseline), **Learning Rate Schedule** (500-step linear warmup + cosine decay), and **Gradient Norm** (vs. `1.0` clip threshold) captured across all 20,000 steps (`final_gpt_model/training_animation.gif`):

![Training dashboard animation](final_gpt_model/training_animation.gif)

### Training vs. Validation Loss Curve

Evaluation loss recorded every `500` steps (`50` evaluation batches per split), showing near-zero overfitting (`0.0188` train/val gap at the best checkpoint) (`final_gpt_model/loss_curve.png`):

![Training and validation loss curve](final_gpt_model/loss_curve.png)

### Loss Progression Milestones

| Step | Train Loss | Validation Loss | Validation Perplexity | Learning Rate |
|---:|---:|---:|---:|---:|
| 0 *(random)* | — | 9.0109 | 8,192.00 | — |
| 500 | 4.5658 | 4.5679 | 96.34 | `6.00e-04` |
| 1,000 | 3.5176 | 3.5264 | 34.00 | `5.99e-04` |
| 2,000 | 2.8742 | 2.8798 | 17.81 | `5.92e-04` |
| 5,000 | 2.2671 | 2.2860 | 9.84 | `5.32e-04` |
| 10,000 | 1.9961 | 2.0038 | 7.42 | `3.41e-04` |
| 15,000 | 1.8796 | 1.8947 | 6.65 | `1.43e-04` |
| **18,500 *(best)*** | **1.8305** | **1.8493** | **6.36** | **`6.79e-05`** |
| 20,000 *(final)* | 1.8238 | 1.8502 | 6.36 | `6.00e-05` |

---

## Sample Generated Stories

Unedited stories generated by the exported `final_gpt_model/model.pt` checkpoint (`temperature=0.8`, `top_k=50`, stopped naturally at `<|endoftext|>`):

**Prompted (`Topic: treasure hunts | Theme: Curiosity | Style: whimsical`):**
> Across the field, a boy named Leo watched the sunset on a clear day. One morning, he noticed a kite flying high in the sky. "I want to fly it!" he shouted, filled with excitement. The kite danced among the clouds, and with a happy heart, he ran and tried to catch it.
>
> As he ran, the kite grew caught in a tree. "Oh great!" he cried, but the tree just laughed. "Don't worry! I will fly high!" With a new plan, he climbed the tree, reaching for the kite. The kite lifted him up, and then, he laughed, feeling like he was flying!
>
> The sun began to set, and Leo sat on the grass, breathing in the fresh air. "Today was fun!" he exclaimed, grinning. He learned that sometimes, a little courage can make a big difference. With a grin, he knew he could fly again, flying a kite and sharing his joy with others.

**Unprompted (`Story:`):**
> Suddenly, a bright light appeared at the edge of the forest. It was a spaceship, glowing with colors and colors. Inside, a girl named Mia looked out the window. She saw a little robot named Spark. Spark was made of candy. Mia loved to eat and dance. It twirled and jumped, making her laugh. But when she asked Spark, Spark said, "What did you do for the first time?" Mia smiled and said, "I wanted to go home." Spark beeped, "But I learned a lot to fun!" Mia thought about this. It felt happy to have a friend like Mia.

---

## Before You Judge It With ChatGPT…

Here is how **Golpo GPT 2.0** compares to **Golpo GPT 1.0**, **GPT-1**, and **GPT-2 Small**:

| Parameter | Golpo GPT 1.0 | Golpo GPT 2.0 | GPT-1 | GPT-2 Small |
|---|---:|---:|---:|---:|
| Total parameters | 6.8 M | $\color{red}{\textbf{24.4 M}}$ | 117 M | 124 M |
| Transformer layers | 6 | $\color{red}{\textbf{12}}$ | 12 | 12 |
| Embedding dimension | 256 | $\color{red}{\textbf{384}}$ | 768 | 768 |
| Attention heads | 8 | $\color{red}{\textbf{6}}$ | 12 | 12 |
| Feed-forward dimension | 1,024 | $\color{red}{\textbf{1{,}536}}$ | 3,072 | 3,072 |
| Context length | 256 | $\color{red}{\textbf{512}}$ | 512 | 1,024 |
| Vocabulary size | 8,192 | $\color{red}{\textbf{8{,}192}}$ | 40,478 | 50,257 |
| Best validation loss | 2.0385 | $\color{red}{\textbf{1.8493}}$ | — | — |

Golpo GPT 2.0 is **3.6× larger** than Golpo GPT 1.0, yet still about **4.8× smaller** than GPT-1 and **5.1× smaller** than GPT-2 Small — trained from scratch in ~4.5 hours on a 4 GB laptop GPU.

---

## Project Structure

```text
golpoGPT2.0/
├── Modules/
│   ├── tokenizer.py                  # Byte-level BPE tokenizer (train, encode, decode, save, load)
│   ├── embeddings.py                 # Learned token embedding + fixed sinusoidal positional encoding
│   ├── MHA.py                        # Causal multi-head self-attention
│   ├── transformer.py                # GELU FeedForward + Pre-LN TransformerBlock
│   └── gpt.py                        # Full GPT model (weight tying, loss, top-k text generation)
├── Train/
│   ├── dataprep.ipynb                # Converts SimpleStories parquet shards → Data/train.txt & val.txt
│   ├── train_tokenizer.ipynb         # Trains 8,192-vocab BPE tokenizer → weights/
│   └── train_gpt.ipynb               # Token caching, auto-VRAM training loop, GIF builder & export
├── Inference/
│   ├── inference_tokenizer.ipynb     # Interactive BPE encode/decode & token-byte inspection
│   └── inference_gpt.ipynb           # Placeholder for standalone GPT inference notebook
├── final_gpt_model/
│   ├── config.json                   # Model hyperparameters & training summary
│   ├── loss_history.json             # Full logged loss, LR, and gradient norm history
│   ├── loss_curve.png                # Train vs. validation loss graph
│   ├── training_animation.gif        # Animated 3-panel training dashboard (steps 100 → 20,000)
│   ├── merges.json                   # Exported BPE merge rules (7,933 merges)
│   ├── vocab.json                    # Exported human-readable vocabulary (8,192 tokens)
│   └── model.pt                      # Exported best model weights (gitignored)
├── weights/                          # Tokenizer weights (merges.json, vocab.json; gitignored)
├── checkpoints/                      # Resumable checkpoints (last.pt, best.pt, frames/; gitignored)
├── Data/                             # SimpleStories parquets, text splits & .bin tokens (gitignored)
├── requirements.txt                  # Python dependencies
└── Readme.md
```

---

## How to Run

### 1. Install Dependencies (Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(If you have a different CUDA version or are running on CPU, install the matching `torch` build from [pytorch.org](https://pytorch.org/get-started/locally/) alongside `numpy`, `pandas`, `pyarrow`, `matplotlib`, `pillow`, and `ipykernel`.)*

### 2. Prepare Data, Train Tokenizer, and Train GPT

1. **Download the dataset**: Place the [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories) Parquet shards (`train-00000-of-00007.parquet` … `train-00006-of-00007.parquet` and `test-00000-of-00001.parquet`) inside `Data/`.
2. **Build text splits**: Run `Train/dataprep.ipynb` to generate `Data/train.txt` and `Data/val.txt`.
3. **Train the tokenizer**: Run `Train/train_tokenizer.ipynb` to train the 8,192-token BPE tokenizer and save `weights/vocab.json` & `weights/merges.json` (optionally test it in `Inference/inference_tokenizer.ipynb`).
4. **Train the GPT model**: Run `Train/train_gpt.ipynb` — it caches `Data/tokens/*.bin`, automatically fits the micro-batch size to your GPU VRAM, saves resumable checkpoints in `checkpoints/`, builds `final_gpt_model/training_animation.gif` and `final_gpt_model/loss_curve.png`, and exports the best checkpoint to `final_gpt_model/`.

### 3. Generate Stories from `final_gpt_model/`

You can sample stories directly in **Section 10** of `Train/train_gpt.ipynb`, or run a standalone Python snippet against the exported files in `final_gpt_model/`:

```python
import json
import torch
from Modules.gpt import GPT
from Modules.tokenizer import BPETokenizer

with open("final_gpt_model/config.json", encoding="utf-8") as f:
    cfg = json.load(f)

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = BPETokenizer()
tokenizer.load_tokenizer("final_gpt_model/merges.json")

model = GPT(**cfg["model_config"]).to(device)
model.load_state_dict(torch.load("final_gpt_model/model.pt", map_location=device, weights_only=True))
model.eval()

prompt = "Topic: friendship | Theme: Kindness | Style: playful\nStory:"
ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)

with torch.no_grad():
    out = model.generate(ids, max_new_tokens=250, temperature=0.8, top_k=50)

tokens = out[0].tolist()
if tokenizer.EOT_id in tokens:
    tokens = tokens[:tokens.index(tokenizer.EOT_id)]

print(tokenizer.decode(tokens))
```
