
<p align="center">
  <h1 align="center">Golpo GPT 24M</h1>
  <p align="center">
    A 24.4M-parameter GPT-style language model built and trained from scratch using PyTorch.
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" alt="Python 3.11">
    <img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Parameters-24.4M-success" alt="24.4M parameters">
    <img src="https://img.shields.io/badge/Context-512_tokens-purple" alt="512 token context">
  </p>
</p>

---

## Overview

**Golpo GPT 24M** is a compact, decoder-only language model developed to generate short English stories.

Unlike projects that rely on pretrained language models or Hugging Face `transformers`, Golpo GPT implements its core components from scratch, including:

- Byte-level BPE tokenizer
- Token and positional embeddings
- Causal multi-head self-attention
- Transformer blocks
- Autoregressive text generation
- Training and checkpoint management

The model supports both structured prompt-guided generation and unprompted story generation.

It was trained on a single NVIDIA RTX 3050 Ti laptop GPU with 4 GB VRAM.

## Model at a Glance

| Specification | Value |
|:---|---:|
| Total parameters | **24,440,064** |
| Architecture | Decoder-only Transformer |
| Transformer blocks | 12 |
| Embedding dimension | 384 |
| Attention heads | 6 |
| Dimension per head | 64 |
| Feed-forward dimension | 1,536 |
| Context window | 512 tokens |
| Vocabulary size | 8,192 |
| Best validation loss | **1.8493** |
| Training steps | 20,000 |
| Training duration | ~4.5 hours |

## Architecture

Golpo GPT follows a GPT-style decoder-only Transformer architecture.

The input text is first tokenized and converted into embeddings. Positional information is then added before the sequence passes through 12 Transformer blocks.

Each block consists of causal multi-head self-attention, a feed-forward network, residual connections, and normalization. The final output projection predicts the next token.

<p align="center">
  <img src="final_gpt_model/modelarchi.png" alt="Golpo GPT 24M architecture" width="800">
  <br>
  <em>Figure 1. Golpo GPT 24M architecture.</em>
</p>

### Architecture Configuration

| Component | Configuration |
|:---|---:|
| Token embedding dimension | 384 |
| Number of Transformer blocks | 12 |
| Attention heads | 6 |
| Dimension per attention head | 64 |
| Feed-forward hidden dimension | 1,536 |
| Maximum sequence length | 512 |
| Vocabulary size | 8,192 |
| Positional encoding | Sinusoidal |
| Attention mechanism | Causal self-attention |

### Parameter Breakdown

The model contains approximately 24.4 million trainable parameters.

<details>
<summary><strong>View detailed parameter breakdown</strong></summary>

Let:

- `B` = batch size
- `T` = sequence length (maximum 512)
- `D` = embedding dimension (384)

| Component | Output Shape | Parameters |
|:---|:---|---:|
| Token embedding | `B × T × 384` | 3,145,728 |
| Positional encoding | `B × T × 384` | 0 (fixed) |
| Q, K, V projections (per block) | `B × 6 × T × 64` | 442,368 |
| Attention score calculation | `B × 6 × T × T` | 0 |
| Weighted value aggregation | `B × 6 × T × 64` | 0 |
| Attention output projection | `B × T × 384` | 147,456 |
| First normalization | `B × T × 384` | 768 |
| Feed-forward layer 1 | `B × T × 1,536` | 589,824 |
| Feed-forward layer 2 | `B × T × 384` | 589,824 |
| Second normalization | `B × T × 384` | 768 |
| **One Transformer block** | | **1,771,008** |
| **12 Transformer blocks** | | **21,252,096** |
| Output projection | `B × T × 8,192` | 0 (shared weights) |
| **Subtotal** | | **24,397,824** |

The subtotal above excludes linear-layer biases and the final normalization layer. Including these parameters gives the exact total of **24,440,064**.

The output projection shares its weights with the token embedding matrix.

</details>

## Dataset

Golpo GPT was trained on [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories), a dataset of short synthetic stories containing topic, theme, and style labels.

To support both conditional and unconditional generation, the training pipeline uses two different text formats.

### Training Formats

**Prompted stories — 80%**

```text
Topic: friendship | Theme: Kindness | Style: playful
Story: ...<|endoftext|>
```

**Unprompted stories — 20%**

```text
Story: ...<|endoftext|>
```

### Dataset Distribution

| Split | Number of Stories | Size |
|:---|---:|---:|
| Training | 2,115,696 | ~2.66 GB |
| Validation | 21,371 | ~26.8 MB |

## Training & Results

The model was trained for **20,000 optimization steps** on a single NVIDIA RTX 3050 Ti laptop GPU.

The training process took approximately 4.5 hours, with an average step time of 744 ms.

### Training Metrics

<p align="center">
  <img src="https://img.shields.io/badge/Best_Validation_Loss-1.8493-success" alt="Best validation loss 1.8493">
  <img src="https://img.shields.io/badge/Training_Steps-20,000-blue" alt="20,000 steps">
  <img src="https://img.shields.io/badge/Training_Time-4.5_hours-purple" alt="4.5 hours">
</p>

| Metric | Result |
|:---|---:|
| Total parameters | 24,440,064 |
| Best validation loss | **1.8493** at step 18,500 |
| Final training loss | 1.8238 |
| Final validation loss | 1.8502 |
| Random-guessing loss | 9.0109 |
| Reported peak VRAM usage | 2.77 / 4.3 GB |
| Average step time | ~744 ms |




### Training Visualization

<table>
  <tr>
    <th align="center">Training Timelapse</th>
    <th align="center">Training vs. Validation Loss</th>
  </tr>
  <tr>
    <td align="center" valign="middle">
      <img
        src="final_gpt_model/training_animation.gif"
        alt="Golpo GPT training timelapse"
        height="240">
    </td>
    <td align="center" valign="middle">
      <img
        src="final_gpt_model/loss_curve.png"
        alt="Training and validation loss curve"
        height="240">
    </td>
  </tr>
</table>

The training and validation losses remain close throughout the recorded training run, without a large divergence.

## Sample Generations

The following examples are unedited outputs generated by Golpo GPT using:

| Generation Parameter | Value |
|:---|---:|
| Temperature | 0.8 |
| Top-k | 50 |

<details>
<summary><strong>1. Prompt-guided story generation</strong></summary>

**Input prompt:**

```text
Topic: treasure hunts | Theme: Curiosity | Style: whimsical
Story:
```

**Generated output:**

> Across the field, a boy named Leo watched the sunset on a clear day. One morning, he noticed a kite flying high in the sky. "I want to fly it!" he shouted, filled with excitement. The kite danced among the clouds, and with a happy heart, he ran and tried to catch it.
>
> As he ran, the kite grew caught in a tree. "Oh great!" he cried, but the tree just laughed. "Don't worry! I will fly high!" With a new plan, he climbed the tree, reaching for the kite. The kite lifted him up, and then, he laughed, feeling like he was flying!
>
> The sun began to set, and Leo sat on the grass, breathing in the fresh air. "Today was fun!" he exclaimed, grinning. He learned that sometimes, a little courage can make a big difference. With a grin, he knew he could fly again, flying a kite and sharing his joy with others.

</details>

<details>
<summary><strong>2. Unprompted story generation</strong></summary>

**Input:**

```text
Story:
```

**Generated output:**

> Suddenly, a bright light appeared at the edge of the forest. It was a spaceship, glowing with colors and colors. Inside, a girl named Mia looked out the window. She saw a little robot named Spark. Spark was made of candy. Mia loved to eat and dance. It twirled and jumped, making her laugh. But when she asked Spark, Spark said, "What did you do for the first time?" Mia smiled and said, "I wanted to go home." Spark beeped, "But I learned a lot to fun!" Mia thought about this. It felt happy to have a friend like Mia.

</details>

The outputs demonstrate readable sentence-level generation, although narrative consistency and semantic coherence can weaken over longer passages.

More generated examples and an interactive story generator are available in [`Inference/inference_gpt.ipynb`](Inference/inference_gpt.ipynb).

## Implementation Details

All core model components are implemented in the `Modules/` directory.

| File | Responsibility |
|:---|:---|
| `tokenizer.py` | Byte-level BPE tokenizer, trained with 7,933 merges and an 8,192-token vocabulary. |
| `embeddings.py` | Token embeddings and fixed sinusoidal positional encoding. |
| `MHA.py` | Causal multi-head self-attention. |
| `transformer.py` | Transformer block with attention, feed-forward layers, residual connections, and normalization. |
| `gpt.py` | Complete GPT model with forward propagation and autoregressive generation. |

### Tokenizer Details

The tokenizer is implemented from scratch using byte-level Byte Pair Encoding (BPE).

| Property | Value |
|:---|---:|
| Tokenization method | Byte-level BPE |
| Vocabulary size | 8,192 |
| Number of merges | 7,933 |
| Average compression | ~4.34 bytes/token |
| Special tokens | <code>&lt;&#124;user&#124;&gt;</code>, <code>&lt;&#124;assistant&#124;&gt;</code>, <code>&lt;&#124;endoftext&#124;&gt;</code> |


The tokenizer reproduces the original text exactly during decoding.

## Repository Structure

```text
golpoGPT24M/
│
├── Modules/
│   ├── tokenizer.py
│   ├── embeddings.py
│   ├── MHA.py
│   ├── transformer.py
│   └── gpt.py
│
├── Train/
│   ├── dataprep.ipynb
│   ├── train_tokenizer.ipynb
│   └── train_gpt.ipynb
│
├── Inference/
│   ├── inference_tokenizer.ipynb
│   └── inference_gpt.ipynb
│
├── final_gpt_model/
│   ├── config.json
│   ├── model.pt
│   ├── modelarchi.png
│   ├── loss_curve.png
│   └── training_animation.gif
│
├── weights/
├── checkpoints/
├── Data/
│
├── requirements.txt
└── README.md
```

**Note:** Dataset files, tokenizer artifacts, model weights, and checkpoints are Git-ignored. The files shown under `final_gpt_model/` represent the expected local artifacts; their availability depends on how the repository is distributed. They must be present locally for the corresponding inference steps.

## Getting Started

### Requirements

- Python 3.11
- PyTorch
- Packages listed in `requirements.txt`
- CUDA-compatible NVIDIA GPU for GPU training (optional for CPU execution)

### 1. Clone the Repository

```powershell
git clone <repository-url>
cd golpoGPT24M

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Replace `<repository-url>` with your repository URL.

For a different CUDA version or CPU-only setup, install the appropriate PyTorch build from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 2. Prepare the Dataset

Download the [SimpleStories dataset](https://huggingface.co/datasets/SimpleStories/SimpleStories) parquet files and place them inside the `Data/` directory.

Execute the notebooks in the following order:

1. `Train/dataprep.ipynb`
2. `Train/train_tokenizer.ipynb`
3. `Train/train_gpt.ipynb`

### 3. Generate Stories

Open [`Inference/inference_gpt.ipynb`](Inference/inference_gpt.ipynb) to explore story generation, or use the following Python example.

The trained model and tokenizer files must first be available inside `final_gpt_model/`.

```python
import json
import torch

from Modules.gpt import GPT
from Modules.tokenizer import BPETokenizer


# Load model configuration
with open("final_gpt_model/config.json", encoding="utf-8") as file:
    config = json.load(file)

# Select device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer
tokenizer = BPETokenizer()
tokenizer.load_tokenizer("final_gpt_model/merges.json")

# Initialize model
model = GPT(**config["model_config"]).to(device)

# Load trained weights
state_dict = torch.load(
    "final_gpt_model/model.pt",
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

# Prepare input prompt
prompt = (
    "Topic: friendship | "
    "Theme: Kindness | "
    "Style: playful\n"
    "Story:"
)

input_ids = torch.tensor(
    [tokenizer.encode(prompt)],
    dtype=torch.long,
    device=device
)

# Generate story
with torch.inference_mode():
    output = model.generate(
        input_ids,
        max_new_tokens=250,
        temperature=0.8,
        top_k=50
    )

# Remove end-of-text token
tokens = output[0].tolist()

if tokenizer.EOT_id in tokens:
    tokens = tokens[:tokens.index(tokenizer.EOT_id)]

# Decode generated tokens
print(tokenizer.decode(tokens))
```

## Model Scale Comparison

The following comparison illustrates the difference in model configurations. It is not a direct comparison of generation quality or benchmark performance.

| Specification | Golpo GPT 24M | GPT-1 | GPT-2 Small |
|:---|---:|---:|---:|
| Parameters | **24.4M** | 117M | 124M |
| Layers | 12 | 12 | 12 |
| Embedding dimension | 384 | 768 | 768 |
| Attention heads | 6 | 12 | 12 |
| Context length | 512 | 512 | 1,024 |
| Vocabulary size | 8,192 | 40,478 | 50,257 |

Golpo GPT is approximately five times smaller than GPT-1 and GPT-2 Small. It is designed as a compact language-modeling project that can be trained on limited hardware, rather than as a general-purpose assistant.

## Limitations

- **Model capacity:** Its 24.4M parameters limit its ability to capture complex language patterns.
- **Context length:** The model supports a maximum context of 512 tokens.
- **Narrative consistency:** Generated stories may lose plot coherence over longer passages.
- **Domain scope:** The model is trained specifically for short English story generation and is not designed for general-purpose conversational tasks.
- **Hardware constraints:** The architecture and training configuration were selected for limited consumer GPU resources.

## Project Scope

Golpo GPT 24M explores the complete lifecycle of building a small GPT-style language model, from tokenization and embedding representations to Transformer architecture, training, and autoregressive generation.

The primary objective was to understand and implement the fundamental mechanisms behind modern language models without relying on pretrained model architectures or high-level Transformer libraries.

**Built from scratch. Trained on consumer hardware.**
