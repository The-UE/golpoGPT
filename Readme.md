# Golpo GPT 24M 📖

Golpo GPT 24M is a 24.4M-parameter, decoder-only language model that generates short English stories. Generation can be guided with a structured prompt (`Topic | Theme | Style`) or run without a prompt.

All components are implemented from scratch in PyTorch, without Hugging Face `transformers` or pretrained weights: the tokenizer, embeddings, attention, transformer blocks, model, and training loop.

---

## Highlights

- **Model:** 24,440,064 parameters, 12 layers, 384 embedding size, 6 attention heads, 512-token context window.
- **Result:** best validation loss of **1.8493** at step 18,500.
- **Controllable generation:** trained on a mix of prompted (80%) and unprompted (20%) stories, so it supports both modes.
- **Low hardware requirements:** trained in about 4.5 hours on a single 4 GB laptop GPU (NVIDIA RTX 3050 Ti)
- **Resumable training:** checkpoints are written safely and training can be resumed at any point.

---

## Implementation

All model code is in `Modules/`:

| File | Description |
|---|---|
| `tokenizer.py` | Byte-level BPE tokenizer, implemented from scratch. Trained on the dataset with 7,933 merges for a vocabulary of 8,192 tokens, including special tokens `<\|user\|>`, `<\|assistant\|>` and `<\|endoftext\|>`. Achieves about 4.34 bytes per token, and decoding reproduces the original text exactly. |
| `embeddings.py` | Token embeddings and fixed sinusoidal positional encoding. |
| `MHA.py` | Causal multi-head self-attention. Each position can only attend to earlier positions. |
| `transformer.py` | Transformer block: attention and feed-forward layers with residual connections. |
| `gpt.py` | Full model, with a `forward` method for training and a `generate` method for sampling. |

The training notebook (`Train/train_gpt.ipynb`) automatically selects the largest batch size that fits in GPU memory.

---

## Dataset

[SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories): short synthetic stories with topic, theme and style labels.

The data is converted to plain text in two formats:

```text
# With prompt (80%)
Topic: friendship | Theme: Kindness | Style: playful
Story: ...<|endoftext|>

# Without prompt (20%)
Story: ...<|endoftext|>
```

| Split | Stories | Size |
|---|---:|---:|
| Train | 2,115,696 | ~2.66 GB |
| Validation | 21,371 | ~26.8 MB |

---

## Results

Training ran for 20,000 steps at roughly 744 ms per step on one RTX 3050 Ti laptop GPU.

| Metric | Value |
|---|---|
| Parameters | 24,440,064 |
| Best validation loss | **1.8493** at step 18,500 |
| Final train / validation loss | 1.8238 / 1.8502 |
| Random-guessing loss | 9.0109 |
| Peak VRAM | 2.77 / 4.3 GB |

Training and validation loss remain close throughout, which indicates the model is not overfitting.

<div align="center">

<table align="center">
  <tr><th align="center">Training dashboard</th></tr>
  <tr><td align="center"><img src="final_gpt_model/training_animation.gif" alt="Training dashboard" width="760"></td></tr>
</table>

<br>

<table align="center">
  <tr><th align="center">Training vs. validation loss</th></tr>
  <tr><td align="center"><img src="final_gpt_model/loss_curve.png" alt="Training and validation loss" width="440"></td></tr>
</table>

</div>

### Loss at key steps

| Step | Train Loss | Validation Loss |
|---:|---:|---:|
| 0 | n/a | 9.0109 |
| 500 | 4.5658 | 4.5679 |
| 1,000 | 3.5176 | 3.5264 |
| 2,000 | 2.8742 | 2.8798 |
| 5,000 | 2.2671 | 2.2860 |
| 10,000 | 1.9961 | 2.0038 |
| 15,000 | 1.8796 | 1.8947 |
| **18,500 (best)** | **1.8305** | **1.8493** |
| 20,000 (final) | 1.8238 | 1.8502 |

---

## Sample Outputs

Unedited samples generated with `temperature=0.8` and `top_k=50`.

**With prompt (`Topic: treasure hunts | Theme: Curiosity | Style: whimsical`):**
> Across the field, a boy named Leo watched the sunset on a clear day. One morning, he noticed a kite flying high in the sky. "I want to fly it!" he shouted, filled with excitement. The kite danced among the clouds, and with a happy heart, he ran and tried to catch it.
>
> As he ran, the kite grew caught in a tree. "Oh great!" he cried, but the tree just laughed. "Don't worry! I will fly high!" With a new plan, he climbed the tree, reaching for the kite. The kite lifted him up, and then, he laughed, feeling like he was flying!
>
> The sun began to set, and Leo sat on the grass, breathing in the fresh air. "Today was fun!" he exclaimed, grinning. He learned that sometimes, a little courage can make a big difference. With a grin, he knew he could fly again, flying a kite and sharing his joy with others.

**Without prompt (`Story:`):**
> Suddenly, a bright light appeared at the edge of the forest. It was a spaceship, glowing with colors and colors. Inside, a girl named Mia looked out the window. She saw a little robot named Spark. Spark was made of candy. Mia loved to eat and dance. It twirled and jumped, making her laugh. But when she asked Spark, Spark said, "What did you do for the first time?" Mia smiled and said, "I wanted to go home." Spark beeped, "But I learned a lot to fun!" Mia thought about this. It felt happy to have a friend like Mia.

As expected for a model of this size, outputs are fluent at the sentence level but can lose coherence over longer passages.

---

## Comparison

| | **Golpo GPT 24M** | GPT-1 | GPT-2 Small |
|---|---:|---:|---:|
| Parameters | **24.4 M** | 117 M | 124 M |
| Layers | **12** | 12 | 12 |
| Embedding size | **384** | 768 | 768 |
| Attention heads | **6** | 12 | 12 |
| Context length | **512** | 512 | 1,024 |
| Vocabulary size | **8,192** | 40,478 | 50,257 |

Golpo GPT 24M is about 5× smaller than GPT-1 and GPT-2 Small. It is intended as a compact, from-scratch implementation trained on limited hardware, not as a general-purpose assistant.

---

## Project Structure

```text
golpoGPT24M/
├── Modules/
│   ├── tokenizer.py          # BPE tokenizer
│   ├── embeddings.py         # token and positional embeddings
│   ├── MHA.py                # attention
│   ├── transformer.py        # transformer block
│   └── gpt.py                # full model and text generation
├── Train/
│   ├── dataprep.ipynb        # builds train.txt and val.txt from the dataset
│   ├── train_tokenizer.ipynb # trains the tokenizer
│   └── train_gpt.ipynb       # trains the model
├── Inference/
│   ├── inference_tokenizer.ipynb  # tokenizer encode/decode demo
│   └── inference_gpt.ipynb        # placeholder
├── final_gpt_model/          # config, loss history, plots, tokenizer files, model.pt (gitignored)
├── weights/                  # tokenizer files (gitignored)
├── checkpoints/              # resumable checkpoints (gitignored)
├── Data/                     # dataset and token files (gitignored)
├── requirements.txt
└── Readme.md
```

---

## Usage

### 1. Install (Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For a different CUDA version or CPU-only use, install the matching `torch` build from [pytorch.org](https://pytorch.org/get-started/locally/), along with `numpy`, `pandas`, `pyarrow`, `matplotlib`, `pillow` and `ipykernel`.

### 2. Train

1. Download the [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories) parquet files into `Data/`.
2. Run `Train/dataprep.ipynb`.
3. Run `Train/train_tokenizer.ipynb`.
4. Run `Train/train_gpt.ipynb`.

### 3. Generate stories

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