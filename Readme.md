# Golpo GPT 24M 📖

A small GPT that writes short English stories. Give it a `Topic | Theme | Style` or let it write whatever it wants.

24.4M parameters. Everything is built from scratch in PyTorch. No Hugging Face `transformers`, no pretrained weights. Tokenizer, attention, model, training loop, all mine.

---

## Highlights

- **24.4M** parameters (12 layers, 384 size, 6 attention heads, 512 token context)
- Better results: best validation loss **1.8493** (perplexity **6.36**)
- Controlled stories: trained so you can give a topic, theme and style, or give nothing
- Runs on a small GPU: trained on a **4 GB laptop GPU (RTX 3050 Ti)** in about **4.5 hours**
- Training can stop and resume anytime, checkpoints are saved safely

---

## What I built

All of it is in `Modules/`:

- **`tokenizer.py`**: my own BPE tokenizer. Starts from raw bytes, learns 7,933 merges, vocab size 8,192. Has 3 special tokens: `<|user|>`, `<|assistant|>`, `<|endoftext|>`. Compresses text about 4.34 bytes per token, and decoding gives back the exact original text.
- **`embeddings.py`**: turns token IDs into vectors and adds position information.
- **`MHA.py`**: attention. The model can only look at earlier words, never future ones.
- **`transformer.py`**: the transformer block (attention + feed-forward).
- **`gpt.py`**: the full model. Has `forward` for training and `generate` for writing stories.

Training code is in `Train/train_gpt.ipynb`. It figures out the biggest batch size your GPU can handle by itself, so you don't have to guess.

---

## Dataset

[SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories): short stories with topic, theme and style labels.

I turned it into two kinds of text:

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

Trained for 20,000 steps on one RTX 3050 Ti laptop GPU (about 744 ms per step).

| Metric | Value |
|---|---|
| Parameters | 24,440,064 |
| Best validation loss | **1.8493** at step 18,500 (perplexity 6.36) |
| Final train / val loss | 1.8238 / 1.8502 |
| Random guessing loss | 9.0109 |
| Peak VRAM | 2.77 / 4.3 GB |

Train and validation loss stay very close, so the model is not just memorizing.

### Training animation

<img src="final_gpt_model/training_animation.gif" alt="Training dashboard animation" width="600">

### Loss curve

<img src="final_gpt_model/loss_curve.png" alt="Training and validation loss curve" width="600">

### How loss dropped

| Step | Train Loss | Val Loss | Val Perplexity |
|---:|---:|---:|---:|
| 0 | n/a | 9.0109 | 8,192.00 |
| 500 | 4.5658 | 4.5679 | 96.34 |
| 1,000 | 3.5176 | 3.5264 | 34.00 |
| 2,000 | 2.8742 | 2.8798 | 17.81 |
| 5,000 | 2.2671 | 2.2860 | 9.84 |
| 10,000 | 1.9961 | 2.0038 | 7.42 |
| 15,000 | 1.8796 | 1.8947 | 6.65 |
| **18,500 (best)** | **1.8305** | **1.8493** | **6.36** |
| 20,000 (final) | 1.8238 | 1.8502 | 6.36 |

---

## Sample stories

Not edited. Settings: `temperature=0.8`, `top_k=50`.

**With prompt (`Topic: treasure hunts | Theme: Curiosity | Style: whimsical`):**
> Across the field, a boy named Leo watched the sunset on a clear day. One morning, he noticed a kite flying high in the sky. "I want to fly it!" he shouted, filled with excitement. The kite danced among the clouds, and with a happy heart, he ran and tried to catch it.
>
> As he ran, the kite grew caught in a tree. "Oh great!" he cried, but the tree just laughed. "Don't worry! I will fly high!" With a new plan, he climbed the tree, reaching for the kite. The kite lifted him up, and then, he laughed, feeling like he was flying!
>
> The sun began to set, and Leo sat on the grass, breathing in the fresh air. "Today was fun!" he exclaimed, grinning. He learned that sometimes, a little courage can make a big difference. With a grin, he knew he could fly again, flying a kite and sharing his joy with others.

**Without prompt (`Story:`):**
> Suddenly, a bright light appeared at the edge of the forest. It was a spaceship, glowing with colors and colors. Inside, a girl named Mia looked out the window. She saw a little robot named Spark. Spark was made of candy. Mia loved to eat and dance. It twirled and jumped, making her laugh. But when she asked Spark, Spark said, "What did you do for the first time?" Mia smiled and said, "I wanted to go home." Spark beeped, "But I learned a lot to fun!" Mia thought about this. It felt happy to have a friend like Mia.

It's a tiny model, so stories can get a bit weird. That's expected.

---

## Compared to other models

| | **Golpo GPT 24M** | GPT-1 | GPT-2 Small |
|---|---:|---:|---:|
| Parameters | **24.4 M** | 117 M | 124 M |
| Layers | **12** | 12 | 12 |
| Embedding size | **384** | 768 | 768 |
| Attention heads | **6** | 12 | 12 |
| Context length | **512** | 512 | 1,024 |
| Vocab size | **8,192** | 40,478 | 50,257 |

It's about 5× smaller than GPT-1 and GPT-2 Small. Don't expect ChatGPT. It was trained from scratch on a 4 GB laptop GPU.

---

## Project structure

```text
golpoGPT24M/
├── Modules/
│   ├── tokenizer.py          # BPE tokenizer
│   ├── embeddings.py         # token + position embeddings
│   ├── MHA.py                # attention
│   ├── transformer.py        # transformer block
│   └── gpt.py                # full model + story generation
├── Train/
│   ├── dataprep.ipynb        # makes train.txt and val.txt from the dataset
│   ├── train_tokenizer.ipynb # trains the tokenizer
│   └── train_gpt.ipynb       # trains the model
├── Inference/
│   ├── inference_tokenizer.ipynb  # play with the tokenizer
│   └── inference_gpt.ipynb        # placeholder
├── final_gpt_model/          # config, loss history, plots, tokenizer files, model.pt (gitignored)
├── weights/                  # tokenizer files (gitignored)
├── checkpoints/              # resume checkpoints (gitignored)
├── Data/                     # dataset and token files (gitignored)
├── requirements.txt
└── Readme.md
```

---

## How to run

### 1. Install (Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Different CUDA version or CPU only? Install the right `torch` from [pytorch.org](https://pytorch.org/get-started/locally/), plus `numpy`, `pandas`, `pyarrow`, `matplotlib`, `pillow`, `ipykernel`.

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





