# Attention from Scratch

Learn transformer attention step by step: embeddings, self-attention, masked, cross and multi-head attention in PyTorch, with worked examples, diagrams and how BERT, GPT, Llama and T5 use it at scale.

> *Every attention calculation done by hand first, then in PyTorch, then compared with real models.*

## Setup

```bash
git clone https://github.com/RSinthu/attention-from-scratch.git
cd attention-from-scratch
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Learning path

Work through the notebooks in order. Each one builds on the one before.

| # | Notebook | Concept | Main example | Status |
|---|---|---|---|---|
| 01 | [The big picture](notebooks/01_big_picture.ipynb) | Why attention was invented; the three building blocks | "I miss you" → "Tu me manques" | ✅ |
| 02 | Word embeddings | Turning words into numbers | "coffee is hot", "tea is hot" | ⏳ |
| 03 | Positional encoding | Keeping track of word order | "dog bites man" vs "man bites dog" | ⏳ |
| 04 | Similarity and softmax | Query, key, value; dot product; softmax; √d_k | library catalog search | ⏳ |
| 05 | Self-attention by hand | The full matrix math, step by step | "sing a song" | ⏳ |
| 06 | Self-attention in PyTorch | A `SelfAttention` class, checked against notebook 05 | "sing a song" | ⏳ |
| 07 | Masked self-attention | Hiding future words | "sing a song" | ⏳ |
| 08 | Encoder-only vs decoder-only | Understanding vs. generating text | movie reviews | ⏳ |
| 09 | Cross-attention | Connecting an encoder and a decoder | "I like cats" → "Me gustan los gatos" | ⏳ |
| 10 | Multi-head attention | Several attention heads in parallel | "sing a song" | ⏳ |
| 11 | Mini transformer block | Everything together | "the cat drank the …" | ⏳ |

## 1. The big picture

📓 **Notebook:** [01_big_picture.ipynb](notebooks/01_big_picture.ipynb)

### Why word-by-word translation fails

A dictionary lookup can't translate a sentence, because languages change **word order**, **length** and even **who does what**:

![Three translation problems](assets/01_translation_problems.png)

A good translator has to decide, **for each word it writes, which input words matter right now**. That decision is what **attention** does.

### 2014: from one summary vector to attention

The first encoder-decoder models ([Sutskever et al., 2014](https://arxiv.org/abs/1409.3215)) squeezed a whole sentence into **one vector**, so long sentences lost detail.
Attention ([Bahdanau et al., 2014](https://arxiv.org/abs/1409.0473); [Luong et al., 2015](https://arxiv.org/abs/1508.04025)) keeps **one vector per input word** and lets the decoder look back at all of them.

![One summary vector vs attention](assets/01_bottleneck_vs_attention.png)

### A tiny example you can check by hand

Each English word gets 2 hand-picked numbers: *who is it?* (+1 speaker, −1 listener) and *is it the action?*
While writing **"Tu"**, the decoder looks for *the listener*, `[−2, 0]`:

| Step | I `[1, 0]` | miss `[0, 1]` | you `[−1, 0]` |
|---|---|---|---|
| 1 · match score (multiply and add) | −2 | 0 | 2 |
| 2 · softmax → percentage | 1.6% | 11.7% | **86.7%** |

**Step 3 · weighted mix:** `0.016·[1,0] + 0.117·[0,1] + 0.867·[−1,0] = [−0.85, 0.12]`, which is mostly "you". So attention comes down to **score → percentage → weighted mix**.

![Toy attention lines](assets/01_toy_attention_lines.png)

<p align="center"><img src="assets/01_toy_attention_heatmap.png" alt="Attention heatmap" width="420"></p>

### 2017: "Attention Is All You Need"

RNNs read **one word at a time**, which wastes a GPU's ability to do many calculations at once. The [Transformer](https://arxiv.org/abs/1706.03762) keeps only attention, so **every word looks at every word in one step**.
The paper's Table 1: a recurrent layer needs **O(n)** sequential operations, self-attention needs **O(1)**.

![RNN vs Transformer](assets/01_rnn_vs_transformer.png)

| Words (n) | RNN steps in a row | Attention steps | Attention comparisons (n²) |
|---|---|---|---|
| 5 | 5 | 1 | 25 |
| 1,000 | 1,000 | 1 | 1,000,000 |

The trade-off: there's no waiting, but the number of comparisons grows as **n²**.

The original base model had 6 encoder + 6 decoder layers, 512 numbers per word, 8 heads and about 65M parameters. It trained in **12 hours on 8 NVIDIA P100 GPUs**.

### The three building blocks

![Three building blocks](assets/01_three_building_blocks.png)

Attention needs the **whole sentence**. In *"The cat drank the milk because **it** was **hungry**"*, "it" means the cat. Change "hungry" to **"fresh"** and "it" means the milk.

### In real models

![Timeline](assets/01_timeline.png)

| Model | Year | Family | Layers | Numbers per word | Heads | Parameters |
|---|---|---|---|---|---|---|
| Transformer (base) | 2017 | encoder-decoder | 6 + 6 | 512 | 8 | 65M |
| BERT-base | 2018 | encoder-only | 12 | 768 | 12 | 110M |
| BERT-large | 2018 | encoder-only | 24 | 1,024 | 16 | 340M |
| GPT-3 | 2020 | decoder-only | 96 | 12,288 | 96 | 175B |
| Llama 3 405B | 2024 | decoder-only | 126 | 16,384 | 128 (8 key/value) | 405B |

![Model scale](assets/01_model_scale.png)

**Calculation:** Llama 3 405B is **126 / 6 = 21×** deeper than one stack of the original Transformer, uses **16,384 / 512 = 32×** more numbers per word, and has **405B / 65M ≈ 6,231×** more parameters. The building blocks are the same.

*Sources: [Transformer](https://arxiv.org/abs/1706.03762) (Tables 1–3, §5.2), [BERT](https://arxiv.org/abs/1810.04805) (§3), [GPT-3](https://arxiv.org/abs/2005.14165) (Table 2.1), [T5](https://arxiv.org/abs/1910.10683), [Llama 3](https://arxiv.org/abs/2407.21783) (Table 3). The 405B model was released as Llama 3.1.*

## 2. Word embeddings

<!-- Notebook 02 -->

## 3. Positional encoding

<!-- Notebook 03 -->

## 4. Similarity and softmax (Query, Key, Value)

<!-- Notebook 04 -->

## 5. Self-attention by hand

<!-- Notebook 05 -->

## 6. Self-attention in PyTorch

<!-- Notebook 06 -->

## 7. Masked self-attention

<!-- Notebook 07 -->

## 8. Encoder-only vs decoder-only transformers

<!-- Notebook 08 -->

## 9. Cross-attention (encoder-decoder attention)

<!-- Notebook 09 -->

## 10. Multi-head attention

<!-- Notebook 10 -->

## 11. A mini transformer block

<!-- Notebook 11 -->

## Summary: attention types and architectures

<!-- Comparison table. -->

## Acknowledgements

<!-- Credit to the course this study is based on. -->
