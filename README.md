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
| 02 | [Word embeddings](notebooks/02_word_embeddings.ipynb) | Turning words into numbers | "coffee is hot", "tea is hot" | ✅ |
| 03 | [Positional encoding](notebooks/03_positional_encoding.ipynb) | Keeping track of word order | "dog bites man" vs "man bites dog" | ✅ |
| 04 | [Similarity, softmax and Q/K/V](notebooks/04_similarity_softmax_qkv.ipynb) | Dot product, cosine similarity, softmax, √d_k; query, key, value | a library search | ✅ |
| 05 | [Self-attention by hand](notebooks/05_self_attention_by_hand.ipynb) | The full matrix math step by step, plus the residual connection | "sing a song" | ✅ |
| 06 | [Self-attention in PyTorch](notebooks/06_self_attention_pytorch.ipynb) | A `SelfAttention` class, checked against notebook 05 | "sing a song" | ✅ |
| 07 | [Masked self-attention](notebooks/07_masked_self_attention.ipynb) | Hiding future words | "sing a song" | ✅ |
| 08 | [Cross-attention](notebooks/08_cross_attention.ipynb) | Connecting an encoder and a decoder; teacher forcing | "I like cats" → "Me gustan los gatos" | ✅ |
| 09 | [Multi-head attention](notebooks/09_multi_head_attention.ipynb) | Several attention heads in parallel | "sing a song" | ✅ |
| 10 | [A full transformer layer](notebooks/10_transformer_layer.ipynb) | Residuals, layer norm, feed-forward, stacking, output layer | "sing a song" | ✅ |
| 11 | [Decoder-only transformers](notebooks/11_decoder_only.ipynb) | How GPT and Llama learn and generate text | weekday names | ✅ |
| 12 | [Encoder-only transformers](notebooks/12_encoder_only.ipynb) | How BERT understands and classifies text | movie reviews | ✅ |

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

📓 **Notebook:** [02_word_embeddings.ipynb](notebooks/02_word_embeddings.ipynb)

### Words in, numbers out

Neural networks only do arithmetic, so text is cut into **tokens** (words, pieces of words, symbols), and every token gets a list of numbers: its **embedding**. All the lists live in one **embedding table**, with one row per token.
Multiplying a one-hot vector by the table picks out one row, which is why the embedding layer is a **lookup table**:

![One-hot times the embedding table](assets/02_lookup_table.png)

### Which numbers go in the table?

**Random numbers** work, but they waste effort: *coffee* and *tea* are used the same way, yet nothing they learn is shared.

![Random numbers](assets/02_random_numbers.png)

**Several numbers per word** let a word capture different uses, like *"wonderful"* said happily or sarcastically:

![Several numbers per word](assets/02_more_than_one_number.png)

### Learning embeddings with a tiny network

Before Transformers, small standalone networks such as [word2vec](https://arxiv.org/abs/1301.3781) (2013) were trained just to produce embeddings.
The notebook trains a tiny one on *"coffee is hot"*, *"tea is hot"*, *"dogs can run"*, *"cats can run"*: each word must predict the word that comes next.

![The tiny embedding network](assets/02_embedding_network.png)

![Before and after training](assets/02_training_before_after.png)

| Distance | Before training | After 200 steps |
|---|---|---|
| coffee – tea | 2.58 | **0.15** |
| dogs – cats | 0.73 | **0.33** |
| coffee – dogs | 1.88 | **5.44** |

*coffee* and *tea* both have to predict "is", so training pulls them together. Nobody told the network they are drinks.
Repeated from 30 different random starts, every run learns all 8 predictions, and both pairs always end up at least 2× closer to each other than coffee is to dogs.

After training, the predictions are thrown away. The **embedding table** is what we keep.

### How word2vec did it at scale

word2vec used a window of neighbouring words with two training tasks: **CBOW** (the neighbours predict the middle word) and **skip-gram** (the middle word predicts each neighbour).
**Negative sampling** ([Mikolov et al., Oct 2013](https://arxiv.org/abs/1310.4546)) makes training fast: each step updates only the correct word and *k* random wrong ones (5–20 for small datasets, 2–5 for large ones) instead of scoring the whole vocabulary.

![word2vec's training tricks](assets/02_word2vec_tricks.png)

### Adding words up loses their order

Using several words as context helps, but adding their embeddings throws the order away. *"dog bites man"* and *"man bites dog"* give exactly the same sum. Positional encoding (section 3) fixes this.

![Bag of words](assets/02_bag_of_words.png)

### In real models

| Model | Vocabulary | Numbers per token | Embedding table |
|---|---|---|---|
| BERT-base | 30,522 | 768 | 23,440,896 |
| GPT-2 (small) | 50,257 | 768 | 38,597,376 |
| Llama 3 8B | 128,256 | 4,096 | 525,336,576 |

![Embedding table sizes](assets/02_embedding_table_sizes.png)

**Calculation:** GPT-2's table is **38,597,376 / 124,439,808 = 31.0%** of the whole model. Llama 3 8B's input table is **525,336,576 / 8,030,261,248 = 6.5%**, and because `tie_word_embeddings` is false it has a separate output table of the same size.
The Llama 3 paper rounds the vocabulary to 128,000; the config lists 128,256 rows (the extra 256 are reserved special tokens).

*Sources: model config files for [GPT-2](https://huggingface.co/openai-community/gpt2/blob/main/config.json), [BERT-base](https://huggingface.co/google-bert/bert-base-uncased/blob/main/config.json) and [Llama 3 8B](https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json) (public mirror; Meta's official repository requires a login); [word2vec](https://arxiv.org/abs/1301.3781); [negative sampling](https://arxiv.org/abs/1310.4546); [Llama 3 paper](https://arxiv.org/abs/2407.21783), Table 3. Total parameter counts were computed from the layer sizes in the configs.*

## 3. Positional encoding

📓 **Notebook:** [03_positional_encoding.ipynb](notebooks/03_positional_encoding.ipynb)

### The problem: embeddings don't know the order

*"dog bites man"* and *"man bites dog"* look up exactly the same three rows in the embedding table. A Transformer reads all words at once, so nothing tells it which word came first.
Each word needs a second list of numbers that says **where** it stands. The two obvious ideas don't work well:

- **Counting 0, 1, 2, …** grows without limit, until the position drowns out the word.
- **Squeezing positions into 0…1** changes the size of a step: 0.5 in a 3-word sentence, 0.25 in a 5-word sentence.

![Simple ideas fail](assets/03_simple_ideas_fail.png)

### The solution: waves of different speeds

Sine and cosine always stay between −1 and 1. One wave repeats, so the Transformer combines fast and slow ones ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762), Section 3.5):

$$PE_{(pos,2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right) \qquad PE_{(pos,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

Each sine-cosine pair works like a clock hand. The fast hand separates neighbours, and the slow hand shows which round you're on:

![Clock hands](assets/03_clock_hands.png)

With **d = 4** numbers per word, pair 0 divides the position by 1 and pair 1 divides it by 100 (angles in radians):

| Position | sin(pos) | cos(pos) | sin(pos/100) | cos(pos/100) |
|---|---|---|---|---|
| 0 | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 0.99995 |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 |

### Adding the position to the word

The position is added to the embedding, number by number. *dog* is now **[1.00, 1.50]** as the first word and **[1.91, 0.08]** as the last word:

![Embedding plus position](assets/03_embedding_plus_position.png)

This only helps because a Transformer keeps **one row per word**. If you added all the rows into one total, both sentences would still give [1.0008, 1.1242].

### Nearby positions look alike

![Position patterns](assets/03_position_patterns.png)

With 512 numbers per position, as in the original Transformer, position 50 is 3.71 away from position 51 and 12.82 away from position 60. The same gap gives the same distance anywhere in the text.

### In real models

![Three ways to handle word order](assets/03_real_models.png)

| Model | Method | Positions | Learned numbers |
|---|---|---|---|
| Transformer (base) | fixed waves | no fixed limit | 0 |
| BERT-base | learned table | 512 | 512 × 768 = 393,216 |
| GPT-2 (small) | learned table | 1,024 | 1,024 × 768 = 786,432 |
| Llama 3 8B | RoPE (rotation), θ = 500,000 | configured for 8,192 | 0 |

**Calculation:** GPT-2's position table is **786,432 / 124,439,808 = 0.63%** of the whole model. It's cheap, but it has no row for position 1,024, so GPT-2 can't read a longer text in one go.
In the original paper, fixed waves and a learned table worked equally well (BLEU 25.8 and 25.7).

*Sources: [Transformer](https://arxiv.org/abs/1706.03762) (§3.5, Table 3 row E); [RoPE](https://arxiv.org/abs/2104.09864); [Llama 3 paper](https://arxiv.org/abs/2407.21783), Table 3; model config files for [GPT-2](https://huggingface.co/openai-community/gpt2/blob/main/config.json), [BERT-base](https://huggingface.co/google-bert/bert-base-uncased/blob/main/config.json) and [Llama 3 8B](https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json) (public mirror).*

## 4. Similarity, softmax and Q/K/V

📓 **Notebook:** [04_similarity_softmax_qkv.ipynb](notebooks/04_similarity_softmax_qkv.ipynb)

### Query, key and value

Imagine asking a library for *"a funny book about space"*. You compare your request with the catalogue cards, but you take home the contents of the books:

| Name | In the library | In a Transformer |
|---|---|---|
| **Query** | your request | what this word is looking for |
| **Key** | the catalogue card | what a word offers, used for matching |
| **Value** | the contents | the information a word passes on |

A Python dictionary needs an exact match and returns one result. In attention, every book gets a share, and better matches get a bigger one:

![Dictionary lookup vs attention](assets/04_lookup_vs_attention.png)

### The dot product measures the match

Number 1 means *in space (+) or on Earth (−)*, and number 2 means *funny (+) or serious (−)*. The query is **[1, 1]**. Multiply the matching numbers and add them up:

| Book | Key | Dot product | Meaning |
|---|---|---|---|
| Moon Jokes | [1, 0.5] | 1 + 0.5 = **1.5** | similar |
| Rocket Manual | [1, −1] | 1 − 1 = **0** | the two numbers cancel out |
| Ancient Rome | [−1, −0.5] | −1 − 0.5 = **−1.5** | opposite |

**Cosine similarity** divides the dot product by the lengths of both lists, so only the direction counts. Doubling a key doubles its dot product but leaves its cosine unchanged:

![Dot product and cosine similarity](assets/04_dot_product.png)

Transformers use the dot product because it's simple and fast.

### Softmax turns scores into percentages

![Softmax in three steps](assets/04_softmax_steps.png)

Simply picking the winner (ArgMax) would ignore the other books, and the model couldn't learn from it. If Rocket Manual's score rises from 0 to 0.1, ArgMax doesn't change at all, while softmax moves from 17.5% to 19.0%.

### The weighted mix

The percentages come from the **keys**, but they are applied to the **values**:

![Weighted mix](assets/04_weighted_mix.png)

### Why divide by √d_k?

d_k is how many numbers each query and key has. With more numbers, the dot products get larger: their typical size is √d_k. Large scores make softmax behave like ArgMax, so the model learns very slowly. Dividing by √d_k prevents this:

![Scaling by the square root of d_k](assets/04_scaling.png)

### The complete formula

![The attention formula](assets/04_attention_formula.png)

```python
def attention(Q, K, V):
    d_k = K.shape[-1]
    scores = Q @ K.T / d_k ** 0.5              # 1. match   2. scale
    weights = torch.softmax(scores, dim=-1)    # 3. percentages
    return weights @ V, weights                # 4. mix
```

### In real models

| Model | Numbers per word | Heads | d_k | Scores are divided by |
|---|---|---|---|---|
| Transformer (base) | 512 | 8 | 64 | 8 |
| BERT-base, GPT-2 (small) | 768 | 12 | 64 | 8 |
| GPT-3 | 12,288 | 96 | 128 | 11.31 |
| Llama 3 8B | 4,096 | 32 | 128 | 11.31 |
| Llama 3 405B | 16,384 | 128 | 128 | 11.31 |

**Calculation:** d_k = numbers per word / heads, so Llama 3 405B has 16,384 / 128 = 128 and divides by √128 = 11.31. It uses 32× more numbers per word than the original Transformer, but its d_k is only 2× larger. Bigger models mostly add more heads.

*Sources: [Transformer](https://arxiv.org/abs/1706.03762) (§3.2, §3.2.1, Table 3), [BERT](https://arxiv.org/abs/1810.04805) (§3), [GPT-3](https://arxiv.org/abs/2005.14165) (Table 2.1), [Llama 3](https://arxiv.org/abs/2407.21783) (Table 3), [GPT-2 config](https://huggingface.co/openai-community/gpt2/blob/main/config.json).*

## 5. Self-attention by hand

📓 **Notebook:** [05_self_attention_by_hand.ipynb](notebooks/05_self_attention_by_hand.ipynb)

### What makes it *self*-attention

In the library example, the query came from a reader and the keys and values came from books. In **self-attention**, all three come from the **same sentence**. In *"sing a song"*, the word *sing* looks at every word, including itself:

![Self-attention idea](assets/05_self_attention_idea.png)

### From one input to query, key and value

Each input is multiplied by three **weight matrices**, W_Q, W_K and W_V. They are learned during training and shared by all words:

![Query, key and value from one input](assets/05_query_key_value.png)

### One word by hand

The query of *sing* is [1, 1]. Each key has 2 numbers, so the scores are divided by √2 = 1.414:

| Word | Key | Score | Scaled | Softmax | Value |
|---|---|---|---|---|---|
| sing | [0, −1] | −1 | −0.71 | 14.0% | [0, 1] |
| a | [1, −1] | 0 | 0 | 28.4% | [2, 1] |
| song | [1, 0] | 1 | 0.71 | **57.6%** | [2, 0] |

**Output for *sing*:** 0.140·[0, 1] + 0.284·[2, 1] + 0.576·[2, 0] = **[1.72, 0.42]**

### All words at once

Matrices do the same for every word in one go. Each row belongs to the word that asks:

![Self-attention with matrices](assets/05_matrix_form.png)

The output really depends on the sentence. Replace *song* with *solo*, and the output for *sing* changes, although its own input stays the same.

### The residual connection

*sing* gives only 14.0% to itself, so it could lose its own meaning. Adding the input back fixes that. The idea comes from [ResNet](https://arxiv.org/abs/1512.03385) (2015):

![Residual connection](assets/05_residual.png)

### In real models

Every word is compared with every word, so *n* words need *n* × *n* scores:

![The cost grows with the square of the length](assets/05_cost_grows.png)

**Calculation:** BERT-base reads up to 512 tokens, so one head calculates 512 × 512 = **262,144** scores. With 12 layers × 12 heads = 144 heads, that makes 262,144 × 144 = **37,748,736** scores for one full-length text.

*Sources: [Transformer](https://arxiv.org/abs/1706.03762) (§3.1, §3.2.1, §3.2.3), [ResNet](https://arxiv.org/abs/1512.03385), [BERT-base config](https://huggingface.co/google-bert/bert-base-uncased/blob/main/config.json).*

## 6. Self-attention in PyTorch

📓 **Notebook:** [06_self_attention_pytorch.ipynb](notebooks/06_self_attention_pytorch.ipynb)

### The class

A real model has to **learn** its weight matrices. In PyTorch, three `nn.Linear` layers store them, and the rest is the arithmetic from section 5:

![Inside the SelfAttention class](assets/06_class_structure.png)

```python
class SelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        Q, K, V = self.W_Q(x), self.W_K(x), self.W_V(x)
        scores = Q @ K.transpose(-2, -1) / K.shape[-1] ** 0.5    # match and scale
        weights = torch.softmax(scores, dim=-1)                  # softmax, row by row
        return weights @ V                                       # mix
```

### The transpose trap

`nn.Linear` stores its matrix **flipped**. If you copy the weights from section 5 in without flipping them first, *sing* gets [0.60, 1.20] instead of [1.72, 0.42]. There's no error message, because a flipped square matrix has the same shape:

![The transpose trap](assets/06_transpose_trap.png)

With `.T`, the class gives exactly the numbers calculated by hand, and so does PyTorch's built-in `F.scaled_dot_product_attention`.

### Several sentences at once

The same class handles a whole batch. Each word still only looks at words in its own sentence:

![A batch of two sentences](assets/06_batch.png)

### In real models

Real models use a fourth matrix, W_O, which combines several heads (section 9). All four have the size d_model × d_model:

![Attention weights in one BERT layer](assets/06_bert_attention_weights.png)

| Model | Numbers per word | Attention weights per layer | Layers | All layers |
|---|---|---|---|---|
| BERT-base, GPT-2 (small) | 768 | 4 × 768² = 2,359,296 | 12 | 28,311,552 |
| GPT-3 | 12,288 | 4 × 12,288² = 603,979,776 | 96 | 57,982,058,496 |

**Calculation:** in BERT-base, attention makes up 28,311,552 / 109,482,240 ≈ **26%** of all parameters. In GPT-3, it's about 58 billion of 175 billion, or a **third**. (Biases are left out.)

*Sources: PyTorch documentation for [nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) and [scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), [Transformer](https://arxiv.org/abs/1706.03762) (§3.2.2), [GPT-3](https://arxiv.org/abs/2005.14165) (Table 2.1), config files for [BERT-base](https://huggingface.co/google-bert/bert-base-uncased/blob/main/config.json) and [GPT-2](https://huggingface.co/openai-community/gpt2/blob/main/config.json).*

## 7. Masked self-attention

📓 **Notebook:** [07_masked_self_attention.ipynb](notebooks/07_masked_self_attention.ipynb)

### Why hide words?

Models like GPT learn by **predicting the next word**. During training they read the whole sentence at once, so without protection they could simply look at the answer:

![One sentence, three predictions](assets/07_why_hide.png)

**The rule:** a word may look at itself and at earlier words, but never at later ones.

### The mask

Add **−∞** to the scores of later words **before** the softmax. Because e^(−∞) = 0, they get exactly 0%:

![Adding the mask before the softmax](assets/07_mask_steps.png)

**By hand, for *a*:** the scores −0.71, −0.71, −∞ become 50%, 50%, 0%. The output is 0.5·[0, 1] + 0.5·[2, 1] = **[1, 1]**.

Why not 0? Because e^0 = 1, so the word would still get a share. The score of *a* for *song* already is 0, and *song* got 50.3% without the mask.

In code, it's one extra step:

```python
hide = torch.triu(torch.ones(n, n), diagonal=1).bool()    # True = a later word
scores = scores.masked_fill(hide, float("-inf"))
```

### Proof that nobody peeks

Replace *song* with *solo*. With a mask, the outputs of *sing* and *a* don't change:

![Replacing the last word, with and without a mask](assets/07_no_peeking.png)

### In real models

![Self-attention with and without a mask](assets/07_masked_or_not.png)

BERT reads finished texts, so it needs no such mask. GPT and Llama write texts, so they always use one.

**Calculation:** GPT-2 reads up to 1,024 tokens, which gives 1,024² = 1,048,576 scores per head. The mask hides 1,024 × 1,023 / 2 = **523,776** of them, or about **half**.

*Sources: [Transformer](https://arxiv.org/abs/1706.03762) (§3.1, §3.2.3), [BERT](https://arxiv.org/abs/1810.04805), [T5](https://arxiv.org/abs/1910.10683), [GPT-2 config](https://huggingface.co/openai-community/gpt2/blob/main/config.json).*

## 8. Cross-attention (encoder-decoder attention)

📓 **Notebook:** [08_cross_attention.ipynb](notebooks/08_cross_attention.ipynb)

### Two sentences instead of one

To translate, the original Transformer uses two parts. The **encoder** reads the English sentence, and the **decoder** writes the Spanish one. **Cross-attention** lets the decoder look back at the English words:

![Cross-attention connects the encoder and the decoder](assets/08_encoder_decoder.png)

| | Queries from | Keys and values from |
|---|---|---|
| Self-attention | the sentence | the same sentence |
| **Cross-attention** | the **decoder** | the **encoder** |

The formula doesn't change.

### One word by hand

The decoder has read *Me* and should write *gustan*:

![The calculation for one word](assets/08_one_word.png)

*gustan* gets its meaning from *like* (62.0%). It also looks at *cats* (30.6%), because the verb is plural: "Me gust**a** el gato", but "Me gust**an** los gatos".

### The whole translation

![Where the decoder looks while it writes](assets/08_translation_heatmap.png)

There are 4 rows and 3 columns, because the two sentences can have different lengths. There's no mask either: the English sentence is already finished, so looking at all of it isn't cheating.

### Teacher forcing

During training, the decoder reads the **correct** translation, shifted by one position, even if its own prediction was wrong:

![Teacher forcing](assets/08_teacher_forcing.png)

In real use, it reads the words it has written itself.

### In real models

![Three kinds of attention](assets/08_three_kinds.png)

- **Original Transformer:** each of its 6 decoder layers has its own cross-attention.
- **T5:** the same idea for translating, summarising and answering questions.
- **Stable Diffusion:** the queries come from the picture, and the keys and values from your text.
- **GPT, Llama and BERT** have only one part, so they have no cross-attention.

**Calculation:** T5-base translates 20 English tokens into 25 Spanish tokens. That's 25 × 20 = 500 scores per head. With 12 layers of 12 heads, it makes **72,000** scores.

*Sources: [Transformer](https://arxiv.org/abs/1706.03762) (§3.1, §3.2.3), [T5](https://arxiv.org/abs/1910.10683), [T5-base config](https://huggingface.co/google-t5/t5-base/blob/main/config.json), [Latent Diffusion](https://arxiv.org/abs/2112.10752).*

## 9. Multi-head attention

📓 **Notebook:** [09_multi_head_attention.ipynb](notebooks/09_multi_head_attention.ipynb)

### Why more than one head?

Words are connected in several ways at once. In *"sing a song"*, *song* belongs to *sing* (what is sung) and to *a* (its article). One attention calculation has to squeeze both into one row of percentages. **Multi-head attention** runs several side by side, and each **head** can look for something different:

![Two heads look at the same sentence in two ways](assets/09_two_heads.png)

In real models, the heads learn their jobs by themselves. Researchers found a head in BERT that links objects to their verbs (right in 86.8% of cases) and one that links articles to their nouns (94.3%).

### The steps

![Multi-head attention with two heads](assets/09_multi_head_steps.png)

1. Every head reads the whole sentence with its **own** $W_Q$, $W_K$ and $W_V$.
2. Each head calculates attention by itself. With 4 numbers per word and 2 heads, each head works with 4 / 2 = 2 numbers.
3. The results are **joined** side by side.
4. A last matrix, $W_O$, **mixes** the heads.

Real code does it faster: one big matrix for all heads, then a split. The numbers are the same.

![One big matrix, then split](assets/09_split_into_heads.png)

### Do more heads cost more?

No, because each head is smaller. In the original Transformer, 8 heads × (512 × 64) = **262,144**, the same as one big 512 × 512 matrix. But the quality changes. The BLEU score measures translations (higher is better):

| Heads | 1 | 4 | **8** | 16 | 32 |
|---|---|---|---|---|---|
| BLEU | 24.9 | 25.5 | **25.8** | 25.8 | 25.4 |

### In real models

| Model | Numbers per word | Heads | Numbers per head |
|---|---|---|---|
| Transformer (2017) | 512 | 8 | 64 |
| BERT-base, GPT-2 | 768 | 12 | 64 |
| GPT-3 | 12,288 | 96 | 128 |
| Llama 3 8B | 4,096 | 32 | 128 |
| Llama 3 405B | 16,384 | 128 | 128 |

Llama 3 also saves memory with **grouped-query attention**: several query heads share one set of keys and values.

![Grouped-query attention](assets/09_grouped_query.png)

**Calculation:** Llama 3 8B has 32 query heads but only 8 sets of keys and values. Each layer needs 41,943,040 learnable numbers for attention instead of 67,108,864, and the stored keys and values take only a **quarter** of the memory.

*Sources: [Transformer](https://arxiv.org/abs/1706.03762) (§3.2.2, Table 3), [What Does BERT Look At?](https://arxiv.org/abs/1906.04341), [GQA](https://arxiv.org/abs/2305.13245), [GPT-3](https://arxiv.org/abs/2005.14165), [Llama 3](https://arxiv.org/abs/2407.21783).*

## 10. A full transformer layer

📓 **Notebook:** [10_transformer_layer.ipynb](notebooks/10_transformer_layer.ipynb)

### One layer

![One transformer layer](assets/10_layer.png)

- **Attention** moves information **between** words.
- The **feed-forward network** processes it **inside** each word.
- After each step come a **shortcut** and a **layer norm**, so many layers can be stacked.

### Shortcut and layer norm

The **shortcut** (or *residual connection*) adds the word's own numbers back after each step. **Layer norm** then gives them an average of 0 and a spread of 1, so they don't grow from layer to layer:

![Add and normalise](assets/10_add_and_norm.png)

Shortcuts matter a lot. In the notebook, 8 random words go through 12 layers. Without shortcuts, all 8 end up **the same**.

### The feed-forward network

Each word grows to about 4 times its size, **ReLU** sets negative numbers to 0, and the word shrinks back:

![The feed-forward network](assets/10_feed_forward.png)

### The full Transformer

The output of a layer has the same shape as its input, so layers can be stacked. At the end, the **output layer** gives every word in the vocabulary a score, and softmax turns the scores into percentages for the next word.

![The full Transformer](assets/10_full_transformer.png)

### In real models

| | Transformer (2017) | BERT-base | GPT-2 | Llama 3 8B |
|---|---|---|---|---|
| Layers | 6 + 6 | 12 | 12 | 32 |
| Feed-forward | 512 → 2,048 | 768 → 3,072 | 768 → 3,072 | 4,096 → 14,336 |
| Normalise | after each step | after each step | before each step | before each step |

**Calculation:** one layer of BERT-base has 2,362,368 (attention) + 4,722,432 (feed-forward) + 3,072 (layer norms) = **7,087,872** learnable numbers. With 12 layers, the embeddings and a small extra layer, the total is **109,482,240**. More than half of them are in the feed-forward networks:

![Where BERT's learnable numbers are](assets/10_bert_numbers.png)

*Sources: [Transformer](https://arxiv.org/abs/1706.03762) (§3.1, §3.3, §3.4), [ResNet](https://arxiv.org/abs/1512.03385), [Layer Normalization](https://arxiv.org/abs/1607.06450), [Attention Is Not All You Need](https://arxiv.org/abs/2103.03404), [BERT](https://arxiv.org/abs/1810.04805), [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), [LLaMA](https://arxiv.org/abs/2302.13971), [Llama 3](https://arxiv.org/abs/2407.21783).*

## 11. Decoder-only transformers (GPT, Llama)

📓 **Notebook:** [11_decoder_only.ipynb](notebooks/11_decoder_only.ipynb)

### Only half of a Transformer

To continue a text, the decoder is enough. GPT and Llama leave out the encoder and cross-attention:

![GPT keeps only the decoder](assets/11_decoder_only.png)

They have just one job: **read the words so far and predict the next one**.

### Training

In the notebook, you train a tiny model on the days of the week. The first word gives the direction, *forward* or *backward*, so the model has to look back to know what comes next:

![One training sentence](assets/11_training.png)

The correct answers are already in the text, shifted by one word. After a few seconds of training, the model lists all days correctly:

```
forward friday      -> saturday sunday <EOS>
backward friday     -> thursday wednesday tuesday monday <EOS>
```

Its **loss** stops at 0.39 and not at 0, because nobody can know which day follows *backward*. Real text is like that too.

### Writing text

The model predicts one word, adds it to the input, and starts again:

![Each new word becomes part of the input](assets/11_generation_loop.png)

**Greedy** choice always takes the most likely word. **Sampling** draws at random, and the **temperature** sets how much risk to take:

![Temperature](assets/11_temperature.png)

### In real models

| | Tiny model | GPT-2 (small) | GPT-3 | Llama 3 8B |
|---|---|---|---|---|
| Layers | 1 | 12 | 96 | 32 |
| Learnable numbers | 13,610 | 124 million | 175 billion | 8 billion |
| Reads at most | 8 words | 1,024 tokens | 2,048 tokens | 8,192 tokens |

While they write, these models store the keys and values of all earlier words in the **KV cache**, so they don't have to calculate them again:

![The KV cache](assets/11_kv_cache.png)

**Calculation:** Llama 3 8B stores 32 layers × 8 sets × 128 numbers × 2 (keys and values) × 2 bytes = **131,072 bytes** per token. For 8,192 tokens, that's exactly **1 GiB**.

*Sources: [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), [GPT-3](https://arxiv.org/abs/2005.14165), [Llama 3](https://arxiv.org/abs/2407.21783), [Llama 3 8B config](https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json), [sampling and temperature](https://arxiv.org/abs/1904.09751).*

## 12. Encoder-only transformers (BERT)

📓 **Notebook:** [12_encoder_only.ipynb](notebooks/12_encoder_only.ipynb)

### Understanding instead of writing

Is this review positive? Which article fits my search? Such tasks need no new text, so the encoder is enough. **BERT** reads the whole text at once, without a mask for later words:

![BERT reads the whole text at once](assets/12_encoder_only.png)

The special **`[CLS]`** token at the start collects information from all words. Its output stands for the whole text.

### Why both sides matter

![Which word is missing?](assets/12_both_sides.png)

### Two steps of training

![BERT learns in two steps](assets/12_two_steps.png)

1. **Pre-training:** hidden words have to be found. The answers are already in the text, so no labels are needed.
2. **Fine-tuning:** the encoder is kept, and a small new output layer learns the real task.

In the notebook, you train a tiny BERT on movie reviews such as *"the plot was not bad"*. On reviews it has never seen, it gets 9 of 10 right.

### In real models

- **BERT** was trained on about 3.3 billion words. 15% of the tokens had to be predicted: 80% of those were replaced with `[MASK]`, 10% with a random word, and 10% stayed unchanged.
- **Sentence-BERT** turns each sentence into one list of numbers, which makes it fast to search by meaning.
- **ModernBERT** (2024) reads up to 8,192 tokens instead of 512.

**Calculation:** to classify reviews as positive or negative, BERT-base needs only 768 × 2 = **1,536** new learnable numbers. The other 109,482,240 are already trained.

*Sources: [BERT](https://arxiv.org/abs/1810.04805) (§3.1, §4.1), [Sentence-BERT](https://arxiv.org/abs/1908.10084), [ModernBERT](https://arxiv.org/abs/2412.13663).*

## Summary: attention types and architectures

### Three kinds of attention

| | Queries from | Keys and values from | Mask | Notebook |
|---|---|---|---|---|
| **Self-attention** | the text | the same text | none | [05](notebooks/05_self_attention_by_hand.ipynb), [06](notebooks/06_self_attention_pytorch.ipynb) |
| **Masked self-attention** | the text | the same text | hides later words | [07](notebooks/07_masked_self_attention.ipynb) |
| **Cross-attention** | the decoder | the encoder | none | [08](notebooks/08_cross_attention.ipynb) |

All three use the same formula, and real models run each of them with several heads ([09](notebooks/09_multi_head_attention.ipynb)).

### Three families of transformers

![The three families of transformers](assets/12_three_families.png)

| | Encoder-only | Decoder-only | Encoder-decoder |
|---|---|---|---|
| Sees | both sides | only earlier words | input: both sides, output: earlier words |
| Learns by | filling in gaps | predicting the next word | writing the correct output |
| Good at | understanding: classify, search | writing: chat, code | turning one text into another: translate, summarise |
| Examples | BERT, ModernBERT | GPT, Llama | Transformer (2017), T5 |
| Notebook | [12](notebooks/12_encoder_only.ipynb) | [11](notebooks/11_decoder_only.ipynb) | [08](notebooks/08_cross_attention.ipynb), [10](notebooks/10_transformer_layer.ipynb) |

## Acknowledgements

This project is built on the work of the researchers whose papers are listed under each section, above all *[Attention Is All You Need](https://arxiv.org/abs/1706.03762)* by Vaswani et al. (2017).
