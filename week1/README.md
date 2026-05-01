# Week 1 — Python/PyTorch Refresher

This week turns the learning plan into a small, runnable project: train a tiny character-level transformer on a synthetic dataset, using only PyTorch (no HuggingFace, no Lightning, no training framework). The goal is **not** to build an impressive language model. The goal is to see tensors, autograd, masking, optimization, and text generation working together in a single clean training loop you can read top to bottom.

If you finish the week and can answer the questions in [Definition of Done](#definition-of-done) without checking notes, the rest of the plan will land much faster.

---

## What you will build

A character-level mini language model that learns simple patterns:

```text
color rule: after red comes blue.
shape rule: after circle comes square.
count rule: 1 2 3 4 5 6.
mini story: red circle becomes blue square.
```

The model reads characters one at a time and learns to predict the next character. Because the dataset is generated inside the script, you can focus on PyTorch instead of data plumbing.

After about 1500 training steps, validation loss should drop from the random-guess baseline near `3.6` to well below `0.3` on most machines. The generated text will not be perfect, but it should visibly follow the toy rules.

## Files

- [train_toy_transformer.py](train_toy_transformer.py) — the entire pipeline in one file. Read it top to bottom.
- [requirements.txt](requirements.txt) — `torch`. Nothing else.

---

## Prerequisites

- Python 3.10+
- Comfort with Python functions, classes, and lists. You do **not** need prior PyTorch experience.
- Reading for the week:
  - [PyTorch 60-minute blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
  - *Deep Learning with PyTorch* (Stevens et al.), chapters 1–4

## Setup

From the repo root, create a virtual environment and install dependencies. Pick the block that matches your shell.

**PowerShell on Windows**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r week1\requirements.txt
cd week1
```

**macOS / Linux / WSL**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r week1/requirements.txt
cd week1
```

**Git Bash on Windows**

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r week1/requirements.txt
cd week1
```

## Run the training script

First, run a quick smoke test to confirm the setup works. It should finish in seconds to a couple of minutes depending on your CPU:

```bash
python train_toy_transformer.py --steps 300
```

You should see loss decreasing — something like:

```text
Using device: cpu
Vocabulary size: 36
Training tokens: 81540 | Validation tokens: 9060
Parameters: 108,836
step 0001 | train loss 3.630 | val loss 3.634
step 0100 | train loss 2.118 | val loss 2.126
step 0200 | train loss 1.644 | val loss 1.642
step 0300 | train loss 1.356 | val loss 1.351
```

The exact numbers vary by PyTorch version, hardware, and random seed. The important signal is the direction: both train and validation loss should move down from the random-guess baseline.

300 steps is too few for coherent output — generation will usually be mostly garbled. Now run the default 1500-step training job:

```bash
python train_toy_transformer.py
```

You should see loss continue to drop:

```text
step 0001 | train loss 3.630 | val loss 3.634
step 0100 | train loss 2.118 | val loss 2.126
step 0300 | train loss 1.344 | val loss 1.341
step 0600 | train loss 0.519 | val loss 0.517
step 0900 | train loss 0.311 | val loss 0.314
step 1200 | train loss 0.226 | val loss 0.233
step 1500 | train loss 0.187 | val loss 0.185
```

At the end, the model generates text from a prompt:

```text
Prompt:
color rule: after red

Generated:
color rule: after red comes yed.
shape rule: after green comes blue.
shape rule: after circle comes red.
count rule: 3 4 5 6 8 7 8.
mini story: yellow circle ...
```

Most lines should begin to follow the toy patterns; the model still makes occasional errors at this loss level. Sampling is stochastic, so exact output varies between runs. With the same `--seed`, PyTorch version, and device, it should be reproducible.

**Sanity-check formula:** the random-guess loss for a vocab of size `V` is `ln(V)`. With `V≈36` that's `≈3.58`, which is what step 1 reports.

---

## Suggested study flow

Use the plan's 9-hour week as a guide:

1. Spend 60-90 minutes on the PyTorch 60-minute blitz, focusing on tensors, `nn.Module`, autograd, and optimizers.
2. Run the 300-step smoke test and make sure you can explain the printed loss values.
3. Read [train_toy_transformer.py](train_toy_transformer.py) top to bottom once without editing it.
4. Read it a second time with this README open, pausing at each section in the walkthrough.
5. Run the default training command, then run at least two experiments from the table below.
6. Finish with the 5-line weekly log from the main learning plan.

If you get stuck, slow down around `get_batch`, `MultiHeadCausalSelfAttention.forward`, and the training loop. Those are the highest-value pieces of Week 1.

---

## Architecture at a glance

```text
input_ids  (B, T)                       <- character ids, e.g. [12, 5, 23, ...]
   |
   +-- token_embedding   ─┐
   +-- position_embedding ─┴──> hidden  (B, T, C)
                                    |
   ┌────────────────────────────────┘
   │   for each of `num_layers` blocks:
   │       hidden = hidden + Attention(LayerNorm(hidden))    <- residual + pre-norm
   │       hidden = hidden + FeedForward(LayerNorm(hidden))
   └────────────────────────────────┐
                                    |
                            final LayerNorm
                                    |
                            output_head    (B, T, vocab_size)
                                    |
                            cross-entropy vs target_ids (B, T)
```

| Symbol       | Meaning                                                          |
| ------------ | ---------------------------------------------------------------- |
| `B`          | batch size (default `32`)                                        |
| `T`          | sequence length / context window (default `64`)                  |
| `C`          | embedding dimension (default `64`)                               |
| `H`          | number of attention heads (default `4`)                          |
| `D = C / H`  | per-head dimension                                               |
| `vocab_size` | number of unique characters in the corpus (≈36 for the toy data) |

Knowing these shapes makes the attention code in [train_toy_transformer.py](train_toy_transformer.py) much easier to follow. Every tensor in `MultiHeadCausalSelfAttention.forward` is annotated with its shape.

---

## Beginner walkthrough

Read this section with [train_toy_transformer.py](train_toy_transformer.py) open in your editor.

### 1. Toy data — `build_toy_corpus`

Generates repetitive text with four kinds of patterns: color rules, shape rules, counting, and short stories. The patterns are simple enough that a 100k-parameter model can learn them quickly, but rich enough that you can tell when generation is "working."

**Why this matters:** ML models do not consume text. They consume tensors of integers. The corpus is just a string for now — the next step turns it into numbers.

### 2. Character tokenization — `CharTokenizer`

Builds a vocabulary from every unique character in the corpus and assigns each one an integer id. A string like `"red"` becomes a tensor of integer IDs. The exact numbers are not important; the consistent mapping is.

**Real-world contrast:** GPT-style models use *subword* tokenizers (BPE, SentencePiece) so that `"prediction"` becomes `["pred", "iction"]` instead of 10 separate characters. We use char-level here because the tokenizer fits in 20 lines and lets us keep the focus on the model.

### 3. Batches and shifted targets — `get_batch`

For every random window of `block_size` characters we take from the data, the *target* is the same window shifted right by one position:

```text
raw text: c o l o r _ r u l e
input:    c o l o r _          (positions 0..5)
target:   o l o r _ r          (positions 1..6)
```

`_` represents a space character. Notice that input and target have the same length; the target is just one character later in the original text.

This is **next-token prediction**. At every position the model is asked: "given the characters up to here, what comes next?" One sequence of length `T` produces `T` tiny supervised problems — extremely sample-efficient.

### 4. Causal self-attention — `MultiHeadCausalSelfAttention`

The heart of the transformer. For each token, attention computes:

1. A **query** vector (what am I looking for?)
2. A **key** vector for every token (what do I offer?)
3. A **value** vector for every token (what content do I carry?)

Each token's output is a weighted sum of every token's *value*, where the weights come from how well its *query* matches the other tokens' *keys*.

The **causal mask** is a lower-triangular matrix: position `i` may only attend to positions `0..i`. Without it, the model could trivially see the answer when predicting the next token. Concretely, `attention_scores.masked_fill(mask == 0, -inf)` sets the disallowed positions to `-∞` so softmax sends them to zero.

The forward pass has shape comments at every step — follow them carefully.

### 5. Feed-forward and residuals — `FeedForward`, `TransformerBlock`

- **Attention** mixes information *across positions*.
- **Feed-forward** mixes information *within each position's channel vector*.

Together they form one transformer block. Stacking many blocks lets the model build up increasingly abstract features.

**Residual connections** (`hidden_states + sublayer(...)`) let each block *add* refinement on top of its input rather than replacing it. This is what makes deep stacks of these blocks trainable: gradients flow through the addition path even if the sublayer learns slowly.

**LayerNorm** normalizes each position's vector to zero mean / unit variance, then scales/shifts it with learned parameters. Pre-norm (LayerNorm *before* the sublayer, as we use here) is the modern, more stable choice.

### 6. Putting it together — `TinyTransformerLanguageModel`

Token embedding + position embedding → stack of transformer blocks → final LayerNorm → linear head producing `vocab_size` logits per position.

Position embedding matters: attention is permutation-invariant on its own (shuffle the inputs and the output shuffles the same way). Adding a learned vector for each position is what gives the model a sense of *order*.

### 7. The training loop — `main`

Every PyTorch training loop is built around the same four-step cycle:

```python
optimizer.zero_grad(set_to_none=True)  # 1. clear last step's gradients
logits, loss = model(input_batch, target_batch)  # 2. forward pass
loss.backward()                        # 3. autograd computes new gradients
optimizer.step()                       # 4. optimizer applies the update
```

PyTorch accumulates gradients by default, so `zero_grad` prevents the current step from mixing with gradients left over from the previous step. If you can write this loop from memory, you have the core skill of the week. Almost every production training script wraps features (mixed precision, gradient accumulation, distributed training) around this exact core.

### 8. Generation — `TinyTransformerLanguageModel.generate`

Autoregressive sampling: feed the most recent `block_size` tokens, take the logits at the last position, turn them into probabilities, sample one character with `torch.multinomial`, append, repeat.

Using `torch.argmax` instead would give *greedy decoding* — deterministic but often repetitive. Sampling adds diversity at the cost of occasional nonsense. Week 3 will revisit this with temperature, top-k, and top-p.

---

## Experiments

Run one experiment at a time and write down what changes. Each one has a hypothesis — *form your own first*, then run it.

| Command                                                                            | Hypothesis to check                                                                                       |
| ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `python train_toy_transformer.py --steps 3000`                                     | More training: validation loss should keep dropping (default 1500 ends ~0.19; 3000 ends well below 0.15). |
| `python train_toy_transformer.py --steps 1500 --embed-dim 32 --layers 1 --heads 4` | Smaller model (~17k params): final loss much higher (~0.9 instead of ~0.19); generation mostly drifts.    |
| `python train_toy_transformer.py --steps 1500 --embed-dim 128 --layers 3 --heads 4` | Larger model: slower per step, lower final loss, more coherent generation.                               |
| `python train_toy_transformer.py --prompt "count rule: 4"`                         | Mostly produces something like `count rule: 4 5 6 7 8 9.` — occasional digit errors are normal.           |
| `python train_toy_transformer.py --prompt "shape rule: after triangle"`            | The "right" continuation is `comes hexagon.` — model gets it most of the time but not always.             |
| `python train_toy_transformer.py --learning-rate 3e-3 --steps 500`                 | Higher LR → faster early progress, but watch for instability or loss spikes.                              |
| `python train_toy_transformer.py --learning-rate 1e-5 --steps 500`                 | Tiny LR → barely moves; loss stays near the random-guess baseline (~3.58).                                |
| `python train_toy_transformer.py --dropout 0.0`                                    | No regularization on this small dataset → train loss may go below val loss noticeably.                    |

### Things to write in your notes

- Does validation loss keep dropping with more steps, or does it plateau / start rising?
- Does a bigger model learn faster *per step*, or just take longer wall-clock time per step?
- Does generation respect the toy rules, or drift into nonsense?
- What does the very first few characters of generation look like when the prompt is short or unusual?

---

## Definition of done

By the end of Week 1 you should be able to:

- [ ] Run `python train_toy_transformer.py` successfully and see loss decreasing.
- [ ] Explain in one sentence what `input_batch` and `target_batch` contain and why the target is the input shifted right by one.
- [ ] Point at the line where autograd computes gradients (`loss.backward()` in `main`).
- [ ] Point at the line where the optimizer applies the update (`optimizer.step()` in `main`).
- [ ] Point at the line where the causal mask is applied (`masked_fill(...) == 0, float("-inf")` in `MultiHeadCausalSelfAttention.forward`).
- [ ] Explain why we divide attention scores by `sqrt(head_dim)`.
- [ ] Explain in one sentence what residual connections do and why they help.
- [ ] Run at least two experiments from the table above and note the difference.
- [ ] Write the 5-line weekly log from the main learning plan.

---

## Common pitfalls / FAQ

**"My validation loss is below my training loss."**
Expected here. The toy corpus is so structured that the validation split is statistically nearly identical to the training split, and dropout is active during training but disabled during eval. Don't generalize this to real datasets.

**"Loss is stuck near 3.6 and not moving."**
The random-guess loss is `ln(vocab_size)` ≈ 3.58 for this corpus. If loss stays there, the model is not learning. Check that `optimizer.zero_grad` / `loss.backward` / `optimizer.step` all run on every step (in that order) and that the learning rate is not absurdly small.

**"Loss drops fast then explodes (NaN)."**
The learning rate is probably too high. Try the default `--learning-rate 3e-4`, then compare against `1e-3` or `3e-3` once you have a stable baseline.

**"I get `ModuleNotFoundError: No module named 'torch'`."**
Your virtual environment is probably not active, or dependencies were installed into a different Python. Re-run the setup commands from the repo root, then check that `python -m pip show torch` prints package details.

**"My prompt contains characters not in the toy vocabulary."**
Use lowercase prompts made from characters that appear in the generated corpus. For example, `"color rule: after red"`, `"count rule: 4"`, and `"shape rule: after triangle"` are all safe.

**"Training is slow on CPU."**
This is fine — the whole point of Week 1 is the loop, not throughput. To shrink the run further:

```bash
python train_toy_transformer.py --steps 100 --batch-size 16 --embed-dim 32 --layers 1
```

**"I have CUDA but want to compare CPU behavior."**

```bash
python train_toy_transformer.py --device cpu
```

**"Why character-level instead of words or BPE?"**
Pedagogy. The tokenizer fits in 20 lines and lets us spend our attention on the model. Week 2 will use real subword tokenizers via HuggingFace.

**"Why is the corpus so repetitive / silly?"**
On purpose. We need a dataset small enough to train in seconds on CPU but structured enough that "is the model learning?" is visually obvious from generation.

---

## What's next

Week 2 swaps the from-scratch loop for the HuggingFace ecosystem (`transformers`, `datasets`, `accelerate`, `Trainer`). The point of Week 1 is to give you the mental model that lets you understand *what HuggingFace is doing for you* — and what it is hiding.
