"""Tiny character-level transformer trained on a generated toy dataset.

This script is the Week 1 deliverable for the 6-month AI/ML learning plan.
It is intentionally written in a single file so a beginner can read top to
bottom and see every step: data, tokenization, model, training, generation.

Reading order (top to bottom):
    1. set_seed / choose_device  - reproducibility and hardware selection
    2. build_toy_corpus          - the synthetic training data
    3. CharTokenizer             - text <-> integer ids
    4. get_batch                 - random training windows + shifted targets
    5. MultiHeadCausalSelfAttention / FeedForward / TransformerBlock
    6. TinyTransformerLanguageModel - puts the blocks together
    7. estimate_loss             - stable loss measurement
    8. main                      - the actual training loop and generation
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def set_seed(seed: int) -> None:
    # Seeding every RNG we touch makes runs reproducible. Useful when you
    # change one thing at a time and want to be sure the diff in results
    # came from your change, not from random initialization.
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested_device: str) -> torch.device:
    if requested_device == "cpu":
        return torch.device("cpu")
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot see a CUDA device.")
        return torch.device("cuda")
    if requested_device == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested, but this PyTorch install cannot use Apple Silicon GPU acceleration.")
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_toy_corpus(repeats: int) -> str:
    """Generate a small, highly structured text corpus.

    The patterns are deliberately simple (color rules, shape rules, counting,
    short stories) so a tiny model can learn them in a few hundred steps on
    CPU. If the model can predict these patterns, you have proven the whole
    pipeline works end to end.
    """
    colors = ["red", "blue", "green", "yellow", "purple", "orange"]
    shapes = ["circle", "square", "triangle", "hexagon"]
    lines: list[str] = []

    for item_index in range(repeats):
        color = colors[item_index % len(colors)]
        next_color = colors[(item_index + 1) % len(colors)]
        shape = shapes[(item_index // len(colors)) % len(shapes)]
        next_shape = shapes[((item_index // len(colors)) + 1) % len(shapes)]
        start_digit = item_index % 10
        count_sequence = " ".join(str((start_digit + offset) % 10) for offset in range(6))

        lines.append(f"color rule: after {color} comes {next_color}.\n")
        lines.append(f"shape rule: after {shape} comes {next_shape}.\n")
        lines.append(f"count rule: {count_sequence}.\n")
        lines.append(f"mini story: {color} {shape} becomes {next_color} {next_shape}.\n")

    return "".join(lines)


class CharTokenizer:
    """Map each unique character in the corpus to a unique integer id.

    Real LLMs use subword tokenizers (BPE, SentencePiece) so they can share
    weights across word fragments. Character-level is the simplest possible
    tokenizer and lets us focus on the model, not the tokenizer.
    """

    def __init__(self, text: str) -> None:
        self.characters = sorted(set(text))
        self.char_to_index = {character: index for index, character in enumerate(self.characters)}
        self.index_to_char = {index: character for character, index in self.char_to_index.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.characters)

    def encode(self, text: str) -> torch.Tensor:
        missing_characters = sorted(set(text) - set(self.char_to_index))
        if missing_characters:
            raise ValueError(f"Prompt contains characters not in the toy vocabulary: {missing_characters}")
        return torch.tensor([self.char_to_index[character] for character in text], dtype=torch.long)

    def decode(self, token_ids: torch.Tensor) -> str:
        return "".join(self.index_to_char[int(token_id)] for token_id in token_ids.tolist())


def split_data(encoded_text: torch.Tensor, train_fraction: float) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")
    train_size = int(len(encoded_text) * train_fraction)
    return encoded_text[:train_size], encoded_text[train_size:]


def validate_split_sizes(train_data: torch.Tensor, validation_data: torch.Tensor, block_size: int) -> None:
    minimum_tokens = block_size + 1
    if len(train_data) < minimum_tokens or len(validation_data) < minimum_tokens:
        raise ValueError(
            "The toy corpus is too small for this block size. "
            f"Need at least {minimum_tokens} tokens in both train and validation splits. "
            "Increase --repeats or lower --block-size."
        )


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` random windows of length `block_size`.

    For each sampled window starting at index `s`, the input is data[s:s+block]
    and the target is data[s+1:s+block+1]. The target is the input shifted
    one step to the right - this is "next-token prediction": at every position
    the model must predict the character that comes next.

    Returns:
        input_batch:  shape (batch_size, block_size)
        target_batch: shape (batch_size, block_size)
    """
    # We need start indices `s` such that data[s + 1 : s + block_size + 1]
    # is fully in range. That requires `s <= len(data) - block_size - 1`,
    # so `randint` upper bound (exclusive) is `len(data) - block_size`.
    upper_bound = len(data) - block_size
    if upper_bound < 1:
        raise ValueError("Dataset is too small for the requested block size.")

    batch_offsets = torch.randint(upper_bound, (batch_size,)).tolist()
    input_batch = torch.stack([data[start_index : start_index + block_size] for start_index in batch_offsets])
    target_batch = torch.stack([data[start_index + 1 : start_index + block_size + 1] for start_index in batch_offsets])
    return input_batch.to(device), target_batch.to(device)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    block_size: int
    embed_dim: int
    num_heads: int
    num_layers: int
    dropout: float


class MultiHeadCausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask.

    Self-attention lets each position look at every other position in the
    sequence and decide how much each one matters. The "causal" mask blocks
    a position from attending to *later* positions - otherwise the model
    could cheat by reading the answer.

    Shapes inside forward():
        B = batch size, T = sequence length, C = embed_dim, H = num_heads,
        D = head_dim = C / H
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.embed_dim % config.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")

        self.embed_dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        # Compute Q, K, V for every head with one fused linear, then split.
        self.query_key_value = nn.Linear(config.embed_dim, 3 * config.embed_dim)
        self.output_projection = nn.Linear(config.embed_dim, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        # Lower-triangular matrix: position i may only attend to positions <= i.
        # Stored as a buffer so it moves with .to(device) but is not a parameter.
        causal_mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, embed_dim = hidden_states.shape  # (B, T, C)

        # One linear produces concatenated Q, K, V; split along the channel dim.
        query_states, key_states, value_states = self.query_key_value(hidden_states).split(self.embed_dim, dim=2)

        # Reshape (B, T, C) -> (B, H, T, D) so each head attends independently.
        query_states = self._split_heads(query_states, batch_size, sequence_length)
        key_states = self._split_heads(key_states, batch_size, sequence_length)
        value_states = self._split_heads(value_states, batch_size, sequence_length)

        # Scaled dot-product attention: scores[b, h, i, j] = how much token i
        # should attend to token j. Divide by sqrt(D) so the softmax does not
        # saturate when D is large.
        attention_scores = query_states @ key_states.transpose(-2, -1)  # (B, H, T, T)
        attention_scores = attention_scores / math.sqrt(self.head_dim)

        # Replace future positions with -inf so softmax sends them to zero.
        attention_scores = attention_scores.masked_fill(
            self.causal_mask[:, :, :sequence_length, :sequence_length] == 0,
            float("-inf"),
        )
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Weighted sum of values, then merge heads back into (B, T, C).
        context_states = attention_weights @ value_states  # (B, H, T, D)
        context_states = context_states.transpose(1, 2).contiguous().view(batch_size, sequence_length, embed_dim)
        return self.output_projection(context_states)

    def _split_heads(
        self,
        tensor: torch.Tensor,
        batch_size: int,
        sequence_length: int,
    ) -> torch.Tensor:
        # (B, T, C) -> (B, T, H, D) -> (B, H, T, D)
        return tensor.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)


class FeedForward(nn.Module):
    """Per-position 2-layer MLP. Mixes information across channels (not tokens).

    Attention mixes information *across positions*; this network mixes
    information *within each position's channel vector*. Together they form
    one transformer block.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.embed_dim, 4 * config.embed_dim),
            nn.GELU(),
            nn.Linear(4 * config.embed_dim, config.embed_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.net(hidden_states)


class TransformerBlock(nn.Module):
    """One transformer block: pre-norm attention + pre-norm feed-forward,
    each wrapped in a residual connection.

    Pre-norm (LayerNorm before the sublayer) is the modern default - it
    trains more stably than the original post-norm variant from the 2017
    "Attention Is All You Need" paper.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embed_dim)
        self.feed_forward_norm = nn.LayerNorm(config.embed_dim)
        self.attention = MultiHeadCausalSelfAttention(config)
        self.feed_forward = FeedForward(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Residual connections (the `hidden_states + ...` pattern) let the
        # block *add* refinement on top of its input rather than replacing it.
        # This keeps gradients flowing cleanly through deep stacks.
        hidden_states = hidden_states + self.attention(self.attention_norm(hidden_states))
        hidden_states = hidden_states + self.feed_forward(self.feed_forward_norm(hidden_states))
        return hidden_states


class TinyTransformerLanguageModel(nn.Module):
    """Small GPT-style decoder-only transformer for next-character prediction."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        # Token embedding: each character id becomes a learned vector.
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        # Position embedding: each position 0..block_size-1 also gets a vector.
        # Without this, attention would be order-blind (it is permutation
        # invariant on its own).
        self.position_embedding = nn.Embedding(config.block_size, config.embed_dim)
        self.blocks = nn.Sequential(*[TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.embed_dim)
        # Output head projects each position's vector into vocab-sized logits.
        self.output_head = nn.Linear(config.embed_dim, config.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.config.block_size:
            raise ValueError("Input sequence is longer than the configured block size.")

        position_ids = torch.arange(sequence_length, device=input_ids.device)
        # Sum (not concatenate) of token + position embeddings is the standard
        # GPT-style choice. Both vectors have the same shape (B, T, C).
        hidden_states = self.token_embedding(input_ids) + self.position_embedding(position_ids)
        hidden_states = self.blocks(hidden_states)
        hidden_states = self.final_norm(hidden_states)
        logits = self.output_head(hidden_states)  # (B, T, vocab_size)

        loss = None
        if target_ids is not None:
            # Cross-entropy expects (N, classes) and (N,). Flatten over batch+time.
            loss = F.cross_entropy(
                logits.reshape(batch_size * sequence_length, self.config.vocab_size),
                target_ids.reshape(batch_size * sequence_length),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Sample `max_new_tokens` characters autoregressively after `input_ids`.

        Each step: feed the most recent block_size tokens, take the logits
        at the *last* position, turn them into a probability distribution,
        sample one character, append, repeat.
        """
        generated_ids = input_ids
        for _ in range(max_new_tokens):
            # The model only sees up to block_size tokens at a time; if the
            # generation grows past that, we keep the most recent window.
            context_ids = generated_ids[:, -self.config.block_size :]
            logits, _ = self(context_ids)
            next_token_logits = logits[:, -1, :]  # logits for the next character
            probabilities = F.softmax(next_token_logits, dim=-1)
            # multinomial = "stochastic" sampling. Using argmax instead would
            # be greedy decoding (deterministic but often repetitive).
            next_token_id = torch.multinomial(probabilities, num_samples=1)
            generated_ids = torch.cat((generated_ids, next_token_id), dim=1)
        return generated_ids


@torch.no_grad()
def estimate_loss(
    model: TinyTransformerLanguageModel,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    eval_batches: int,
    device: torch.device,
) -> dict[str, float]:
    """Average loss over several batches, with dropout disabled.

    A single batch's loss is noisy. Averaging across `eval_batches` random
    batches (and switching to model.eval() so dropout is off) gives a much
    more stable signal of how training is progressing.
    """
    model.eval()
    losses: dict[str, float] = {}

    for split_name, split_data_tensor in (("train", train_data), ("val", validation_data)):
        split_losses = torch.empty(eval_batches)
        for batch_index in range(eval_batches):
            input_batch, target_batch = get_batch(split_data_tensor, batch_size, block_size, device)
            _, loss = model(input_batch, target_batch)
            if loss is None:
                raise RuntimeError("Loss should be available when targets are provided.")
            split_losses[batch_index] = loss.item()
        losses[split_name] = split_losses.mean().item()

    model.train()
    return losses


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def positive_int(raw_value: str) -> int:
    value = int(raw_value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be an integer >= 1")
    return value


def non_negative_int(raw_value: str) -> int:
    value = int(raw_value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be an integer >= 0")
    return value


def positive_float(raw_value: str) -> float:
    value = float(raw_value)
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def dropout_probability(raw_value: str) -> float:
    value = float(raw_value)
    if not math.isfinite(value) or not 0.0 <= value < 1.0:
        raise argparse.ArgumentTypeError("must be in the range [0, 1)")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny transformer on a generated toy text dataset.")
    parser.add_argument("--steps", type=positive_int, default=1500, help="Number of optimizer steps to run.")
    parser.add_argument("--batch-size", type=positive_int, default=32, help="Training examples per batch.")
    parser.add_argument("--block-size", type=positive_int, default=64, help="Context length in characters.")
    parser.add_argument("--embed-dim", type=positive_int, default=64, help="Transformer embedding width.")
    parser.add_argument("--heads", type=positive_int, default=4, help="Number of attention heads.")
    parser.add_argument("--layers", type=positive_int, default=2, help="Number of transformer blocks.")
    parser.add_argument("--dropout", type=dropout_probability, default=0.1, help="Dropout probability.")
    parser.add_argument("--learning-rate", type=positive_float, default=3e-4, help="AdamW learning rate.")
    parser.add_argument("--eval-interval", type=positive_int, default=100, help="Steps between loss reports.")
    parser.add_argument("--eval-batches", type=positive_int, default=10, help="Batches used for each loss estimate.")
    parser.add_argument("--repeats", type=positive_int, default=600, help="How many times to repeat the toy patterns.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible training.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto", help="Device to use.")
    parser.add_argument("--prompt", default="color rule: after red", help="Prompt used for generation after training.")
    parser.add_argument("--generate-tokens", type=non_negative_int, default=180, help="Characters to sample after the prompt.")
    args = parser.parse_args()
    if args.prompt == "":
        parser.error("--prompt must not be empty")
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)

    corpus = build_toy_corpus(args.repeats)
    tokenizer = CharTokenizer(corpus)
    encoded_corpus = tokenizer.encode(corpus)
    train_data, validation_data = split_data(encoded_corpus, train_fraction=0.9)
    validate_split_sizes(train_data, validation_data, args.block_size)

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        embed_dim=args.embed_dim,
        num_heads=args.heads,
        num_layers=args.layers,
        dropout=args.dropout,
    )
    model = TinyTransformerLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"Using device: {device}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Training tokens: {len(train_data)} | Validation tokens: {len(validation_data)}")
    print(f"Parameters: {count_parameters(model):,}")

    # ---- The training loop. This is the four-step cycle behind almost every
    # PyTorch model: zero_grad, forward, backward, step. Read it carefully -
    # most production training scripts add features around this core, but the
    # core itself never changes.
    for step in range(1, args.steps + 1):
        input_batch, target_batch = get_batch(train_data, args.batch_size, args.block_size, device)

        # 1. Reset gradients from the previous step. PyTorch accumulates
        #    gradients by default, so each training step should clear them.
        optimizer.zero_grad(set_to_none=True)
        # 2. Forward pass: compute predictions and loss.
        _, loss = model(input_batch, target_batch)
        if loss is None:
            raise RuntimeError("Loss should be available when targets are provided.")

        # 3. Backward pass: autograd walks the graph and fills .grad on every
        #    learnable parameter that contributed to `loss`.
        loss.backward()
        # 4. Optimizer step: apply the AdamW update rule using those .grad values.
        optimizer.step()

        should_report = step == 1 or step % args.eval_interval == 0 or step == args.steps
        if should_report:
            losses = estimate_loss(
                model,
                train_data,
                validation_data,
                args.batch_size,
                args.block_size,
                args.eval_batches,
                device,
            )
            print(f"step {step:04d} | train loss {losses['train']:.3f} | val loss {losses['val']:.3f}")

    # ---- Generation: sample text from the trained model.
    model.eval()
    prompt_ids = tokenizer.encode(args.prompt).unsqueeze(0).to(device)
    generated_ids = model.generate(prompt_ids, max_new_tokens=args.generate_tokens)[0].cpu()

    print("\nPrompt:")
    print(args.prompt)
    print("\nGenerated:")
    print(tokenizer.decode(generated_ids))


if __name__ == "__main__":
    main()
