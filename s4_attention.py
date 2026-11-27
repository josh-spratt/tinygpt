"""Stage 4: Self-attention, by hand.

Attention lets each token look back at earlier tokens and pull in what's
relevant. Every token makes three vectors:

    Query: what am I looking for?
    Key:   what do I contain?
    Value: what do I pass on if you attend to me?

    scores  = Q @ K.T / sqrt(d_k)    how well each query matches each key
    mask    = no looking at the future (upper triangle -> -inf)
    weights = softmax(scores)        each row sums to 1
    out     = weights @ V            a weighted blend of earlier tokens

Do it first in plain NumPy on 4 tokens so nothing is hidden, then write the
PyTorch version with several heads for stage 5.

What to look for:
    - The heatmap is lower-triangular: token 3 can see tokens 0-3, never 4+.
    - Each row sums to 1: attention is a weighted average.
    - With random weights the pattern is meaningless. After training (stage
      7), plot it again on a real sentence.
"""

import numpy as np
import torch
import torch.nn as nn


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    # TODO: subtract the max along `axis` first so exp() can't overflow.
    raise NotImplementedError


def attention_numpy(x: np.ndarray, Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray):
    """x has shape (T, n_embd). Return (out, weights)."""
    # TODO: the five lines from the docstring above.
    raise NotImplementedError


def plot_weights(
    weights: np.ndarray, labels: list[str], path: str = "out/attention.png"
) -> None:
    # TODO: matplotlib imshow of `weights`, tokens on both axes, save to `path`.
    raise NotImplementedError


class MultiHeadAttention(nn.Module):
    """The PyTorch version, used by stage 5."""

    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        mask = torch.tril(torch.ones(block_size, block_size)).bool()
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        # TODO:
        #   1. q, k, v = self.qkv(x).split(C, dim=-1)
        #   2. reshape each to (B, n_head, T, C // n_head)
        #   3. scores, mask with self.mask[:T, :T], softmax, @ v
        #   4. put the heads back together into (B, T, C) and apply self.proj
        raise NotImplementedError


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    tokens = ["The", "cat", "is", "sleeping"]
    T, d = len(tokens), 8
    x = rng.normal(size=(T, d))
    Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))

    out, weights = attention_numpy(x, Wq, Wk, Wv)
    np.set_printoptions(precision=2, suppress=True)
    print("Attention weights (row = query token, column = key token):")
    print(weights)
    print("Row sums:", weights.sum(axis=-1))
    plot_weights(weights, tokens)
