"""Stage 5: The transformer block, and the whole model.

A block is attention followed by a small feed-forward network, each wrapped
in a residual connection and layer norm:

    x = x + attention(layer_norm_1(x))   tokens share information
    x = x + feed_forward(layer_norm_2(x)) each token "thinks" on its own

Stack several blocks, then a final linear layer turns each position's vector
into one score (logit) per vocabulary token: the model's guess for the next
token.

What to look for:
    - The parameter count. "Billions of parameters" means billions of numbers
      in matrices like these; ours has about a million.
    - The output shape (batch, T, vocab_size): a prediction at every position,
      not just the last one. That's what makes training efficient.
"""

import torch
import torch.nn as nn

from s3_embeddings import BLOCK_SIZE, N_EMBD, Embeddings
from s4_attention import MultiHeadAttention

N_HEAD = 4
N_LAYER = 4


class FeedForward(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        # TODO: Linear(n_embd, 4 * n_embd) -> GELU -> Linear(4 * n_embd, n_embd)
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: the two residual lines from the docstring.
        raise NotImplementedError


class TinyGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_embd: int = N_EMBD,
        n_head: int = N_HEAD,
        n_layer: int = N_LAYER,
        block_size: int = BLOCK_SIZE,
    ):
        super().__init__()
        self.block_size = block_size
        self.embed = Embeddings(vocab_size, n_embd, block_size)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: (B, T) -> logits: (B, T, vocab_size)
        # TODO: embed -> blocks -> ln_f -> head
        raise NotImplementedError


if __name__ == "__main__":
    from s1_data import load_text
    from s2_tokenizer import CharTokenizer

    tok = CharTokenizer(load_text())
    model = TinyGPT(tok.vocab_size)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    ids = torch.tensor([tok.encode("The cat is")])
    logits = model(ids)
    print(f"Input shape {tuple(ids.shape)} -> logits shape {tuple(logits.shape)}")
