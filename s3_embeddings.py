"""Stage 3: Embeddings.

A token ID like 42 carries no meaning; it's just an index. An embedding table
turns each ID into a vector of learned numbers. Training moves tokens that are
used in similar ways closer together.

The model also needs to know *where* each token is, because attention (stage 4)
ignores order on its own. So it adds a second table: a positional embedding,
one vector per position.

    x = token_embedding[ids] + position_embedding[0..T-1]

What to look for:
    - One token's vector: just numbers, like [0.21, -0.73, ...].
    - nearest(): before training the neighbours are random. Rerun it after
      stage 7 and see whether similar characters (vowels, digits, upper and
      lower case of a letter) end up close together.
"""

import torch
import torch.nn as nn

from s1_data import load_text
from s2_tokenizer import CharTokenizer

N_EMBD = 64  # size of each vector
BLOCK_SIZE = 128  # the longest context the model sees


class Embeddings(nn.Module):
    def __init__(
        self, vocab_size: int, n_embd: int = N_EMBD, block_size: int = BLOCK_SIZE
    ):
        super().__init__()
        self.token = nn.Embedding(vocab_size, n_embd)
        self.position = nn.Embedding(block_size, n_embd)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids has shape (batch, T). Return shape (batch, T, n_embd).
        # TODO: look up token vectors, add position vectors for 0..T-1.
        raise NotImplementedError


def nearest(
    table: nn.Embedding, tok: CharTokenizer, ch: str, k: int = 5
) -> list[tuple[str, float]]:
    """The k characters whose vectors are most similar to ch's."""
    # TODO: cosine similarity between ch's vector and every other vector
    # (torch.nn.functional.cosine_similarity), then the top k, excluding ch.
    raise NotImplementedError


if __name__ == "__main__":
    tok = CharTokenizer(load_text())
    emb = Embeddings(tok.vocab_size)

    ids = torch.tensor([tok.encode("Hello")])
    x = emb(ids)
    print(f"IDs {ids.tolist()} -> shape {tuple(x.shape)}")
    print(
        f"Vector for 'H' (first 8 of {N_EMBD}): {emb.token.weight[tok.stoi['H']][:8].tolist()}"
    )

    for ch in ["a", "e", "A", "1", "."]:
        if ch in tok.stoi:
            print(f"nearest({ch!r}) = {nearest(emb.token, tok, ch)}")
