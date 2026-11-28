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
      stage 7 and see whether tokens used in similar ways end up close
      together: vowels near vowels, " the" near " a", word endings near other
      word endings.
"""

import torch
import torch.nn as nn

from s2_tokenizer import BPETokenizer, load_tokenizer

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
    table: nn.Embedding, tok: BPETokenizer, token: str, k: int = 5
) -> list[tuple[str, float]]:
    """The k tokens whose vectors are most similar to `token`'s.

    `token` is one token's text, like "e" or " the". tok.encode(token)[0] is
    its ID, and tok.decode([i]) turns an ID back into text.
    """
    # TODO: cosine similarity between token's vector and every other vector
    # (torch.nn.functional.cosine_similarity), then the top k, excluding token.
    raise NotImplementedError


if __name__ == "__main__":
    tok = load_tokenizer()
    emb = Embeddings(tok.vocab_size)

    ids = torch.tensor([tok.encode("Hello there")])
    x = emb(ids)
    print(f"Tokens {[tok.decode([i]) for i in ids[0].tolist()]}")
    print(f"IDs {ids.tolist()} -> shape {tuple(x.shape)}")
    first = ids[0, 0].item()
    print(
        f"Vector for {tok.decode([first])!r} (first 8 of {N_EMBD}): "
        f"{emb.token.weight[first][:8].tolist()}"
    )

    for token in ["a", "e", "A", ".", " the", " and"]:
        if len(tok.encode(token)) == 1:  # only strings that are a single token
            print(f"nearest({token!r}) = {nearest(emb.token, tok, token)}")
