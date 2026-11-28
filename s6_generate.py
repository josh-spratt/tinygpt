"""Stage 6: Next-token prediction, and generation.

The model's last output, the logits at the final position, becomes a
probability for every possible next token (softmax). Pick one, add it to the
end, and run the model again. That loop is all generation is.

    for each new token:
        logits = model(context)[last position] / temperature
        keep only the top-k logits
        probs  = softmax(logits)
        next   = sample from probs
        context = context + [next]

What to look for:
    - top_next_tokens("The cat is"): the article's "sleeping 35%" table, for
      your own model. Untrained, it's nearly flat (about 1/565 each).
    - Temperature 0.2 is repetitive and safe; 1.5 is wild. Top-k cuts off
      the long tail of unlikely tokens.
    - Run this again after stage 7 loads trained weights.
"""

import torch

from s5_block import TinyGPT
from s2_tokenizer import BPETokenizer, load_tokenizer


@torch.no_grad()
def top_next_tokens(
    model: TinyGPT, tok: BPETokenizer, prompt: str, k: int = 10
) -> list[tuple[str, float]]:
    # TODO: encode, run the model, softmax the last position, return the top k
    # as (token text, probability). tok.decode([i]) gives a token's text.
    raise NotImplementedError


@torch.no_grad()
def generate(
    model: TinyGPT,
    ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    """ids: (1, T). Returns (1, T + max_new_tokens)."""
    for _ in range(max_new_tokens):
        context = ids[:, -model.block_size :]  # the model can't see further back
        # TODO: the loop body from the docstring.
        # torch.topk, torch.softmax and torch.multinomial do the hard parts.
        raise NotImplementedError
    return ids


if __name__ == "__main__":
    tok = load_tokenizer()
    model = TinyGPT(tok.vocab_size)
    model.eval()

    for token, p in top_next_tokens(model, tok, "The cat is"):
        print(f"  {token!r:10} {p:6.2%}")

    start = torch.tensor([tok.encode("The cat is")])
    for temperature in (0.2, 1.0, 1.5):
        out = generate(model, start, 100, temperature=temperature, top_k=20)
        print(f"\n--- temperature {temperature} ---")
        print(tok.decode(out[0].tolist()))
