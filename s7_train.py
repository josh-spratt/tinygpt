"""Stage 7: Training vs inference.

Training is the loop from the article:

    sample a batch of text -> predict the next token at every position
    -> measure how wrong (cross-entropy loss) -> backpropagate
    -> nudge every parameter a little -> repeat

Inference is stage 6: no loss and no updates, just the forward pass in a loop.

What to look for:
    - The starting loss is about ln(vocab_size), about 6.34 for our 565
      BPE tokens. That's what random guessing scores.
    - Train and val loss falling together. If val stops falling while train
      keeps going, the model is memorising.
    - Samples every few hundred steps, going from noise to words to something
      that looks like Shakespeare.
    - Afterwards, rerun stage 3's nearest() and stage 6's top_next_tokens() on
      the saved model and compare with before.
"""

import torch
import torch.nn.functional as F

from s1_data import load_text, train_val_split
from s2_tokenizer import load_tokenizer
from s5_block import TinyGPT
from s6_generate import generate

BATCH_SIZE = 32
STEPS = 5000
LEARNING_RATE = 3e-4
EVAL_EVERY = 250
CHECKPOINT = "data/tinygpt.pt"

device = "mps" if torch.backends.mps.is_available() else "cpu"


def get_batch(data: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random chunks of text (x) and the same chunks shifted by one (y)."""
    # TODO: pick BATCH_SIZE random start positions; x = data[i:i+block_size],
    # y = data[i+1:i+block_size+1]. y is "the next token" at every position.
    raise NotImplementedError


def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # TODO: F.cross_entropy wants (N, vocab) and (N,), so flatten B and T.
    raise NotImplementedError


@torch.no_grad()
def estimate_loss(model: TinyGPT, data: torch.Tensor, iters: int = 50) -> float:
    # TODO: average loss_fn over `iters` batches, with model.eval(), then
    # model.train() again.
    raise NotImplementedError


if __name__ == "__main__":
    text = load_text()
    tok = load_tokenizer()
    train_text, val_text = train_val_split(text)
    # Encoding the whole corpus with our pure-Python BPE takes about 25 seconds.
    train_data = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tok.encode(val_text), dtype=torch.long)

    model = TinyGPT(tok.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    print(
        f"Training on {device}, {sum(p.numel() for p in model.parameters()):,} parameters"
    )

    # TODO: the training loop:
    #   for step in range(STEPS):
    #       x, y = get_batch(train_data, model.block_size)
    #       loss = loss_fn(model(x.to(device)), y.to(device))
    #       optimizer.zero_grad(); loss.backward(); optimizer.step()
    #       every EVAL_EVERY steps: print train and val loss, and a short sample
    #
    # Then save the weights, and plot the loss curve to out/loss.png:
    #   torch.save(model.state_dict(), CHECKPOINT)
