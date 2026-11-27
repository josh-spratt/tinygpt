"""Stage 1: Training data.

An LLM learns only from the text it is trained on. Before anything else, look
at that text: how big it is, which characters it uses, and which words show up
most. Everything the model can ever "know" is in here.

Run:
    uv run s1_data.py                 # Tiny Shakespeare (downloaded on first run)
    uv run s1_data.py my_text.txt     # any text file

What to look for:
    - How many characters there are. Real LLMs train on trillions of tokens;
      this is about a million characters.
    - How few unique characters there are. That becomes the vocabulary of
      the character-level tokenizer in stage 2.
    - The most common words. These are the patterns the model will pick up
      first.
"""

import sys
import urllib.request
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
CORPUS_PATH = DATA_DIR / "corpus.txt"
TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def download_corpus(path: Path = CORPUS_PATH) -> None:
    """Download Tiny Shakespeare to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Tiny Shakespeare to {path} ...")
    urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)


def load_text(path: Path | str | None = None) -> str:
    """Return the training text. Later stages import this.

    With no path, use data/corpus.txt, downloading Tiny Shakespeare first if
    it isn't there yet.
    """
    if path is None:
        path = CORPUS_PATH
        if not path.exists():
            download_corpus(path)
    return Path(path).read_text(encoding="utf-8")


def train_val_split(text: str, train_fraction: float = 0.9) -> tuple[str, str]:
    """Split the text so we can check the model on text it never trained on."""
    cut = int(len(text) * train_fraction)
    return text[:cut], text[cut:]


def describe(text: str) -> None:
    chars = sorted(set(text))
    words = text.lower().split()
    train, val = train_val_split(text)

    print(f"Characters:        {len(text):,}")
    print(f"Lines:             {text.count(chr(10)):,}")
    print(f"Words:             {len(words):,}")
    print(f"Unique characters: {len(chars)}")
    print(f"  {''.join(chars)!r}")
    print(f"Train / val split: {len(train):,} / {len(val):,} characters")

    print("\nFirst 300 characters:")
    print("-" * 40)
    print(text[:300])
    print("-" * 40)

    print("\nMost common characters:")
    for ch, n in Counter(text).most_common(10):
        print(f"  {ch!r:6} {n:>8,}  {n / len(text):6.2%}")

    print("\nMost common words:")
    for word, n in Counter(words).most_common(15):
        print(f"  {word:12} {n:>7,}")


if __name__ == "__main__":
    describe(load_text(sys.argv[1] if len(sys.argv) > 1 else None))
