"""Stage 2: Tokenization → token IDs.

The model can't read text. It reads integers. A tokenizer turns text into a
list of token IDs and back again.

Build two tokenizers:
    1. CharTokenizer: one token per character. Tiny vocabulary (about 65),
       but long sequences.
    2. BPETokenizer: byte-pair encoding. Start from characters, then
       repeatedly merge the most frequent adjacent pair into a new token.
       Bigger vocabulary, shorter sequences. Real LLMs use this.

Then compare your BPE with tiktoken's cl100k_base on "unbelievable".

What to look for:
    - decode(encode(text)) == text, always.
    - Which merges BPE learns first (probably "e " or "th").
    - How "unbelievable" splits into sub-word pieces. This is why the
      article says "next token", not "next word".

Stages 3-7 use the BPE tokenizer, like real LLMs do. load_tokenizer() trains
it once on the whole corpus and saves it to data/tokenizer.json.
"""

import json
from collections import Counter
from pathlib import Path

from s1_data import DATA_DIR, load_text

NUM_MERGES = 500
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"


class CharTokenizer:
    """The simplest possible tokenizer: one token per character.

    The vocabulary is every distinct character in the training text, and each
    one gets an integer ID. For Tiny Shakespeare that's 65 characters, so IDs
    0-64.

    Trade-off: the vocabulary is tiny, but sequences are long (one token per
    letter), so the model sees less text in its fixed-size window.

    Limitation: a character that wasn't in the training text has no ID, so
    encoding it raises a KeyError (try "café").

    Example:
        >>> tok = CharTokenizer("hello")
        >>> tok.encode("hello")
        [1, 0, 2, 2, 3]
        >>> tok.decode([1, 0, 2, 2, 3])
        'hello'
    """

    def __init__(self, text: str):
        """Build the vocabulary from `text`.

        `set(text)` finds the distinct characters, and `sorted` puts them in a
        fixed order, so the same text always produces the same IDs. Two lookup
        tables are built, one for each direction:
            stoi ("string to int"): character -> ID, used by encode
            itos ("int to string"): ID -> character, used by decode
        """
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        """How many distinct tokens there are (65 for Tiny Shakespeare).

        Later stages need this number. The model's embedding table needs one
        row per token, and its final layer gives one score per token.
        """
        return len(self.stoi)

    def encode(self, text: str) -> list[int]:
        """Turn text into a list of token IDs, one per character."""
        return [self.stoi[char] for char in text]

    def decode(self, ids: list[int]) -> str:
        """Turn a list of token IDs back into text. The inverse of encode."""
        return "".join([self.itos[id] for id in ids])


class BPETokenizer:
    """A tiny byte-pair encoding (BPE) tokenizer that starts from characters.

    BPE learns its vocabulary from the data. It starts with single
    characters, then repeatedly finds the most common pair of adjacent tokens
    and makes that pair a new token. After N merges the vocabulary has
    (characters + N) tokens, and common chunks like "th", "e " or " the"
    become single tokens.

    Trade-off (the opposite of CharTokenizer): a bigger vocabulary, but
    shorter sequences. On Tiny Shakespeare, 500 merges turn 1000 characters
    into about 400 tokens, so the model sees about 2.5x more text in the same
    window.

    Because words are built from learned pieces, a word the tokenizer never
    saw still works: "unbelievable" becomes un + be + li + e + v + ab + le.

    How this differs from real tokenizers like GPT-4's (tiktoken):
        - Real ones start from the 256 possible bytes, not from characters,
          so any text at all can be encoded (emoji, any language).
        - Real ones first split text into word-like chunks with a regex, so
          merges never cross word boundaries. Ours can learn "e " (the end
          of one word plus a space), but GPT-style tokenizers attach the
          space to the start of the next word instead (" the").
        - Real ones are trained on far more text and do ~100,000 merges.

    Attributes:
        base: the CharTokenizer that defines the starting vocabulary.
        merges: the learned rules, in the order they were learned. Each maps
            a pair of token IDs to the new ID that replaces it, for example
            (stoi['e'], stoi[' ']) -> 65. Python dicts keep insertion order,
            and encode relies on that.
    """

    def __init__(self, text: str, num_merges: int = 500):
        """Learn `num_merges` merges from `text`.

        The character vocabulary comes from the same text, then training
        starts from that text's character IDs.
        """
        self.base = CharTokenizer(text)
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) -> new token ID
        self.train(self.base.encode(text), num_merges)

    @property
    def vocab_size(self) -> int:
        """Characters plus learned merges: 65 + 500 = 565 for Tiny Shakespeare."""
        return self.base.vocab_size + len(self.merges)

    def save(self, path: Path | str) -> None:
        """Write the vocabulary to a JSON file, so it never has to be retrained.

        Two things fully define a trained BPE tokenizer: the base characters
        and the ordered list of merges. Real tokenizers ship the same way, as a
        file next to the model's weights.
        """
        chars = "".join(self.base.itos[i] for i in range(self.base.vocab_size))
        merges = [[a, b, new] for (a, b), new in self.merges.items()]
        Path(path).write_text(json.dumps({"chars": chars, "merges": merges}))

    @classmethod
    def load(cls, path: Path | str) -> "BPETokenizer":
        """Rebuild a tokenizer from a file written by save(), without training."""
        data = json.loads(Path(path).read_text())
        tok = cls.__new__(cls)  # skip __init__, so no training happens
        tok.base = CharTokenizer(data["chars"])
        tok.merges = {(a, b): new for a, b, new in data["merges"]}
        return tok

    def train(self, ids: list[int], num_merges: int) -> None:
        """Learn merge rules from a list of character IDs.

        Each round:
            1. Count every adjacent pair of tokens.
            2. Take the most common pair.
            3. Give it the next unused ID (the 65 characters use 0-64, so
               round 0 gets 65, round 1 gets 66, and so on).
            4. Record the rule in self.merges.
            5. Replace that pair everywhere, so the next round counts pairs
               in the shorter list. This is how merges stack: once "th" is a
               token, " " + "th" can become " th".

        Stops early if the list gets down to a single token and there are no
        pairs left. Prints the first 20 merges so you can see what it learns.
        """
        for n in range(num_merges):
            counts = pair_counts(ids)
            if not counts:
                break
            pair = counts.most_common(1)[0][0]
            new_id = self.base.vocab_size + n
            self.merges[pair] = new_id
            ids = merge(ids, pair, new_id)
            if n < 20:
                print(f"merge {n + 1}: {self.decode([new_id])!r}")

    def encode(self, text: str) -> list[int]:
        """Turn text into token IDs by replaying the learned merges.

        Start from character IDs, then apply every rule in self.merges in the
        order it was learned. Order matters: " th" is made from " " plus the
        "th" token, so the "th" rule has to run first.

        Training discovers the merges, and encoding replays them.

        This makes one pass over the text per merge (500 passes). That's fine
        for learning, but real tokenizers are much faster.
        """
        ids = self.base.encode(text)
        for pair, new_id in self.merges.items():
            ids = merge(ids, pair, new_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Turn token IDs back into text by unpacking merges.

        Every ID is either a plain character (below base.vocab_size) or a
        merged token made from exactly two earlier tokens, which might be
        merged tokens themselves. Decoding unpacks them like nested dolls
        until only characters remain, then hands those to the char tokenizer:

            " th"  ->  " " + "th"  ->  " " + "t" + "h"

        self.merges goes pair -> new ID, so this first builds the reverse
        lookup (new ID -> pair) to find each token's two parts.
        """
        parents = {new: pair for pair, new in self.merges.items()}

        def expand(i: int) -> list[int]:
            """Return the character IDs that token `i` stands for.

            Recursive. A character ID is returned as-is (the base case, which
            stops the recursion). A merged ID is split into its two parts, and
            each part is expanded in turn.
            """
            if i < self.base.vocab_size:
                return [i]
            a, b = parents[i]
            return expand(a) + expand(b)

        char_ids = []
        for i in ids:
            char_ids += expand(i)
        return self.base.decode(char_ids)


def pair_counts(ids: list[int]) -> Counter:
    """Count how often each pair of adjacent tokens appears.

    `zip(ids, ids[1:])` lines the list up against itself shifted by one, which
    gives every neighbouring pair:

        ids        = [1, 2, 3, 1, 2]
        ids[1:]    = [2, 3, 1, 2]
        zip(...)  -> (1, 2), (2, 3), (3, 1), (1, 2)
        result     = Counter({(1, 2): 2, (2, 3): 1, (3, 1): 1})

    BPE training uses this to find the most common pair to merge next.
    """
    return Counter(zip(ids, ids[1:]))


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`.

    Walks the list left to right, building a new one. On a match it writes
    `new_id` and skips ahead 2 (both items are used up). Otherwise it copies
    the item and moves ahead 1. Each match makes the list one shorter.

        >>> merge([1, 2, 3, 1, 2], (1, 2), 99)
        [99, 3, 99]

    Used both when training (to apply a newly learned rule) and when encoding
    (to replay each rule on new text).
    """
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def load_tokenizer(path: Path = TOKENIZER_PATH) -> BPETokenizer:
    """The tokenizer stages 3-7 use: BPE, trained once on the whole corpus.

    The first call trains on data/corpus.txt with NUM_MERGES merges (under a
    minute in pure Python) and saves the result to `path`. Every later call
    just loads that file. That's how real LLMs work too: the tokenizer is
    trained once, before the model, and then never changes.

    If you switch to a different corpus, delete data/tokenizer.json so it
    gets retrained on the new text.
    """
    if path.exists():
        return BPETokenizer.load(path)
    print(f"Training a {NUM_MERGES}-merge BPE tokenizer on the full corpus (one time only)...")
    tok = BPETokenizer(load_text(), NUM_MERGES)
    tok.save(path)
    print(f"Saved to {path}")
    return tok


if __name__ == "__main__":
    text = load_text()

    char_tok = CharTokenizer(text)
    sample = "Hello world"
    ids = char_tok.encode(sample)
    print(f"Char vocab size: {char_tok.vocab_size}")
    print(f"{sample!r} -> {ids}")
    assert char_tok.decode(ids) == sample

    bpe = BPETokenizer(text[:200_000], num_merges=500)
    word = "unbelievable"
    bpe_ids = bpe.encode(word)
    print(f"\nBPE vocab size: {char_tok.vocab_size + len(bpe.merges)}")
    print(f"Ours:     {[bpe.decode([t]) for t in bpe_ids]}")
    assert bpe.decode(bpe_ids) == word

    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    print(f"tiktoken: {[enc.decode([t]) for t in enc.encode(word)]}")

    passage = text[:1000]
    print(
        f"\n1000 chars of Shakespeare -> "
        f"{len(char_tok.encode(passage))} char tokens, "
        f"{len(bpe.encode(passage))} BPE tokens"
    )
