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
"""

from collections import Counter

from s1_data import load_text


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> list[int]:
        # TODO: map each character to its ID.
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        # TODO: map each ID back to its character and join them.
        raise NotImplementedError


class BPETokenizer:
    """A tiny byte-pair encoder that starts from characters."""

    def __init__(self, text: str, num_merges: int = 500):
        self.base = CharTokenizer(text)
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) -> new token ID
        self.train(self.base.encode(text), num_merges)

    def train(self, ids: list[int], num_merges: int) -> None:
        # TODO: repeat num_merges times:
        #   1. count adjacent pairs with pair_counts(ids)
        #   2. take the most common pair
        #   3. give it the next unused ID and record it in self.merges
        #   4. replace that pair everywhere with merge(ids, pair, new_id)
        # Print the first 20 merges as text so you can see what it learns.
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        # TODO: start from the character IDs, then apply the merges in the
        # order they were learned.
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        # TODO: expand each merged ID back into its two parts, recursively,
        # until only character IDs remain, then use self.base.decode.
        raise NotImplementedError


def pair_counts(ids: list[int]) -> Counter:
    return Counter(zip(ids, ids[1:]))


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    # TODO: walk the list and replace each occurrence of `pair` with `new_id`.
    raise NotImplementedError


if __name__ == "__main__":
    text = load_text()

    char_tok = CharTokenizer(text)
    sample = "Hello world"
    ids = char_tok.encode(sample)
    print(f"Char vocab size: {char_tok.vocab_size}")
    print(f"{sample!r} -> {ids}")
    assert char_tok.decode(ids) == sample

    # TODO: train a BPETokenizer on the first ~200k characters (it's slow in
    # pure Python), encode "unbelievable", and print each token's text.

    # TODO: compare with tiktoken:
    #   import tiktoken
    #   enc = tiktoken.get_encoding("cl100k_base")
    #   print([enc.decode([t]) for t in enc.encode("unbelievable")])
