# tinygpt

A tiny GPT, built one step at a time, to understand what actually happens
between typing a prompt and getting a response.

Each stage is one file that matches one step of the LLM pipeline. Every stage
prints or plots something, so you can *see* the step instead of taking it on
faith.

```
training data → tokenization → token IDs → embeddings
  → transformer (self-attention + feed-forward) → next-token prediction
  → generation
```

The pipeline follows Brijesh Soni's article
[How Does an LLM Actually Work? A Simple Visual Guide](https://medium.com/@brijeshsoni170/how-does-an-llm-actually-work-a-simple-visual-guide-74fb3830d272).

## Setup

```bash
uv sync
```

## Stages

| Stage | File | Step | What you'll see |
| --- | --- | --- | --- |
| 1 | `s1_data.py` | Training data | The text is the model's entire world: its size, characters, and most common words |
| 2 | `s2_tokenizer.py` | Tokenization → token IDs | A character tokenizer, then a tiny BPE, then a comparison with `tiktoken` on `"unbelievable"`. Stages 3–7 use the BPE tokenizer |
| 3 | `s3_embeddings.py` | Embeddings | Each token ID becomes a vector; nearest neighbours are random before training |
| 4 | `s4_attention.py` | Self-attention | Q·Kᵀ, the causal mask and softmax, by hand in NumPy, plotted as a heatmap |
| 5 | `s5_block.py` | Transformer block | Attention + feed-forward + residuals + layer norm, stacked; the parameter count |
| 6 | `s6_generate.py` | Next-token prediction | The top-10 next-token probabilities, and the generation loop with temperature and top-k |
| 7 | `s7_train.py` | Training vs inference | The loss curve, then stages 3 and 6 rerun on the trained model |

Run a stage with:

```bash
uv run s1_data.py
```

The first run of stage 1 downloads
[Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
(about 1.1 MB) into `data/corpus.txt`. To use your own text, pass a path:
`uv run s1_data.py path/to/text.txt`, or save it as `data/corpus.txt`.

Stages 1 and 2 are done. Stages 3–7 are stubs: each one has a docstring that
says what to build and what to look for, and `TODO`s where the code goes.

Like real LLMs, the model uses a BPE tokenizer (565 tokens: 65 characters plus
500 merges). The first stage that needs it trains it on the whole corpus,
which takes under a minute, and saves it to `data/tokenizer.json`. After that
it just loads. Delete that file if you change the corpus.

## Notes

`NOTES.md` is a journal: write down what each stage showed you while it is
fresh.

## Further reading

- Andrej Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
