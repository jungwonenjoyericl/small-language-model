# Architecture and Learning Notes

## 1. Architecture in one minute

```text
TinyShakespeare.txt
  → count characters and build the vocabulary
  → encode the text and write the training and validation splits as .npy files
  → build batches of X and Y from the training file
  → look up and add token and position vectors for X
  → produce embeddings of shape [B, T, C] and discard them
```

| File | Responsibility |
| --- | --- |
| [main.py](src/main.py) | Selects TinyShakespeare, runs preprocessing, and calls `Model.embed()` for each training batch. |
| [tokenizer.py](src/tokenizer.py) | Collects characters, builds the vocabulary, and converts between text and token IDs. |
| [data_loader.py](src/data_loader.py) | Reads text in chunks, writes both splits, and builds batches with the next character as the target. |
| [model.py](src/model.py) | Creates the embedding tables and adds vectors looked up from them. It also contains stubs for attention and training. |
| [config.py](src/config.py) | Holds defaults for preprocessing, batching, and model dimensions. |

## 2. How the current code works

### From characters to stored token IDs

`main.py` reads UTF-8 text in chunks of up to 10,000 characters. The first pass counts characters and collects every distinct character, including spaces and newlines. `build_vocab()` sorts them and assigns IDs starting at 0. `stoi` maps a character to its ID, and `itos` maps the ID back to its character. Each character produces one ID.

On the second pass, `preprocess()` encodes the whole text with the same vocabulary. The first 90 percent of the characters (rounded down) go into the training split, and the rest go into validation. Both preserve source order. The files are `TinyShakespeare_train.npy` and `TinyShakespeare_val.npy` under `data/processed/`. The training data is for future weight updates, and validation will measure performance on the held-out portion. Today, `main.py` writes both files and then reads batches only from the training split.

Each `.npy` file stores a one-dimensional NumPy array of `np.int64` IDs. `open_memmap()` lets preprocessing fill the files in chunks. When `iter_batches()` opens a file with `mmap_mode="r"`, the operating system loads file pages as needed, and the code copies the current batch into CPU tensors. The whole array can stay on disk. Reusing the files across runs requires the same vocabulary. `main.py` overwrites both `.npy` files on every run and keeps the vocabulary in memory. Importing it also triggers the pipeline because it has no `__main__` guard.

### X, Y, stride, and batches

Take the text `ABCDEF`, a sequence length of 3, a stride of 2, and a batch size of 2. The table shows characters for readability. The code uses their integer IDs.

| Start index | X (input) | Y (target) |
| --- | --- | --- |
| 0 | A B C | B C D |
| 2 | C D E | D E F |

Sequence length gives each row three columns. Stride moves the next row's start two places forward in the text. Batch size groups up to two rows into one batch. In each column, Y is the character immediately after X in the source text. An example with three columns therefore needs four source characters.

The repository defaults are `SEQUENCE_LENGTH = 128`, `SEQUENCE_STRIDE = 128`, and `BATCH_SIZE = 64`. X and Y both have shape `[B, T]`, where B is the number of sequences (up to 64) and T is the number of positions per sequence (128). `embed(X)` returns `[B, T, C]`, where C is `EMBEDDING_DIM = 32`, or 32 values per position. A full batch goes from `[64, 128]` to `[64, 128, 32]`. The last batch can have fewer rows.

### Two lookups, one sum

`Model.__init__()` creates `token_embedding_layer` with one row per token ID and `position_embedding_layers` with one row per position (128 by default). The token ID selects a row in the first table. The position within the sequence selects a row in the second. Positions start at 0 in each sequence.

In a two-value example, token ID 0 can select the character vector `[1.0, 2.0]` and position 1 can select the position vector `[0.5, -1.0]`. `embed()` adds them elementwise to get `[1.5, 1.0]`. The ID is an integer index. The two table rows hold trainable weights. The sum is the computed result for that character at that position.

Once training exists, a prediction layer will produce logits for the next token, and a loss such as cross-entropy will measure prediction error against Y. Backpropagation computes how each weight used in the prediction affects the loss. Because `embed()` adds the vectors, the gradient from the sum flows back to both table rows. With basic gradient descent, the optimizer subtracts the gradient multiplied by the learning rate. A positive gradient decreases the weight because a small increase would raise the loss. A negative gradient increases the weight. Today, `main.py` computes embeddings only. It leaves Y unused and performs no weight updates.

## 3. Where I left off and what to do next

- **Implemented** are the character vocabulary, preprocessing, X/Y batching, and the sum of token and position embeddings.
- **Stubs** include `Model.self_attention()`, which creates local Q/K/V layers from 32 features to `HEAD_DIM = 16` without applying them, and `Model.train()`, which contains `pass`. The plan for text generation lives in [generate.py](src/generate.py).
- **Still to build** are the attention computation, a prediction layer that outputs vocabulary logits, the loss, an optimizer, training and validation loops, and text generation. `Model` is a plain Python class, so its parameters are not yet automatically registered through `torch.nn.Module`.

Self-attention projects the same embedding into **Q** (query, what a position is looking for), **K** (key, what each position can match), and **V** (value, what each position contributes). Comparing each query with each key produces scores. The causal mask blocks future positions before softmax, so a position can take a weighted sum only of its own value and earlier values. The first step is to store the projection layers on the model and apply them to a batch. [GitHub issue #5 on self-attention](https://github.com/jungwonenjoyericl/small-language-model/issues/5)

### First test when picking this back up

Run this from the repository root with the dependencies installed. The same token ID at two positions should use the same token vector and produce different sums when the position vectors differ.

```bash
PYTHONPATH=src python - <<'PY'
import torch
from model import Model

model = Model(vocab_size=1, sequence_length=2, embedding_dim=2)
with torch.no_grad():
    model.token_embedding_layer.weight.copy_(torch.tensor([[1.0, 2.0]]))
    model.position_embedding_layers.weight.copy_(torch.tensor([[0.0, 0.0], [0.5, -1.0]]))

result = model.embed(torch.tensor([[0, 0]]))
assert result.shape == (1, 2, 2)
torch.testing.assert_close(result, torch.tensor([[[1.0, 2.0], [1.5, 1.0]]]))
PY
```
