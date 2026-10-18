"""Default preprocessing, tokenization, and model settings.

Constants
---------
CHUNK_SIZE : int
    Positive maximum number of text characters per file read, not bytes or
    training examples. Larger chunks use more temporary preprocessing memory.

TRAIN_RATIO : float
    Fraction of source characters assigned to training, strictly between zero
    and one. The remainder is validation; both splits must contain data.

SEQUENCE_STRIDE : int
    Positive number of tokens between consecutive sequence starts in either
    split. Smaller than SEQUENCE_LENGTH gives overlapping inputs; equal gives
    adjacent inputs; larger leaves gaps between inputs. Targets always shift
    by one token regardless of stride. Larger strides produce fewer examples.

TOKEN_STORAGE_DTYPE : NumPy integer scalar type
    Storage type for token IDs in .npy files. It must represent every vocabulary
    ID. np.int64 uses eight bytes per ID; batch tensors use torch.long regardless
    of the storage type. Changing this setting requires regenerating token files.

BATCH_SIZE : int
    Positive maximum number of examples per batch. The final batch may be smaller.

SEQUENCE_LENGTH : int
    Positive number of input tokens per example. Forming inputs and targets
    requires one extra source token. Also the model's default position-table
    capacity; shorter sequences fit, but longer inputs exceed that table.

EMBEDDING_DIM : int
    Positive vector width shared by token and position embeddings. Matching
    widths allow their vectors to be added without changing the output shape.

HEAD_DIM : int
    Positive output width of each key, query, and value projection for the
    attention prototype. This is the number of features per head, not the number
    of heads. With Linear(EMBEDDING_DIM, HEAD_DIM), it can differ from the embedding
    width. Attention computation is not yet implemented or used by main.py.
"""

import numpy as np

CHUNK_SIZE : int = 10_000
TRAIN_RATIO : float = 0.9
SEQUENCE_STRIDE : int = 128

TOKEN_STORAGE_DTYPE = np.int64

BATCH_SIZE : int = 64
SEQUENCE_LENGTH : int = 128
EMBEDDING_DIM : int = 32
HEAD_DIM : int = 16

