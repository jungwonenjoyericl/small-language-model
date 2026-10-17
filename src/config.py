"""Default preprocessing, tokenization, and model settings.

Constants
---------
CHUNK_SIZE : int
    Number of text characters read at a time during preprocessing.

TRAIN_RATIO : float
    Fraction of the available text used for the training dataset.
    The remaining fraction is used for validation.

SEQUENCE_STRIDE : int
    Number of tokens between the starting positions of consecutive
    training sequences.

TOKEN_STORAGE_DTYPE : numpy.dtype
    NumPy integer type used when storing token IDs.

BATCH_SIZE : int
    Number of training examples processed in each batch.

SEQUENCE_LENGTH : int
    Number of input tokens contained in each training example.

EMBEDDING_DIM : int
    Number of dimensions in the learned embedding vector for each token.
"""

import numpy as np

CHUNK_SIZE : int = 10_000
TRAIN_RATIO : float = 0.9
SEQUENCE_STRIDE : int = 128

TOKEN_STORAGE_DTYPE = np.int64

BATCH_SIZE : int = 64
SEQUENCE_LENGTH : int = 128
EMBEDDING_DIM : int = 32

