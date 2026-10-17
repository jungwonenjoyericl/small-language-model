"""Prototype embedding component for a character-level language model."""

from collections.abc import Iterator
import torch

from config import EMBEDDING_DIM

class Model():
    """Own the token embedding table and expose an explicit lookup prototype.

    Prediction layers and training are not implemented yet. This class does not
    currently inherit from torch.nn.Module, so it does not provide standard
    model-level parameter registration, device transfer, or state_dict methods.
    """

    def __init__(self, vocab_size : int, embedding_dim : int = EMBEDDING_DIM):        
        """Create randomly initialized, trainable embedding weights.

        Args:
            vocab_size: Number of distinct tokens, with IDs from 0 to vocab_size - 1.
            embedding_dim: Number of floating-point values representing each token.
        """
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size

        # Each token ID selects a row in [vocab_size, embedding_dim]. Create the
        # layer once so repeated lookups reuse the same trainable weights.
        self.embedding_layer : torch.nn.Embedding = torch.nn.Embedding(
            num_embeddings=self.vocab_size, 
            embedding_dim=self.embedding_dim,
            )

    def embed(self, input_token_ids : torch.Tensor) -> torch.Tensor:
        """Look up token vectors for a batch using explicit loops.

        Args:
            input_token_ids: Nonempty integer tensor shaped
                [batch_size, sequence_length], containing valid vocabulary IDs.

        Returns:
            Intended output: a floating-point tensor shaped
            [batch_size, sequence_length, embedding_dim].
        """

        # Build separate output tensors: integer input slots cannot hold vectors.
        embedded_rows = []

        for row in input_token_ids:
            vectors = []

            for token_id in row:
                vector = self.embedding_layer(token_id)
                vectors.append(vector)

            # Stack vectors into [sequence_length, embedding_dim], preserving
            # the autograd connections required to train the embedding weights.
            embedded_rows.append(torch.stack(vectors))

        # Add the batch dimension. A direct layer(input_token_ids) call performs
        # these lookups for the whole batch more efficiently than Python loops.
        return torch.stack(embedded_rows)
        # non-manual/effective solution: return self.embedding_layer(input_token_ids)

    #input : train method (linear regression, etc)
    def train(self):
        """Placeholder; no loss calculation or weight updates are performed.

        If Model later inherits from torch.nn.Module, preserve its train(mode)
        method for switching training/evaluation behavior and keep the actual
        optimization loop separate.
        """
        pass
