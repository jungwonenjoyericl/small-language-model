"""Character-level embeddings and an unfinished self-attention prototype."""

from collections.abc import Iterator
import torch

from config import EMBEDDING_DIM, SEQUENCE_LENGTH, N_HEADS, BATCH_SIZE

class Model():
    """Combine learned token and position vectors, with attention under construction.

    self_attention computes raw query-key scores for one attention head.
    Prediction layers and training are not implemented yet. This class does not
    currently inherit from torch.nn.Module, so it does not provide standard
    model-level parameter registration, device transfer, or state_dict methods.
    """

    def __init__(self, vocab_size : int,
                 sequence_length : int = SEQUENCE_LENGTH,
                 embedding_dim : int = EMBEDDING_DIM,
                 n_heads : int = N_HEADS,
                 batch_size : int = BATCH_SIZE,
                 ):
        """Create embedding tables and the projections for one attention head.

        Args:
            vocab_size: Number of distinct tokens, with IDs from 0 to vocab_size - 1.
            sequence_length: Position-table capacity. Input sequences must not
                exceed this length; positions range from 0 to sequence_length - 1.
            embedding_dim: Shared vector width for token and position embeddings.
            n_heads: Number of heads used to calculate the width of one head.
            batch_size: Reserved for batching. The input determines the actual
                batch size, so the final batch can be smaller.
        """
        self.embedding_dim = embedding_dim
        self.head_dim = embedding_dim // n_heads

        # Each token ID selects a row in [vocab_size, embedding_dim]. Create the
        # layer once so repeated lookups reuse the same trainable weights.
        self.token_embedding_layer : torch.nn.Embedding = torch.nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            )

        # Positions have their own learned table [sequence_length, embedding_dim].
        # They describe offsets within a sequence, not locations in the source file.
        self.position_embedding_layers = torch.nn.Embedding(
            num_embeddings=sequence_length,
            embedding_dim=embedding_dim,
        )

        # Create each projection once so all batches reuse its learned weights.
        # Each layer maps embedding_dim features to head_dim features, with
        # separate weights for queries, keys, and values.
        # TODO: Experiment with adding a bias to each projection.
        self.query = torch.nn.Linear(
            in_features=embedding_dim,
            out_features=self.head_dim,
            bias=False,
        )

        self.key = torch.nn.Linear(
            in_features=embedding_dim,
            out_features=self.head_dim,
            bias=False,
        )

        self.value = torch.nn.Linear(
            in_features=embedding_dim,
            out_features=self.head_dim,
            bias=False,
        )

    def embed_tokens(self, token_id : torch.Tensor) -> torch.Tensor:
        """Look up token identity vectors without adding positional information.

        Args:
            token_id: Integer tensor containing valid vocabulary IDs, on the
                embedding layer's device. The caller currently supplies a scalar.

        Returns:
            Floating-point embeddings with shape [*token_id.shape, embedding_dim].
            A scalar ID produces one vector of shape [embedding_dim].
        """

        token_vector = self.token_embedding_layer(token_id)
        return token_vector

    def embed_positions(self, position : int) -> torch.Tensor:
        """Return the learned vector for one sequence-relative position.

        Args:
            position: Zero-based offset within the position table's capacity.

        Returns:
            A vector of shape [embedding_dim], connected to the table's weights
            for gradient computation. No new random values are created here.
        """
        position_vector = self.position_embedding_layers.weight[position]
        return position_vector

    def embed(self, input_token_ids : torch.Tensor) -> torch.Tensor:
        """Add token and learned position vectors for every token in a batch.

        Args:
            input_token_ids: Nonempty integer tensor [batch_size, input_length]
                with valid vocabulary IDs, on the embedding layers' device.
                input_length must not exceed the position-table capacity.

        Returns:
            A floating-point tensor [batch_size, input_length, embedding_dim].
            Input IDs are unchanged. Positions restart at zero for every row;
            repeated tokens at different positions can have different outputs.

        The explicit loops illustrate lookup and addition. This method does not
        mix information between tokens, predict the next token, or update weights.
        """

        embedded_rows = []
        embedded_positions = []

        # Look up each position once per call and reuse it across batch rows.
        # The actual input length may be smaller than the constructor's capacity.
        sequence_length : int = input_token_ids.shape[1]
        for pos in range(sequence_length):
            position_vector : torch.Tensor = self.embed_positions(pos)
            embedded_positions.append(position_vector)

        # Shape: [input_length, embedding_dim]. Stacking preserves autograd.
        embedded_positions = torch.stack(embedded_positions)

        for i in range(len(input_token_ids)):
            sequence : torch.Tensor = input_token_ids[i]
            vectors = []

            for pos in range(len(sequence)):
                token_id : torch.Tensor = sequence[pos]
                token_vector : torch.Tensor = self.embed_tokens(token_id)
                position_vector : torch.Tensor = embedded_positions[pos]
                # Elementwise addition combines identity and position. Both inputs
                # have shape [embedding_dim], so the vector width stays unchanged.
                vector : torch.Tensor = token_vector + position_vector
                vectors.append(vector)

            # Assemble one sequence while preserving gradients to both tables.
            embedded_rows.append(torch.stack(vectors))

        # Add the batch dimension: [batch_size, input_length, embedding_dim].
        return torch.stack(embedded_rows)

    def self_attention(self, X : torch.Tensor) -> None:
        """Compute raw attention scores between positions in each sequence.

        Args:
            X: Token and position embeddings [batch_size, input_length, embedding_dim].

        Returns:
            None. Scores stay local until the weighted sum of values is implemented.
        """
        query, key, value = self.generate_qkv(X)

        # mT transposes each key matrix separately, preserving the batch axis.
        # Shape: [batch_size, input_length, head_dim] -> [batch_size, head_dim, input_length].
        key_transpose : torch.Tensor = key.mT

        # Shape: [batch_size, input_length, input_length]. Entry [b, i, j] is
        # the dot product of query i and key j in sequence b.
        attention_scores : torch.Tensor = query @ key_transpose

        # TODO: Divide scores by sqrt(head_dim), mask future positions, apply
        # softmax over key positions, and use the weights to combine values.

        # TODO: Compute scores for all heads in parallel. For now, the three
        # projections above produce queries, keys, and values for one head.

    def generate_qkv(self, X : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project the same input embeddings into queries, keys, and values.

        Args:
            X: Floating-point embeddings [batch_size, input_length, embedding_dim].

        Returns:
            Three tensors (Q, K, V), each [batch_size, input_length, head_dim].
            Queries and keys determine how strongly positions match. Values
            carry the information each position can contribute.
        """
        # Linear stores weights as [head_dim, embedding_dim]. With no bias,
        # self.query(X) computes X @ self.query.weight.T for every position.
        Q = self.query(X)
        K = self.key(X)
        V = self.value(X)
        return Q, K, V

    # Reserved for future training work; no optimization is implemented yet.
    def train(self):
        """Placeholder; no loss calculation or weight updates are performed.

        If Model later inherits from torch.nn.Module, preserve its train(mode)
        method for switching training/evaluation behavior and keep the actual
        optimization loop separate.
        """
        pass
