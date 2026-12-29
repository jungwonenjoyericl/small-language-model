"""Character-level embeddings and an unfinished self-attention prototype."""

from collections.abc import Iterator
import torch
import math

from config import EMBEDDING_DIM, SEQUENCE_LENGTH, N_HEADS, BATCH_SIZE

class Model(torch.nn.Module):
    """Combine token and position embeddings and score one attention head.

    self_attention masks future keys and normalizes scaled scores into weights.
    Combining values, predicting tokens, and training are still pending.
    """

    def __init__(self, vocab_size : int,
                 sequence_length : int = SEQUENCE_LENGTH,
                 embedding_dim : int = EMBEDDING_DIM,
                 n_heads : int = N_HEADS,
                 batch_size : int = BATCH_SIZE,
                 ):
        """Create the embedding tables, causal mask, and projections for one head.

        Args:
            vocab_size: Number of distinct tokens, with IDs from 0 to vocab_size - 1.
            sequence_length: Position-table capacity. Input sequences must not
                exceed this length; positions range from 0 to sequence_length - 1.
            embedding_dim: Shared vector width for token and position embeddings.
            n_heads: Number of heads used to calculate the width of one head.
            batch_size: Reserved for batching. The input determines the actual
                batch size, so the final batch can be smaller.
        """
        super().__init__()
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.head_dim = embedding_dim // n_heads

        # Register the fixed mask once so it moves with the model and appears
        # in state_dict() without becoming a trainable parameter.
        self.register_buffer("causal_mask", self.create_causal_mask())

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
        """Compute causal attention weights for one head.

        Args:
            X: Token and position embeddings [batch_size, input_length, embedding_dim].

        Returns:
            None. The weights stay local until the weighted sum is implemented.
        """
        query, key, value = self.generate_qkv(X)

        # Each query gets one score per key in the same sequence.
        scaled_attention_scores : torch.Tensor = self.compute_scaled_attention_scores(query, key)

        # Mask before softmax so future keys contribute zero to the row sum.
        masked_attention_scores : torch.Tensor = self.apply_causal_mask(scaled_attention_scores)

        attention_weights : torch.Tensor = self.softmax(masked_attention_scores)

        # TODO: Use the weights to combine the value vectors for each query.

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

    def compute_scaled_attention_scores(self, Q : torch.Tensor, K : torch.Tensor) -> torch.Tensor:
        """Compute scaled attention scores between positions in each sequence.

        Args:
            Q: Queries [batch_size, input_length, head_dim].
            K: Keys [batch_size, input_length, head_dim].

        Returns:
            Scaled attention scores [batch_size, input_length, input_length].
        """

        # K.mT swaps the position and feature axes for each sequence.
        # Entry [b, i, j] pairs query i with key j in batch row b.
        key_transpose : torch.Tensor = K.mT
        attention_scores : torch.Tensor = Q @ key_transpose

        # Dot products tend to grow with head width. Scaling by 1 / sqrt(head_dim)
        # helps keep softmax from concentrating too much weight on one key.
        scaled_factor : float = 1 / math.sqrt(self.head_dim)
        scaled_attention_scores : torch.Tensor = attention_scores * scaled_factor

        return scaled_attention_scores

    def create_causal_mask(self) -> torch.Tensor:
        """Create a mask to prevent attention to future positions.

        Returns:
            A boolean tensor [sequence_length, sequence_length] where True
            indicates that the query position can attend to the key position.
            The upper triangle is False, so each position can only attend to
            itself and earlier positions.
        """

        mask : torch.Tensor = torch.ones(self.sequence_length, self.sequence_length, dtype=torch.bool)
        # Keep the diagonal so each position can attend to itself.
        mask : torch.Tensor = torch.tril(input=mask)

        return mask

    def apply_causal_mask(self, attention_scores : torch.Tensor) -> torch.Tensor:
        """Block future keys before normalizing the scores with softmax.

        Args:
            attention_scores: Scores [batch_size, input_length, input_length].

        Returns:
            Masked scores [batch_size, input_length, input_length] where
            each key later than the query has score -inf.
        """

        # Shorter inputs use the top-left part of the stored mask. The same
        # [T, T] slice broadcasts across all sequences in the batch.
        T = attention_scores.shape[-1]
        mask : torch.Tensor = self.causal_mask[:T, :T]

        # masked_fill replaces True entries, so invert the allowed positions.
        # After softmax, each blocked key will have zero weight.
        mask : torch.Tensor = ~mask
        masked_attention_scores : torch.Tensor = attention_scores.masked_fill(mask=mask, value=float('-inf'))

        return masked_attention_scores

    def softmax(self, scores : torch.Tensor) -> torch.Tensor:
        """Normalize scores over keys for each query in every sequence.

        Args:
            scores: Floating-point tensor [batch_size, input_length, input_length].
                Each row needs at least one finite score. The causal mask keeps
                the diagonal so each query can always attend to itself.

        Returns:
            Normalized weights [batch_size, input_length, input_length] where
            each query's weights sum to one across all keys.
        """

        normalized_sequences : list[torch.Tensor] = []

        # Softmax is applied along the last axis (keys) for every query.
        for sequence in scores:
            normalized_queries : list[torch.Tensor] = []

            for query in sequence:
                # Each row holds one query's scores across all keys. Subtracting
                # its maximum preserves the ratios and keeps exp at most 1.
                max_score : torch.Tensor = torch.max(query)
                sum_exp_scores : torch.Tensor = torch.sum(torch.exp(query - max_score))

                # Divide the whole row by its sum of exponentials. Masked keys
                # have score -inf, so their weights are exactly zero.
                exp_score : torch.Tensor = torch.exp(query - max_score)
                normalized_score : torch.Tensor = exp_score / sum_exp_scores

                # Save a new row. Writing into the view returned by iteration
                # would interfere with autograd.
                normalized_queries.append(normalized_score)

            # Stack rows to restore [input_length, input_length] for one sequence.
            normalized_queries : torch.Tensor = torch.stack(normalized_queries)
            normalized_sequences.append(normalized_queries)

        # Restore the batch axis while keeping each row connected to autograd.
        normalized_sequences : torch.Tensor = torch.stack(normalized_sequences)
        return normalized_sequences
