"""Character-level embeddings and an unfinished self-attention prototype."""

from collections.abc import Iterator
import torch

from config import EMBEDDING_DIM, SEQUENCE_LENGTH, HEAD_DIM

class Model():
    """Combine learned token and position vectors, with attention under construction.

    self_attention currently creates projection layers but performs no attention.
    Prediction layers and training are not implemented yet. This class does not
    currently inherit from torch.nn.Module, so it does not provide standard
    model-level parameter registration, device transfer, or state_dict methods.
    """

    def __init__(self, vocab_size : int,
                 sequence_length : int = SEQUENCE_LENGTH,
                 embedding_dim : int = EMBEDDING_DIM,
                 head_dim : int = HEAD_DIM,
                 ):
        """Create embedding tables and store dimensions for attention projections.

        Args:
            vocab_size: Number of distinct tokens, with IDs from 0 to vocab_size - 1.
            sequence_length: Position-table capacity. Input sequences must not
                exceed this length; positions range from 0 to sequence_length - 1.
            embedding_dim: Shared vector width for token and position embeddings.
            head_dim: Positive output width of each key, query, and value
                projection in the attention prototype; not a number of heads.
        """
        self.embedding_dim = embedding_dim
        self.head_dim = head_dim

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

    def self_attention(self):
        """Create local key, query, and value projection layers as a placeholder.

        Each layer maps embedding_dim features to head_dim features without a
        bias. Applied to embeddings [batch_size, input_length, embedding_dim],
        it would produce [batch_size, input_length, head_dim].

        Returns:
            None. No input is accepted, projections are not applied, and no
            attention scores or weighted values are computed yet.

        These layers are initialized anew on every call and are not retained on
        the model. main.py currently calls embed only, not this method.
        """
        # TODO: Create and retain these layers during model initialization so
        # repeated attention calls reuse the same trainable projection weights.
        # These variables are layers, not the projected key/query/value tensors.
        key = torch.nn.Linear(self.embedding_dim, self.head_dim, bias=False)
        query = torch.nn.Linear(self.embedding_dim, self.head_dim, bias=False)
        value = torch.nn.Linear(self.embedding_dim, self.head_dim, bias=False)

        # TODO: Project embeddings, compute scaled query-key scores, apply a
        # causal mask, normalize over key positions, and combine value vectors.


    # Reserved for future training work; no optimization is implemented yet.
    def train(self):
        """Placeholder; no loss calculation or weight updates are performed.

        If Model later inherits from torch.nn.Module, preserve its train(mode)
        method for switching training/evaluation behavior and keep the actual
        optimization loop separate.
        """
        pass
