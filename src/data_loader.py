"""Prepare token files and CPU batches for character-level next-token prediction."""
from collections.abc import Iterator
from tokenizer import Tokenizer
import torch
import numpy as np
from pathlib import Path

from config import CHUNK_SIZE, TRAIN_RATIO, SEQUENCE_LENGTH, BATCH_SIZE, TOKEN_STORAGE_DTYPE, SEQUENCE_STRIDE

class Data_Loader:
    """Read raw text, save encoded splits, and iterate over next-token batches.

    File chunk size controls text I/O independently of the model's sequence
    length and batch size. Training and validation use separate saved files.
    """

    def read_chunks(self, file_path : str, chunk_size : int = CHUNK_SIZE) -> Iterator[str]:
        """Yield consecutive chunks from a UTF-8 text file.

        Args:
            file_path: Path to the raw text file.
            chunk_size: Maximum characters per read; use a positive integer.

        Yields:
            Text chunks in source order. The final chunk may be shorter.
            An empty file yields nothing.
        """
        # Text-mode read sizes count characters, not bytes. Newlines are normalized
        # consistently in both vocabulary collection and preprocessing.
        with open(file_path, encoding="utf-8") as file:
            while chunk := file.read(chunk_size):
                yield chunk

    def token_ids_to_tensor(self, token_ids : list[list[int]]) -> torch.Tensor:
        """Convert equal-length token-ID rows into a CPU torch.long tensor.

        Args:
            token_ids: A nonempty collection of equally sized integer sequences.

        Returns:
            A tensor of shape [rows, sequence_length], suitable for embedding
            lookups or class-index targets for cross-entropy loss.
        """
        data : torch.Tensor = torch.tensor(token_ids, dtype=torch.long)
        return data 

    def preprocess(self, file_path : str, total_characters : int, tokenizer : Tokenizer, chunk_size : int = CHUNK_SIZE, train_ratio : float = TRAIN_RATIO) -> tuple[Path, Path]:
        """Encode raw text into separate training and validation .npy files.

        Args:
            file_path: Source under data/raw; data/processed must already exist.
            total_characters: Character count from read_chunks, not file size in bytes.
            tokenizer: Character tokenizer with a finalized vocabulary covering
                the entire source. Keep it unchanged throughout preprocessing.
            chunk_size: Positive number of characters to read at a time.
            train_ratio: Fraction of characters reserved for training, between
                zero and one. Both resulting splits must contain at least one ID.

        Returns:
            Training and validation pathlib.Path objects, in that order. Each
            file stores a one-dimensional array in original text order using
            TOKEN_STORAGE_DTYPE from config.

        Raises:
            ValueError: A split is empty or the written counts do not match the
                expected lengths. A source longer than expected can also cause
                an array-assignment error before the final count check.
            KeyError: A character is absent from the tokenizer's vocabulary.

        Existing outputs for this source are overwritten. The split is by
        character position, so it can fall inside a story. The source must stay
        unchanged since the counting pass; a failed run may leave partial files.
        """

        # total_characters is a character count from the first pass, not a byte count.
        # One character produces one ID; both counts below are split lengths.
        train_count : int = int(total_characters * train_ratio)
        val_count : int = total_characters - train_count

        if train_count <= 0 or val_count <= 0:
            raise ValueError("Both splits must contain data.")

        # Expect data/raw/<name>.txt and an existing sibling processed directory.
        # The returned paths identify each split independently.
        source : Path = Path(file_path)
        train_path = source.parent.parent / "processed" / f"{source.stem}_train.npy"
        val_path = source.parent.parent / "processed" / f"{source.stem}_val.npy"

        # Allocate .npy arrays on disk and fill slices without assembling the full
        # dataset in RAM. TOKEN_STORAGE_DTYPE determines bytes per ID;
        # w+ replaces prior output files.
        train_ids = np.lib.format.open_memmap(
            train_path, mode="w+", dtype=TOKEN_STORAGE_DTYPE, shape=(train_count,)
        )

        val_ids = np.lib.format.open_memmap(
            val_path, mode="w+", dtype=TOKEN_STORAGE_DTYPE, shape=(val_count,)
        )


        # Each split has its own write cursor. The caller has already finalized
        # the vocabulary before this encoding pass begins.
        train_pos : int = 0
        val_pos : int = 0
        for chunk in self.read_chunks(file_path, chunk_size):

            token_ids : list[int] = tokenizer.encode(chunk)

            # A chunk can cross the split boundary. Once training is full, all
            # subsequent IDs go to validation. This splits by character position,
            # not by story/document boundaries.
            remaining_train : int = train_count - train_pos
            train_data = min(len(token_ids), remaining_train)

            train_part = token_ids[:train_data]
            val_part = token_ids[train_data:]

            train_end = train_pos + len(train_part)
            train_ids[train_pos:train_end] = train_part
            train_pos = train_end

            val_end = val_pos + len(val_part)
            val_ids[val_pos:val_end] = val_part
            val_pos = val_end

        # Detect count mismatches between passes; source and vocabulary must stay
        # unchanged. Equal lengths alone do not verify identical source content.
        if train_pos != train_count or val_pos != val_count:
            raise ValueError("The text length differs from the first pass.")

        # Write pending mapped-array changes to disk before returning the paths.
        train_ids.flush()
        val_ids.flush()

        return train_path, val_path


    def iter_batches(self, file_path : str, sequence_length : int = SEQUENCE_LENGTH, batch_size : int = BATCH_SIZE) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield next-token examples at a configured stride from one saved split.

        Args:
            file_path: Path to a one-dimensional integer .npy array of token IDs.
            sequence_length: Positive number of input tokens per example.
            batch_size: Positive maximum number of examples per yielded batch.

        Yields:
            (inputs, targets) CPU torch.long tensors, each shaped
            [rows, sequence_length]. Targets are shifted one token ahead.
            The final batch may be smaller than batch_size. A file with fewer
            than sequence_length + 1 tokens yields nothing.

        Raises:
            ValueError: sequence_length or batch_size is not positive.

        Starts advance by SEQUENCE_STRIDE tokens in source order without
        shuffling. This config value must be positive; it is not validated here.
        Inputs overlap only when the stride is smaller than sequence_length.
        Targets always shift one token ahead, independently of stride. The file
        is memory-mapped, while each batch is copied into new tensors.
        """

        # Positive sizes ensure nonempty sequences and forward progress.
        if sequence_length <= 0 or batch_size <= 0:
            raise ValueError("Sequence length and batch size must be positive")

        # Map one saved split; the OS manages file pages. Only the current batch
        # is copied into Python lists and then into tensors.
        token_ids = np.load(file_path, mmap_mode="r")
        current_index = 0

        while current_index + sequence_length < len(token_ids):
            input_rows = []
            output_rows = []

            for _ in range(batch_size):
                # Every row needs sequence_length + 1 IDs to form both tensors.
                # Recheck here because the cursor advances within the batch.
                if current_index + sequence_length >= len(token_ids):
                    break

                input_sequence : list[int] = token_ids[current_index : current_index + sequence_length].tolist()
                
                # At each input position, the target is the following token ID.
                target_index = current_index + 1
                target_sequence : list[int] = token_ids[target_index : target_index + sequence_length].tolist()
                
                input_rows.append(input_sequence)
                output_rows.append(target_sequence)

                # Advance the next sequence start independently of the +1 target
                # offset. Larger strides produce fewer examples per file pass.
                current_index += SEQUENCE_STRIDE

            inputs = self.token_ids_to_tensor(input_rows)
            targets = self.token_ids_to_tensor(output_rows)

            # Shape: [rows, sequence_length] for both tensors. The last batch may
            # have fewer rows than batch_size. Embedding belongs to the model.
            yield inputs, targets



if __name__ == "__main__":
    # Legacy manual example; the constructor and helper calls need updating.

    txt_dir = "../data/input.txt"
    text = open(txt_dir, encoding="utf-8").read()

    tk = Tokenizer(text)

    dl = Data_Loader()
    print(dl.text_to_tensor("hello", tk))
