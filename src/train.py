"""Legacy in-memory preparation prototype; the training loop is not implemented.

Importing this module currently executes the prototype's file-reading code.
"""

# TODO: Replace the old tokenizer constructor and input path with the vocabulary
# and saved splits prepared by main.py. The current prototype runs on import.
import torch
from tokenizer import Tokenizer


# This prototype holds the full text and token tensor in RAM. Data_Loader provides
# incremental preprocessing and batch iteration for larger datasets.
text = open("../data/input.txt", encoding="utf-8").read()
unique_chars = sorted(set(text))

Tokenizer = Tokenizer(text)
data = torch.tensor(Tokenizer.encode(text), dtype=torch.long)
print(data)
print(Tokenizer.decode(data.tolist()))

# Reserve the trailing portion for validation rather than weight updates.
n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]

class Train:
    """Placeholder for training orchestration; no optimization is implemented."""

    # TODO: Consume batches, calculate next-token loss, backpropagate, and update
    # parameters. Validation evaluates predictions without updating parameters.
    def __init__(self) -> None:
        pass

