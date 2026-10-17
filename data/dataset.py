"""Download the full TinyStories training split into a UTF-8 text file.

Run from the project root with data/raw already present. Executing or importing
this module starts the download and overwrites data/raw/TinyStories.txt.
"""
from datasets import load_dataset

# Streaming fetches records as consumed; it does not limit the total number of
# stories. The loop below consumes the entire training split.
dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train",
    streaming=True,
)


# Write plain UTF-8 text. Mode w replaces an existing file rather than resuming it.
with open("data/raw/TinyStories.txt", "w", encoding="utf-8") as f:
    for row in dataset:
        f.write(row["text"])
        # Separate stories with blank lines, without a dedicated boundary token.
        f.write("\n\n")
