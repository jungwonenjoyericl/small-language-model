
"""Prepare the selected text dataset without starting model training.

Run from the project root. This script collects a vocabulary, counts characters,
and overwrites the selected dataset's encoded splits. These operations also run
on import because there is currently no main guard.
"""
from tokenizer import Tokenizer
from data_loader import Data_Loader
from model import Model

tokenizer = Tokenizer()
data_pipeline = Data_Loader()

#file_path = "data/raw/TinyStories.txt"
# The final assignment selects the smaller development dataset.
file_path = "data/raw/TinyShakespeare.txt"
total_characters : int = 0

# Pass 1: discover characters and count them without retaining the entire text.
# TODO: Persist the vocabulary with the processed data and reuse both when the
# source and settings are unchanged. Rebuilding can assign different token IDs.
for chunk in data_pipeline.read_chunks(file_path): 
    tokenizer.collect_characters(chunk)
    total_characters += len(chunk)

# Freeze the vocabulary before encoding any chunks.
tokenizer.build_vocab()

# Pass 2: encode and save separate splits. This currently replaces the selected
# dataset's output files on every run; batch iterators consume them later.
train_path, val_path = data_pipeline.preprocess(file_path, total_characters, tokenizer) 

vocab_size : int = len(tokenizer.unique_characters)

model = Model(vocab_size=vocab_size)

for input_batch, target_batch in data_pipeline.iter_batches(train_path):
    model.embed(input_batch)
    