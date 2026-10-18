
"""Map individual characters to stable IDs within a finalized vocabulary."""

class Tokenizer:
    """Build a character vocabulary and convert between text and integer IDs.

    Collect all chunks before calling build_vocab, then keep the mapping fixed
    when encoding data or using a trained model. Saved token data must be paired
    with the vocabulary that produced it. No unknown-token fallback is provided.
    """

    def __init__(self):
        """Initialize empty character storage; ID mappings are built separately."""
        self.unique_characters : set[str] = set()

    def collect_characters(self, text : str) -> None:
        """Merge a text chunk's characters into a deduplicated set.

        Whitespace is included. This updates character storage only; call
        build_vocab after the last chunk to sort characters and assign IDs.
        """
        self.unique_characters.update(text)

    def build_vocab(self) -> None: 
        """Assign IDs from zero in character order and create the inverse map.

        Call after collecting all source chunks. Rebuilding after adding new
        characters can change existing IDs and invalidate saved data or models.
        """
        sorted_unique_chars = sorted(self.unique_characters)

        self.stoi : dict[str , int] = {char: i for i, char in enumerate(sorted_unique_chars)} # string to token ID
        self.itos : dict[int , str] = {i: char for i, char in enumerate(sorted_unique_chars)} # Token ID to string

    def encode(self, text : str) -> list[int]:
        """Return one token ID per character, preserving order and whitespace.

        Requires a vocabulary created by build_vocab.

        Raises:
            KeyError: The text contains a character outside the vocabulary.
        """
        encoded_text : list[int] = [self.stoi[char] for char in text]
        return encoded_text

    def decode(self, token_ids : list[int]) -> str:
        """Reconstruct text from IDs using the finalized vocabulary.

        No separators are inserted between characters.

        Raises:
            KeyError: An ID is absent from the vocabulary.
        """
        decoded_text : str = "".join([self.itos[id] for id in token_ids])
        return decoded_text




if __name__ == "__main__":
    # Legacy manual example; its constructor call predates vocabulary collection.

    text = open("../data/input.txt", encoding="utf-8").read()

    unique_chars = sorted(set(text))

    tk = Tokenizer(text)
    print(tk.encode("hello"))
