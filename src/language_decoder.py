"""Language model beam search and word dictionary decoder.
OWNER: Member 2
"""

from typing import List
import numpy as np


class LanguageDecoder:
    """Uses character n-grams and dictionary lookup to correct sequence predictions."""

    def __init__(self, vocabulary: List[str] = None):
        # Default common words vocabulary or KenLM model
        self.vocab = set(vocabulary or [
            "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
            "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
            "this", "but", "his", "by", "from", "they", "we", "say", "her",
            "she", "or", "an", "will", "my", "one", "all", "would", "there",
            "their", "what", "so", "up", "out", "if", "about", "who", "get",
            "which", "go", "me", "when", "make", "can", "like", "time", "no",
            "just", "him", "know", "take", "people", "into", "year", "your",
            "good", "some", "could", "them", "see", "other", "than", "then",
            "now", "look", "only", "come", "its", "over", "think", "also",
            "back", "after", "use", "two", "how", "our", "work", "first",
            "well", "way", "even", "new", "want", "because", "any", "these",
            "give", "day", "most", "us", "password", "secret", "hackathon"
        ])

    def decode_word(self, char_probs_list: List[np.ndarray], classes: List[str], beam_width: int = 5) -> str:
        """Decode a sequence of keystroke probability distributions into a word.
        
        Args:
            char_probs_list: List of 1D probability arrays for each letter in the word.
            classes: List of character strings matching probability indices.
            beam_width: Number of beam search hypotheses to maintain.
            
        Returns:
            Best decoded word string.
        """
        if not char_probs_list:
            return ""

        # Simple greedy decode as baseline
        greedy_chars = [
            " " if classes[int(np.argmax(p))] == "space" else classes[int(np.argmax(p))]
            for p in char_probs_list
        ]
        greedy_word = "".join(greedy_chars).strip()

        # Check if greedy word is in dictionary
        if greedy_word in self.vocab:
            return greedy_word

        # Member 2 will expand this into a full Beam Search over the vocabulary
        # or KenLM n-gram language model scoring.
        return greedy_word
