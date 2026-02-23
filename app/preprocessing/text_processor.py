"""
Text Preprocessing Pipeline using spaCy.
Handles tokenization, normalization, and cleaning of noisy customer text
from call center transcriptions and chat inputs.
"""

import re
import hashlib
import spacy
from configs.logging_config import get_logger

logger = get_logger(__name__)


class TextProcessor:
    """
    spaCy-based text preprocessor for customer query normalization.

    Handles common telecom customer text patterns:
    - Transcription artifacts ("umm", "uh", "like")
    - Abbreviations ("dont", "cant", "im")
    - Excessive punctuation and whitespace
    - Account numbers and PII masking
    """

    # Common filler words from call transcriptions
    FILLER_WORDS = {"umm", "uh", "uhh", "um", "hmm", "hm", "like", "you know", "basically"}

    # Telecom-specific abbreviations
    ABBREVIATION_MAP = {
        "dont": "do not",
        "cant": "cannot",
        "wont": "will not",
        "im": "i am",
        "ive": "i have",
        "id": "i would",
        "ill": "i will",
        "isnt": "is not",
        "wasnt": "was not",
        "didnt": "did not",
        "doesnt": "does not",
        "havent": "have not",
        "hasnt": "has not",
        "wouldnt": "would not",
        "couldnt": "could not",
        "shouldnt": "should not",
        "wifi": "wi-fi",
        "mins": "minutes",
        "gb": "gigabytes",
        "mb": "megabytes",
    }

    def __init__(self, spacy_model="en_core_web_sm", max_length=256):
        """
        Initialize the text processor.

        Args:
            spacy_model: Name of spaCy model to load.
            max_length: Maximum character length for input text.
        """
        self.max_length = max_length

        try:
            self.nlp = spacy.load(spacy_model, disable=["ner", "parser"])
            logger.info(f"spaCy model '{spacy_model}' loaded successfully")
        except OSError:
            logger.warning(f"Model '{spacy_model}' not found, downloading...")
            spacy.cli.download(spacy_model)
            self.nlp = spacy.load(spacy_model, disable=["ner", "parser"])

    def preprocess(self, text):
        """
        Full preprocessing pipeline for customer query text.

        Pipeline steps:
        1. Lowercase and strip whitespace
        2. Remove account numbers and PII patterns
        3. Expand abbreviations
        4. Remove filler words
        5. Normalize punctuation and whitespace
        6. spaCy tokenization and lemmatization
        7. Truncate to max length

        Args:
            text: Raw customer query string.

        Returns:
            str: Cleaned, normalized text ready for model inference.
        """
        if not text or not isinstance(text, str):
            return ""

        # Step 1: Basic normalization
        text = text.lower().strip()

        # Step 2: Mask PII patterns (account numbers, phone numbers, SSN)
        text = self._mask_pii(text)

        # Step 3: Expand abbreviations
        text = self._expand_abbreviations(text)

        # Step 4: Remove filler words
        text = self._remove_fillers(text)

        # Step 5: Normalize punctuation and whitespace
        text = self._normalize_punctuation(text)

        # Step 6: spaCy tokenization and lemmatization
        text = self._spacy_process(text)

        # Step 7: Truncate
        text = text[: self.max_length]

        return text.strip()

    def get_cache_key(self, text):
        """
        Generate a deterministic cache key from normalized text.
        Uses the preprocessed (normalized) text so that semantically
        similar queries with different formatting hit the same cache entry.

        Args:
            text: Raw input text (will be preprocessed first).

        Returns:
            str: SHA-256 hash of the normalized text for Redis key.
        """
        normalized = self.preprocess(text)
        return f"intent:{hashlib.sha256(normalized.encode()).hexdigest()}"

    def _mask_pii(self, text):
        """Mask potential PII patterns in customer text."""
        # Phone numbers (various formats)
        text = re.sub(
            r"\b(\+?1?\s?)?(\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}\b",
            "[PHONE]",
            text,
        )
        # Account numbers (8-12 digit sequences)
        text = re.sub(r"\b\d{8,12}\b", "[ACCOUNT]", text)
        # Email addresses
        text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL]", text)
        return text

    def _expand_abbreviations(self, text):
        """Expand common abbreviations and contractions."""
        words = text.split()
        expanded = []
        for word in words:
            clean_word = word.strip(".,!?;:")
            if clean_word in self.ABBREVIATION_MAP:
                expanded.append(self.ABBREVIATION_MAP[clean_word])
            else:
                expanded.append(word)
        return " ".join(expanded)

    def _remove_fillers(self, text):
        """Remove transcription filler words."""
        words = text.split()
        filtered = [w for w in words if w.lower() not in self.FILLER_WORDS]
        return " ".join(filtered)

    def _normalize_punctuation(self, text):
        """Clean up excessive punctuation and whitespace."""
        # Replace multiple punctuation with single
        text = re.sub(r"[!]{2,}", "!", text)
        text = re.sub(r"[?]{2,}", "?", text)
        text = re.sub(r"[.]{2,}", ".", text)

        # Remove special characters except basic punctuation
        text = re.sub(r"[^\w\s.,!?'-]", " ", text)

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def _spacy_process(self, text):
        """
        Apply spaCy tokenization and lemmatization.
        Keeps stop words (important for intent classification context).
        """
        doc = self.nlp(text)
        tokens = []
        for token in doc:
            if not token.is_punct and not token.is_space:
                # Use lemma for normalization, but keep original for short words
                if len(token.text) > 3:
                    tokens.append(token.lemma_)
                else:
                    tokens.append(token.text)
        return " ".join(tokens)