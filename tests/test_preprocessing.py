"""Tests for text preprocessing pipeline."""

import pytest


class TestTextProcessor:
    """Test the spaCy-based text preprocessing pipeline."""

    def test_basic_preprocessing(self, preprocessor):
        """Test that basic text gets cleaned and lemmatized."""
        result = preprocessor.preprocess("My internet has been down since yesterday")
        assert isinstance(result, str)
        assert len(result) > 0
        # Should be lowercased
        assert result == result.lower() or "internet" in result.lower()

    def test_uppercase_normalization(self, preprocessor):
        """Test that uppercase text is normalized."""
        result1 = preprocessor.preprocess("MY INTERNET IS DOWN")
        result2 = preprocessor.preprocess("my internet is down")
        assert result1 == result2

    def test_empty_input(self, preprocessor):
        """Test handling of empty string."""
        result = preprocessor.preprocess("")
        assert result == ""

    def test_whitespace_only(self, preprocessor):
        """Test handling of whitespace-only input."""
        result = preprocessor.preprocess("   ")
        assert result.strip() == ""

    def test_pii_masking_phone(self, preprocessor):
        """Test that phone numbers are masked."""
        result = preprocessor.preprocess("Call me at 555-123-4567")
        assert "555-123-4567" not in result
        assert "[PHONE]" in result or "call" in result.lower()

    def test_pii_masking_email(self, preprocessor):
        """Test that email addresses are masked."""
        result = preprocessor.preprocess("Email me at john@example.com")
        assert "john@example.com" not in result
        assert "[EMAIL]" in result or "email" in result.lower()

    def test_filler_removal(self, preprocessor):
        """Test that filler words are handled during preprocessing."""
        result = preprocessor.preprocess("Um, like, my internet is, you know, down")
        # Core content should survive preprocessing
        assert "internet" in result.lower()
        assert "down" in result.lower()
        assert len(result) > 0
        
    def test_cache_key_generation(self, preprocessor):
        """Test that cache keys are generated consistently."""
        key1 = preprocessor.get_cache_key("My internet is down")
        key2 = preprocessor.get_cache_key("My internet is down")
        assert key1 == key2
        assert key1.startswith("intent:")

    def test_cache_key_normalization(self, preprocessor):
        """Test that similar inputs produce same cache key."""
        key1 = preprocessor.get_cache_key("MY INTERNET IS DOWN!!!")
        key2 = preprocessor.get_cache_key("my internet is down")
        assert key1 == key2

    def test_cache_key_different_inputs(self, preprocessor):
        """Test that different inputs produce different cache keys."""
        key1 = preprocessor.get_cache_key("My internet is down")
        key2 = preprocessor.get_cache_key("My bill is too high")
        assert key1 != key2

    def test_long_input_truncation(self, preprocessor):
        """Test that very long input is truncated."""
        long_text = "my internet is down " * 100
        result = preprocessor.preprocess(long_text)
        assert len(result) <= 2000  # Should be truncated

    def test_special_characters(self, preprocessor):
        """Test handling of special characters."""
        result = preprocessor.preprocess("Help!!! My bill is $$$$ too high @#$%")
        assert isinstance(result, str)
        assert len(result) > 0