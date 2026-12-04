"""Abstract interface for LLM text generation providers."""

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Abstract base class defining interface constraints for LLM text generators."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generates natural language response text for a given prompt.

        Args:
            prompt: Text prompt string to feed to the language model.

        Returns:
            str: Generated text response.
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Returns the name identifier of the configured model.

        Returns:
            str: Model name identifier.
        """
        pass


class RateLimitedError(Exception):
    """Raised when the upstream API is temporarily unusable: rate/quota limits, 5xx, timeouts.

    Callers retry, fall back to another model, or report 'busy'.
    """
