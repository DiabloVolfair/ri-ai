"""Abstract interface for vector embedding providers."""

from abc import ABC, abstractmethod
from typing import List


class EmbeddingProvider(ABC):
    """Abstract interface defining the requirements for an embedding provider."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate vector embeddings for a list of text strings.

        Args:
            texts: List of text strings to embed.

        Returns:
            List[List[float]]: A list of generated embeddings, where each embedding
                is a list of float values.
        """
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """Return the dimension size of the embedding vector.

        Returns:
            int: The dimension size (e.g. 1024).
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model name used for generating embeddings.

        Returns:
            str: Name of the model.
        """
        pass
