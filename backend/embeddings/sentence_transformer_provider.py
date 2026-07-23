"""Concrete implementation of the embedding provider using SentenceTransformers."""

from typing import List
import torch
from sentence_transformers import SentenceTransformer

from backend.embeddings.provider import EmbeddingProvider


class SentenceTransformerProvider(EmbeddingProvider):
    """Embedding provider that runs models locally using the sentence-transformers library."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        max_sequence_length: int = 512,
        normalize_embeddings: bool = True,
    ):
        """Initializes the SentenceTransformer provider.

        Args:
            model_name: Name or path of the transformer model.
            device: Computing device to run the model on ('auto', 'cpu', 'cuda').
            max_sequence_length: Maximum token length for model input.
            normalize_embeddings: Whether to L2-normalize the resulting embeddings.
        """
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = SentenceTransformer(model_name, device=self.device)
        self.model.max_seq_length = max_sequence_length
        self.dimension = int(self.model.get_embedding_dimension())

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generates L2-normalized embeddings for a list of texts.

        Args:
            texts: List of text strings.

        Returns:
            List[List[float]]: Generated vector embeddings.
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            device=self.device,
        )
        return embeddings.tolist()

    def get_dimension(self) -> int:
        """Returns the dimension of the embedding space.

        Returns:
            int: Dimension size.
        """
        return self.dimension

    def get_model_name(self) -> str:
        """Returns the name of the model being used.

        Returns:
            str: Model name.
        """
        return self.model_name
