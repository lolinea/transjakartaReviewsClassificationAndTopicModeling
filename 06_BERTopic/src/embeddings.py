from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from traitlets import Int

def load_embedding_model(
        model_name: str,
        device: str,
        max_seq_length: 128
) -> SentenceTransformer:
    """
    Load a SentenceTransformer model
    """

    model = SentenceTransformer(
        model_name,
        device=device
    )

    model.max_seq_length = max_seq_length

    return model

def generate_embeddings(
        model: SentenceTransformer,
        documents: list[str],
        batch_size: Int(32)
) -> np.ndarray:
    """
    Generate sentence embeddings for a list of documents
    """

    embeddings = model.encode(
        documents,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return embeddings

def save_embeddings(
        embeddings: np.ndarray,
        path: str | Path
) -> None:
    """
    Save embeddings to a .npy file
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    np.save(path, embeddings)

    print(f"Saved embeddings to: {path}")

def load_embeddings(
        path: str | Path
) -> np.ndarray:
    """
    Load previously generated embeddings
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Embedding path not found: {path}"
        )

    embeddings = np.load(path)
    print(f"Loaded embeddings from: {path}")

    return embeddings