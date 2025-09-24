from sentence_transformers import SentenceTransformer
from typing import List

# Charger le modèle une seule fois
model = SentenceTransformer("dangvantuan/sentence-camembert-large")

def generate_embeddings(chunks: List[str]) -> List[List[float]]:
    """Génère les embeddings pour une liste de chunks."""
    return model.encode(
        chunks,
        batch_size=8,
        convert_to_numpy=True,
        show_progress_bar=False
    ).tolist()

def embed_query(query: str) -> List[float]:
    """Embeddings pour une query (retriever)."""
    return model.encode([query], convert_to_numpy=True)[0].tolist()
