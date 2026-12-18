from fastembed import TextEmbedding
from sentence_transformers import CrossEncoder

from app import config

print(f"Pre-downloading FastEmbed model: {config.EMBEDDING_MODEL} ...")
model = TextEmbedding(model_name=config.EMBEDDING_MODEL)
print("✅ Embedding model downloaded and ready.")

print(f"Pre-downloading reranker: {config.RERANKER_MODEL} ...")
reranker = CrossEncoder(config.RERANKER_MODEL)
print("✅ Reranker downloaded and ready.")