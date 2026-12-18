import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "openai/text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "") or CHAT_MODEL

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "databricks-docs")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "v1")

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")

EMBED_DIM = int(os.getenv("EMBED_DIM", "1536"))
CHUNK_SIZE = 500   # tokens
CHUNK_OVERLAP = 75  # tokens
TOP_K = 6
