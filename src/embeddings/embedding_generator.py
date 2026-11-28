#  OpenAI Embedding Setup#
from dotenv import load_dotenv
from openai import OpenAI
import time
import os

import logging

logger = logging.getLogger(__name__)

load_dotenv()

class EmbeddingGenerator:
    """Generate embeddings using OpenAI API"""

    def __init__(self, api_key: str = None, model: str = "text-embedding-3-small"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.client = OpenAI(api_key=self.api_key)

        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY environment variable")

    def generate_embedding(self, text: str) -> list[float]:
        """Generate embedding for single text"""
        try:
            logger.debug(
                "\n=== GENERATING EMBEDDING ===\n"
                "%s",
                text
            )
            response = self.client.embeddings.create(
                model=self.model,
                input=text.replace("\n", " ")
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(
                "Error generating embedding: %s",
                e
            )
            return None

    def generate_embeddings_batch(self, texts: list[str], batch_size: int = 50) -> list[list[float]]:
        """Generate embeddings in batches"""
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            logger.info(
                "Processing batch %s/%s",
                i // batch_size + 1,
                (len(texts) - 1) // batch_size + 1
            )

            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=[text.replace("\n", " ") for text in batch]
                )
                batch_embeddings = [data.embedding for data in response.data]
                embeddings.extend(batch_embeddings)

                # Rate limiting
                time.sleep(0.1)

            except Exception as e:
                logger.error(
                    "Error in batch %s: %s",
                    i // batch_size + 1,
                    e
                )
                # Add None for failed embeddings
                embeddings.extend([None] * len(batch))

        return embeddings