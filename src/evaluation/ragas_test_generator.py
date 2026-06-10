import os
import pandas as pd
from ragas.testset import TestsetGenerator
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

"""
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_recall,
    context_precision,
    answer_correctness,
    answer_similarity
)



import time, logging
logging.basicConfig(level=logging.INFO)



from collections import defaultdict
from langchain.schema import Document

"""

class RAGASTestGenerator:
    """Generate evaluation datasets using RAGAS"""

    def __init__(self, openai_api_key=None, model_name="gpt-4o-mini"):
        """
        Initialize RAGAS test generator

        Args:
            openai_api_key: OpenAI API key
            model_name: OpenAI model for generation ("gpt-4o-mini", "gpt-3.5-turbo", "gpt-4o")
        """
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.model_name = model_name

        if not self.openai_api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable.")

        # Initialize LangChain components with RAGAS wrappers
        self.generator_llm = LangchainLLMWrapper(
            ChatOpenAI(
                model=self.model_name,
                api_key=self.openai_api_key,
                max_tokens = 512,
                temperature=0.3,
                request_timeout=60,  # avoid indefinite hangs
            )
        )

        self.embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(api_key=self.openai_api_key)
        )

        # Create test generator
        self.generator = TestsetGenerator(
            llm=self.generator_llm,
            embedding_model=self.embeddings
        )

        print(f"RAGAS generator initialized with {model_name}")

    def convert_chunks_to_langchain_docs(self, chunks):
        """Convert DocumentChunk objects to LangChain documents"""
        from langchain.schema import Document

        langchain_docs = []
        for chunk in chunks:
            doc = Document(
                page_content=chunk.content,
                metadata={
                    'source': chunk.source,
                    'page_number': chunk.page_number,
                    'chunk_id': chunk.chunk_id,
                    'chunk_index': chunk.chunk_index
                }
            )
            langchain_docs.append(doc)

        return langchain_docs

    def generate_test_dataset(self, chunks=None, vector_store=None, testset_size=15):
        """
        Generate test dataset using RAGAS

        Args:
            chunks: List of DocumentChunk objects (alternative to vector_store)
            vector_store: ChromaDB vector store
            testset_size: Number of test questions to generate
        """
        print(f"Generating test dataset with {testset_size} questions...")

        try:
            if chunks:
                # Convert chunks to LangChain documents
                docs = self.convert_chunks_to_langchain_docs(chunks)
              

                # Generate dataset from documents
                dataset = self.generator.generate_with_langchain_docs(
                    docs,
                    testset_size=testset_size
                )

            elif vector_store:
                # Use vector store directly
                print("Using ChromaDB vector store")
                dataset = self.generator.generate_with_langchain_docs(
                    vector_store,
                    testset_size=testset_size
                )
            else:
                raise ValueError("Either chunks or vector_store must be provided")

            print(f"Generated {len(dataset)} test questions")
            return dataset

        except Exception as e:
            print(f"Error generating test dataset: {e}")
            return None
        
    def save_dataset(self, dataset, filename="ragas_test_dataset.csv"):
        """Save dataset to CSV file"""
        if dataset is not None:
                df = dataset.to_pandas()
                df.to_csv(filename, index=False)
                print(f"Dataset saved to {filename}")
                return df
        return None                