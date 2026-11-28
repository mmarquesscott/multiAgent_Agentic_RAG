# ChromaDB Vector Store Setup
import chromadb
from src.domain.document_chunk import DocumentChunk
from collections import Counter
from collections import defaultdict

import logging

logger = logging.getLogger(__name__)

# Chroma server running in memory instantiating a Chroma instance with a collection name and embeddings provider
class ChromaVectorStore:
    """Vector store using ChromaDB"""

    def __init__(
        self, 
        collection_name: str = "website", 
        persist_directory: str = "./chroma_db"
        ):

        # persist_directory argument to save your data across multiple runs 
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection_name = collection_name

        # Create or get collection
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            logger.info(
                "Loaded existing collection: %s",
                self.collection_name
            )

        except:
            self.collection = self.client.create_collection(
                  name=self.collection_name,
                  metadata={
                      "hnsw:space": "cosine"  # Options: "cosine", "l2", "ip"
                  }
              )
            logger.info(
                "Created new collection: %s",
                collection_name
            )

    # Add chunks with embeddings to vector store"""
    def add_chunks(
        self, 
        chunks: list[DocumentChunk], 
        embeddings: list[list[float]]
    ):     
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        valid_embeddings = []

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            if embedding is not None:  # Only add chunks with valid embeddings

                ids.append(chunk.chunk_id)
                documents.append(chunk.content)
                metadatas.append({
                    'source': chunk.source,
                    'chunk_index': chunk.chunk_index,
                    'token_count': chunk.metadata.get('token_count', 0),
                    'char_count': len(chunk.content)
                })
                valid_embeddings.append(embedding)

        id_counts = Counter(ids)

        duplicates = {
            chunk_id: count
            for chunk_id, count in id_counts.items()
            if count > 1
        }

        logger.debug(
            "\n=== CHROMA ID DUPLICATION CHECK ===\n"
            "Total IDs: %s\n"
            "Unique IDs: %s\n"
            "Duplicated IDs: %s",
            len(ids),
            len(id_counts),
            len(duplicates)
        )

        for chunk_id, count in list(duplicates.items())[:10]:
            logger.debug(
                "ID repeated %s times: %s",
                count,
                chunk_id
            )

        id_positions = defaultdict(list)

        # Validate input alignment
        if not (
            len(ids)
            == len(documents)
            == len(metadatas)
            == len(valid_embeddings)
        ):
            raise ValueError("IDs, documents, metadata and embeddings must have equal lengths.")

        seen_ids = {}
        keep_indices = []
        duplicate_count = 0

        for i, chunk_id in enumerate(ids):

            if chunk_id in seen_ids:
                previous_index = seen_ids[chunk_id]

                # Ensure the same ID always represents the same content
                if documents[i] != documents[previous_index]:
                    raise ValueError(
                        f"Conflicting content for duplicate chunk ID: {chunk_id}"
                    )

                duplicate_count += 1
                continue

            seen_ids[chunk_id] = i
            keep_indices.append(i)

        # Filter all aligned arrays
        ids = [ids[i] for i in keep_indices]
        documents = [documents[i] for i in keep_indices]
        metadatas = [metadatas[i] for i in keep_indices]
        valid_embeddings = [valid_embeddings[i] for i in keep_indices]

        logger.info(
            "Deduplication completed: "
            "%s unique chunks retained, "
            "%s duplicate records removed.",
            len(ids),
            duplicate_count
        )


        # Add to collection
        self.collection.add(
            embeddings=valid_embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

        logger.info(
            "Added %s chunks to vector store",
            len(valid_embeddings)
        )
        return len(valid_embeddings)

    # Search for similar chunks
    def similarity_search(
        self, 
        query_embedding: list[float], 
        n_results: int = 5
    ) -> dict:
    
    
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results

    # Get information about the collection"""
    def get_collection_info(self):
        count = self.collection.count()
        logger.info(
            "Collection '%s' contains %s chunks",
            self.collection_name,
            count
        )
        return count
    
    def reset_collection(self):
        """
        Delete all vectors in the collection and recreate it.
        Useful during development and testing.
        """
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(
                "Deleted collection '%s'",
                self.collection_name
            )

        except Exception as e:
            logger.warning(
                "Collection '%s' could not be deleted "
                "or did not exist: %s",
                self.collection_name,
                e
            )

        # Recreate the collection
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        logger.info(
            "Recreated collection '%s'",
            self.collection_name
        ) 