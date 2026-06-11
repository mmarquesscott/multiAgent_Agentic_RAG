# ChromaDB Vector Store Setup
import chromadb
from src.domain.document_chunk import DocumentChunk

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
            print(f"Loaded existing collection: {self.collection_name}")

        except:
            self.collection = self.client.create_collection(
                  name=self.collection_name,
                  metadata={
                      "hnsw:space": "cosine"  # Options: "cosine", "l2", "ip"
                  }
              )
            print(f"Created new collection: {collection_name}")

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

        # Add to collection
        self.collection.add(
            embeddings=valid_embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

        print(f"Added {len(valid_embeddings)} chunks to vector store")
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
        print(f"Collection '{self.collection_name}' contains {count} chunks")
        return count
    
    def reset_collection(self):
        """
        Delete all vectors in the collection and recreate it.
        Useful during development and testing.
        """
        try:
            self.client.delete_collection(self.collection_name)
            print(f"Deleted collection '{self.collection_name}'")

        except Exception as e:
            print(
                f"Collection '{self.collection_name}' "
                f"could not be deleted or did not exist: {e}"
            )

        # Recreate the collection
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        print(f"Recreated collection '{self.collection_name}'")   