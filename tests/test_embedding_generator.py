from src.embeddings.embedding_generator import (
    EmbeddingGenerator,
)

def main():
    generator = EmbeddingGenerator()

    text = "Health research improves patient outcomes."

    embedding = generator.generate_embedding(text)

    print("Embedding generated successfully")
    print("Type:", type(embedding))
    print("Length:", len(embedding))
    print("First 10 values:")
    print(embedding[:10])


if __name__ == "__main__":
    main()