import uuid
from typing import List

from langchain_text_splitters import TokenTextSplitter

import tiktoken

from src.domain.document_chunk import DocumentChunk


class TextChunker:
    """Split cleaned webpage text into DocumentChunk objects."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        encoding_name: str = "cl100k_base",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using tiktoken"""
        return len(self.encoding.encode(text))

    def chunk_by_fixed_size(self, text: str, source: str, page_num: int = None) -> List[DocumentChunk]:
        """Chunk text by fixed character size with overlap"""
        chunks = []
        start = 0
        chunk_index = 0

        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size

            # If this isn't the last chunk, try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings within overlap distance
                sentence_end = text.rfind('.', end - self.chunk_overlap, end)
                if sentence_end > start:
                    end = sentence_end + 1

            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk = DocumentChunk(
                    content=chunk_text,
                    chunk_id=f"{source}_chunk_{chunk_index}",
                    source=source,
                    page_number=page_num,
                    chunk_index=chunk_index,
                    metadata={
                        'char_start': start,
                        'char_end': end,
                        'token_count': self.count_tokens(chunk_text)
                    }
                )
                chunks.append(chunk)
                chunk_index += 1

            # Move start position with overlap
            start = max(start + 1, end - self.chunk_overlap)

        return chunks

    def chunk_by_tokens(self, text: str, source: str, page_num: int = None) -> List[DocumentChunk]:
        """Chunk text by token count using langchain"""
        try:
            splitter = TokenTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )

            text_chunks = splitter.split_text(text)
            chunks = []

            for i, chunk_text in enumerate(text_chunks):
                chunk = DocumentChunk(
                    content=chunk_text,
                    chunk_id=f"{source}_token_chunk_{i}",
                    source=source,
                    page_number=page_num,
                    chunk_index=i,
                    metadata={
                        'token_count': self.count_tokens(chunk_text),
                        'chunking_method': 'token_based'
                    }
                )
                chunks.append(chunk)

            return chunks

        except Exception as e:
            print(f"Token chunking failed: {e}")
            return self.chunk_by_fixed_size(text, source, page_num)

    def chunk_by_semantic(self, text: str, source: str, page_num: int = None) -> List[DocumentChunk]:
        """Chunk text by semantic boundaries (paragraphs, sections)"""
        # Split by double newlines (paragraphs)
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        chunk_index = 0

        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            # Check if adding this paragraph exceeds chunk size
            potential_chunk = current_chunk + "\n\n" + paragraph if current_chunk else paragraph

            if self.count_tokens(potential_chunk) <= self.chunk_size:
                current_chunk = potential_chunk
            else:
                # Save current chunk if it has content
                if current_chunk:
                    chunk = DocumentChunk(
                        content=current_chunk,
                        chunk_id=f"{source}_semantic_chunk_{chunk_index}",
                        source=source,
                        page_number=page_num,
                        chunk_index=chunk_index,
                        metadata={
                            'token_count': self.count_tokens(current_chunk),
                            'chunking_method': 'semantic'
                        }
                    )
                    chunks.append(chunk)
                    chunk_index += 1

                # Start new chunk with current paragraph
                current_chunk = paragraph

        # Don't forget the last chunk
        if current_chunk:
            chunk = DocumentChunk(
                content=current_chunk,
                chunk_id=f"{source}_semantic_chunk_{chunk_index}",
                source=source,
                page_number=page_num,
                chunk_index=chunk_index,
                metadata={
                    'token_count': self.count_tokens(current_chunk),
                    'chunking_method': 'semantic'
                }
            )
            chunks.append(chunk)

        return chunks