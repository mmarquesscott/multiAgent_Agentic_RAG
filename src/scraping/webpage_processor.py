# src/scraping/webpage_processor.py

import hashlib
import tiktoken
import re
from typing import List, Set
import asyncio

from src.scraping.crawler import Crawler
from src.scraping.html_cleaner import HTMLCleaner
from src.chunking.chunker import TextChunker


from src.domain.document_chunk import DocumentChunk
from src.utils.text_utils import normalize_text

class WebpageProcessor:
    """Coordinate crawling, HTML cleaning, chunking, and deduplication."""

    def __init__(self, crawler, cleaner, chunker):
        self.crawler = crawler
        self.cleaner = cleaner
        self.chunker = chunker

    def run_scraper(self):
        pages = []

        for page in self.crawler.crawl():
            soup = self.cleaner.parse_dom(page["html"])

            raw_text, title, _ = self.cleaner.extract_clean_main_text(
                soup=soup,
                page_url=page["final_url"],
            )

            text = normalize_text(raw_text)

            if text:
                pages.append(
                    {
                        "content": text,
                        "source": page["final_url"],
                        "title": title,
                    }
                )
        
        print("TOTAL SCRAPED PAGES:", len(pages))

        return pages


    def process_web(self, chunking_strategy="semantic"):
        pages = self.run_scraper()  
        
        if not pages:
            print("No content extracted from Webpage")
            return []
               
        # Process pages and create chunks
        all_chunks: List[DocumentChunk] = []

        for page_data in pages:
            # Clean the text           
            clean_text = normalize_text(page_data['content'])

            if not clean_text:
                continue

            # Choose chunking strategy
            if chunking_strategy == 'fixed':
                chunks = self.chunker.chunk_by_fixed_size(
                    clean_text,
                    page_data['source'],
                    page_data.get('page_number')
                )
            elif chunking_strategy == 'tokens':
                chunks = self.chunker.chunk_by_tokens(
                    clean_text,
                    page_data['source'],
                    page_data.get('page_number')
                )
            else:  # semantic
                chunks = self.chunker.chunk_by_semantic(
                    clean_text,
                    page_data['source'],
                    page_data.get('page_number')
                )

            all_chunks.extend(chunks)
            
        #global dedupe across pages by hashing chunk content
        deduped_chunks = self.dedupe_chunks_by_content(all_chunks)

        print(
            f"Created {len(all_chunks)} chunks, "
            f"deduped to {len(deduped_chunks)} unique chunks"
        )

        return deduped_chunks

    def dedupe_chunks_by_content(self, chunks: list["DocumentChunk"]) -> list["DocumentChunk"]:
        """
        Deduplicate chunks globally (across all pages) by hashing canonical content.
        Keeps the first occurrence, drops later duplicates.
        """
        seen: Set[str] = set()
        out: list["DocumentChunk"] = []

        for ch in chunks:
            canon = self._canonicalize_for_hash(ch.content)
            h = self._hash_text(canon)

            if h in seen:
                continue

            seen.add(h)

            # Attach hashes to metadata (useful for debugging / vector DB ids)
            ch.metadata = dict(ch.metadata or {})
            ch.metadata["content_hash"] = h
            ch.metadata["content_hash_short"] = h[:16]

            # Optionally replace chunk_id to be stable across runs:
            # (recommended if you upsert into a vector DB)
            ch.chunk_id = f"{ch.source}_h_{h[:16]}"

            out.append(ch)

        return out

    def _canonicalize_for_hash(self, text: str) -> str:
        """Normalize text for stable hashing across pages."""
        text = (text or "").strip().lower()
        text = re.sub(r"\s+", " ", text)
        return text

    def _hash_text(self, text: str) -> str:
        """SHA-256 of canonicalized text."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def save_chunks_to_text(
        self, 
        chunks: List[DocumentChunk], 
        output_path: str
    ):
        """Save chunks to a text file for inspection"""
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(chunks):
                f.write(f"=== CHUNK {i+1} ===\n")
                f.write(f"ID: {chunk.chunk_id}\n")
                f.write(f"Source: {chunk.source}\n")
                f.write(f"Page: {chunk.page_number}\n")
                f.write(f"Tokens: {chunk.metadata.get('token_count', 'N/A')}\n")
                f.write("-" * 50 + "\n")
                f.write(chunk.content)
                f.write("\n" * 3)