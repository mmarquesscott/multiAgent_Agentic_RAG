import tiktoken
from typing import List, Dict, Any

# PDF Processor Class
class PDFProcessor:
    """Extract and chunk PDF content for RAG workflows"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.encoding = tiktoken.get_encoding("cl100k_base")  # GPT-4 encoding (tokenizer)

    def extract_text_pypdf2(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Extract text using PyPDF2 - simple but reliable"""
        pages = []

        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)

                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text.strip():  # Only include pages with content
                        pages.append({
                            'content': text,
                            'page_number': page_num + 1,
                            'source': pdf_path
                        })
        except Exception as e:
            print(f"Error extracting with PyPDF2: {e}")

        return pages

    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove page headers/footers (basic patterns)
        text = re.sub(r'Page \d+', '', text)
        text = re.sub(r'\d+\s*$', '', text)  # Remove trailing page numbers

        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:()\-"]', ' ', text)

        # Clean up multiple spaces again
        text = re.sub(r'\s+', ' ', text)

        return text.strip()