from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class DocumentChunk:
    id: str
    text: str
    source_url: str
    page_title: Optional[str] = None
    chunk_index: int = 0
    metadata: Dict[str, Any] = None