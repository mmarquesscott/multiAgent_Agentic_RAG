from dataclasses import dataclass, field
from typing import Optional, Dict, Any

@dataclass
class DocumentChunk:
    content: str
    chunk_id: str
    source: str
    page_number: Optional[int] = None
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


    