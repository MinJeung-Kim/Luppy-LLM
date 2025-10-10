from pydantic import BaseModel
from typing import List, Dict, Any


class AnalyzeResponse(BaseModel):
    ok: bool
    shape: str
    color: str
    topics: List[str]
    images: List[Dict[str, Any]]
