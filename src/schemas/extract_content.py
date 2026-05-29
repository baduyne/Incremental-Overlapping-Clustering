from pydantic import BaseModel, Field 
from typing import List

class ExtractContent(BaseModel):
    sentences: List[str] = Field(..., description="List of sentences extracted from the content")
