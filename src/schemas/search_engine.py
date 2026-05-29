from typing import List, Optional
from pydantic import BaseModel, HttpUrl

class UrlSearchResult(BaseModel):
    title: str
    url: HttpUrl

class DataSearchResult(BaseModel):
    url: HttpUrl
    raw_html: Optional[str] = None
    title: Optional[str] = None
    text: Optional[str] = None
    success: bool = False
    error: Optional[str] = None


class ExtractedInfo(BaseModel):
    title: str
    link: HttpUrl
    result: str

class Evidence(BaseModel):
    merged_text: str
    sources: List[ExtractedInfo]