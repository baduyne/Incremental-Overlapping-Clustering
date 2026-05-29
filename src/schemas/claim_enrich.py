from pydantic import BaseModel, Field
from typing import List

class ContextRequirement(BaseModel):
    reason: str = Field(description="Lý do cần thêm thông tin ngữ cảnh")
    missing_info: str = Field(description="Thông tin ngữ cảnh còn thiếu cần tìm")
    search_query: str = Field(description="Câu lệnh search để tìm thông tin này")

class ClaimAnalysis(BaseModel):
    needs_enrichment: bool = Field(description="Claim có cần thêm thông tin ngữ cảnh không?")
    requirements: List[ContextRequirement] = Field(default=[], description="Danh sách các thông tin cần tìm thêm")