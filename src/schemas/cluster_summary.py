from pydantic import BaseModel, Field

class ClusterSummary(BaseModel):
    summary: str = Field(..., description="Summary of the content.")
