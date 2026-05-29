from typing_extensions import TypedDict, Literal

class PipelineOutput(TypedDict):
    explain: str
    label: Literal["SUPPORTED", "NOT_SUPPORTED", "REFUTED"]