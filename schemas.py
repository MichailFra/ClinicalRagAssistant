"""Pydantic models: the exact shape the LLM's answer must have.

The LLM is forced to fill these fields. If it returns something that does not
fit (a missing field, an invalid confidence value), Pydantic raises an error
instead of passing bad data on.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Source(BaseModel):
    note_id: str = Field(description="ID of the note the information came from, e.g. note_001")
    quote: str = Field(description="Short exact quote from that note supporting the answer")


class ClinicalAnswer(BaseModel):
    answer: str = Field(description="Answer to the question, based only on the provided notes")
    sources: list[Source] = Field(description="Notes that support the answer")
    confidence: Literal["high", "medium", "low"] = Field(
        description="How well the notes support the answer"
    )
    found_in_notes: bool = Field(
        description="False if the notes do not contain the information needed to answer"
    )
