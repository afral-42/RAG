"""Pydantic models exchanged between the RAG stages."""

import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """One passage, identified by its file and character span.

    Attributes:
        file_path: Corpus path relative to the project root.
        first_character_index: Inclusive start offset in the file.
        last_character_index: Exclusive end offset in the file.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question that does not yet have sources or an answer.

    Attributes:
        question_id: Stable identifier, generated when omitted.
        question: Natural-language question.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question together with its reference sources and answer.

    Attributes:
        sources: Ground-truth passages for this question.
        answer: Reference answer text.
    """

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A list of answered or still unanswered questions.

    Attributes:
        rag_questions: Questions contained in the dataset file.
    """

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Retrieved passages for a single question.

    Attributes:
        question_id: Identifier copied from the input question.
        question: Question that was searched.
        retrieved_sources: Passages ordered from best to worst.
    """

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved passages plus the generated answer.

    Attributes:
        answer: Answer produced from the retrieved passages.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """Search output written for a whole run.

    Attributes:
        search_results: One entry per input question.
        k: Number of passages requested for each question.
    """

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Answer output written for a whole run.

    Attributes:
        search_results: One answered question per input question.
        k: Number of passages requested for each question.
    """

    search_results: list[MinimalAnswer]
    k: int
