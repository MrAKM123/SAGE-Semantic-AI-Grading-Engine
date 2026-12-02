"""Pydantic schemas for SAGE 2.0 data models."""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class QuestionSpec(BaseModel):
    q_no: int
    text: str
    marks: float = 5.0
    reference_answer: str = ""
    rubric_points: List[str] = Field(default_factory=list)


class ExamCreate(BaseModel):
    title: str
    subject: str = "General"
    questions: List[QuestionSpec] = Field(default_factory=list)
    weight_sbert: float = 0.20
    weight_keypoint: float = 0.25
    weight_llm: float = 0.55


class ExamRecord(ExamCreate):
    id: str
    created_at: datetime


class QuestionBankItem(BaseModel):
    id: Optional[str] = None
    subject: str
    question_text: str
    marks: float = 5.0
    reference_answer: str = ""
    rubric_points: List[str] = Field(default_factory=list)
    created_at: Optional[datetime] = None


class OCRResult(BaseModel):
    text: str
    engine_used: str
    tess_text: str = ""
    easy_text: str = ""
    confidence: float = 0.0
    page_count: int = 1
    processed_image_paths: List[str] = Field(default_factory=list)


class KeyPointMatch(BaseModel):
    key_point: str
    best_similarity: float
    matched: bool
    best_student_sentence: str = ""


class SemanticBreakdown(BaseModel):
    whole_similarity: float
    keypoint_coverage: float
    keyword_recall: float
    combined_semantic_score: float
    keypoint_matches: List[KeyPointMatch] = Field(default_factory=list)


class LLMFeedback(BaseModel):
    llm_score: float
    answered_the_question: bool = True
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    tips: List[str] = Field(default_factory=list)
    feedback: str = ""
    mode: str = "llm"  # "llm" or "offline_fallback"


class GradedAnswer(BaseModel):
    q_no: int
    question_text: str
    max_marks: float
    student_answer: str
    is_blank: bool = False
    reference_answer: str
    reference_mode: str  # "Teacher" | "AI_Generated" | "None"
    semantic: SemanticBreakdown
    llm_eval: LLMFeedback
    final_marks: float
    teacher_override_marks: Optional[float] = None
    teacher_override_comment: Optional[str] = None
    effective_marks: float
    needs_review: bool = False
    review_reasons: List[str] = Field(default_factory=list)


class SubmissionRecord(BaseModel):
    id: str
    exam_id: str
    student_name: str
    student_roll: str = ""
    source_files: List[str] = Field(default_factory=list)
    processed_images: List[str] = Field(default_factory=list)
    raw_ocr_text: str = ""
    ocr_engine: str = "manual"
    ocr_confidence: float = 1.0
    total_obtained: float = 0.0
    total_max: float = 0.0
    percentage: float = 0.0
    needs_review: bool = False
    graded_answers: List[GradedAnswer] = Field(default_factory=list)
    created_at: datetime


class QuickGradeRequest(BaseModel):
    subject: str = "Computer Networks"
    question_text: str
    max_marks: float = 5.0
    reference_answer: str = ""
    rubric_points: List[str] = Field(default_factory=list)
    student_answer: str
    weight_sbert: float = 0.20
    weight_keypoint: float = 0.25
    weight_llm: float = 0.55


class OverrideRequest(BaseModel):
    q_no: int
    override_marks: Optional[float] = None
    override_comment: Optional[str] = None


class RegradeRequest(BaseModel):
    raw_ocr_text: Optional[str] = None
    answers_override: Optional[Dict[str, str]] = None
    weight_sbert: Optional[float] = None
    weight_keypoint: Optional[float] = None
    weight_llm: Optional[float] = None


class BenchmarkMetrics(BaseModel):
    strategy: str
    mae: float
    rmse: float
    pearson_r: float
    spearman_rho: float
    qwk: float
    sample_count: int
    details: List[Dict[str, Any]] = Field(default_factory=list)
