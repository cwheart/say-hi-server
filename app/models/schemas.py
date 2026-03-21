"""
Pydantic schemas for request/response models
"""

import uuid
from datetime import datetime
from pydantic import BaseModel, Field
from typing import List, Optional


# ==================== 发音评分相关 ====================


class WordScore(BaseModel):
    """单个单词的评分详情"""

    word: str = Field(..., description="参考文本中的单词")
    recognized_word: Optional[str] = Field(None, description="实际识别出的单词")
    ipa_reference: Optional[str] = Field(None, description="参考 IPA 音标")
    ipa_recognized: Optional[str] = Field(None, description="识别出的 IPA 音标")
    accuracy_score: float = Field(..., ge=0, le=100, description="准确度评分 (0-100)")
    is_correct: bool = Field(..., description="发音是否正确")
    feedback: str = Field("", description="反馈建议")


class PronunciationResult(BaseModel):
    """发音评分结果"""

    # 整体评分
    overall_score: float = Field(..., ge=0, le=100, description="整体发音评分 (0-100)")
    accuracy_score: float = Field(..., ge=0, le=100, description="准确度评分 (0-100)")
    fluency_score: float = Field(..., ge=0, le=100, description="流畅度评分 (0-100)")
    completeness_score: float = Field(..., ge=0, le=100, description="完整度评分 (0-100)")

    # 文本信息
    reference_text: str = Field(..., description="参考文本")
    recognized_text: str = Field(..., description="识别出的文本")

    # 单词级别评分
    word_scores: List[WordScore] = Field(default_factory=list, description="每个单词的评分详情")

    # 总结反馈
    feedback: str = Field("", description="整体反馈建议")


class TranscriptionResult(BaseModel):
    """Whisper 语音识别结果"""

    text: str = Field(..., description="识别出的文本")
    segments: List[dict] = Field(default_factory=list, description="分段信息")
    language: str = Field("en", description="识别出的语言")
    word_timestamps: Optional[List[dict]] = Field(None, description="单词级别的时间戳")


# ==================== 题目管理相关 ====================


class QuestionCreate(BaseModel):
    """创建题目请求"""

    english_content: str = Field(..., min_length=1, description="英文内容")
    chinese_content: str = Field(..., min_length=1, description="中文内容")


class QuestionUpdate(BaseModel):
    """更新题目请求"""

    english_content: Optional[str] = Field(None, min_length=1, description="英文内容")
    chinese_content: Optional[str] = Field(None, min_length=1, description="中文内容")


class QuestionResponse(BaseModel):
    """题目响应"""

    id: uuid.UUID = Field(..., description="题目 ID")
    english_content: str = Field(..., description="英文内容")
    chinese_content: str = Field(..., description="中文内容")
    created_at: datetime = Field(..., description="创建时间")
    updated_at: datetime = Field(..., description="更新时间")

    model_config = {"from_attributes": True}


class QuestionListResponse(BaseModel):
    """题目列表响应"""

    total: int = Field(..., description="总数")
    items: List[QuestionResponse] = Field(..., description="题目列表")


# ==================== 用户答题评分相关 ====================


class QuestionScoreResult(PronunciationResult):
    """基于题目的发音评分结果（继承自 PronunciationResult，增加题目信息）"""

    question_id: uuid.UUID = Field(..., description="题目 ID")
    chinese_content: str = Field(..., description="中文内容（帮助用户理解句子含义）")