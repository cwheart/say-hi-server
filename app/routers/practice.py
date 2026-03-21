"""
用户答题评分路由
用户选择题目 → 上传录音 → 获取发音评分
"""

import os
import uuid
import tempfile

from fastapi import APIRouter, Depends, File, UploadFile, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.question import Question
from app.models.schemas import QuestionScoreResult
from app.services.whisper_service import WhisperService
from app.services.scoring_service import ScoringService

router = APIRouter(prefix="/api/v1/practice", tags=["用户答题"])

# 复用全局服务实例（将在 main.py 中注入）
whisper_service: WhisperService = None  # type: ignore
scoring_service: ScoringService = None  # type: ignore

SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


def init_services(whisper: WhisperService, scoring: ScoringService):
    """由 main.py 调用，注入服务实例"""
    global whisper_service, scoring_service
    whisper_service = whisper
    scoring_service = scoring


@router.post(
    "/{question_id}/score",
    response_model=QuestionScoreResult,
    summary="对指定题目进行发音评分",
)
async def score_question(
    question_id: uuid.UUID,
    audio: UploadFile = File(..., description="录音文件 (支持 wav, mp3, m4a, flac, ogg, webm)"),
    db: AsyncSession = Depends(get_db),
):
    """
    用户选择一道题目后，上传自己的录音，系统自动评分。

    流程：
    1. 根据 question_id 获取题目的英文内容作为参考文本
    2. 使用 Whisper 识别用户录音
    3. 对比参考文本和识别结果，计算发音评分
    4. 返回评分结果，同时附带中文翻译帮助用户理解

    - **question_id**: 题目 ID（路径参数）
    - **audio**: 用户的录音文件
    """
    # 1. 查找题目
    result = await db.execute(select(Question).where(Question.id == question_id))
    question = result.scalar_one_or_none()
    if not question:
        raise HTTPException(status_code=404, detail="题目不存在")

    # 2. 校验音频格式
    file_ext = os.path.splitext(audio.filename or "")[1].lower()
    if file_ext not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的音频格式: {file_ext}。支持的格式: {', '.join(SUPPORTED_FORMATS)}",
        )

    # 3. 保存上传的音频到临时文件
    tmp_path = None
    try:
        suffix = file_ext if file_ext else ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await audio.read()
            tmp.write(content)
            tmp_path = tmp.name

        # 4. Whisper 语音识别
        transcription_result = whisper_service.transcribe(tmp_path)

        # 5. 发音评分（以题目的英文内容作为参考文本）
        pronunciation_result = scoring_service.score(
            reference_text=question.english_content,
            transcription_result=transcription_result,
            audio_path=tmp_path,
        )

        # 6. 构建带题目信息的响应
        return QuestionScoreResult(
            question_id=question.id,
            chinese_content=question.chinese_content,
            overall_score=pronunciation_result.overall_score,
            accuracy_score=pronunciation_result.accuracy_score,
            fluency_score=pronunciation_result.fluency_score,
            completeness_score=pronunciation_result.completeness_score,
            reference_text=pronunciation_result.reference_text,
            recognized_text=pronunciation_result.recognized_text,
            word_scores=pronunciation_result.word_scores,
            feedback=pronunciation_result.feedback,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理音频时出错: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
