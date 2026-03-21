"""
English Pronunciation Scoring API
英语发音评分系统
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import os
import tempfile
import uuid

from app.database import init_db
from app.services.whisper_service import WhisperService
from app.services.scoring_service import ScoringService
from app.models.schemas import PronunciationResult, WordScore
from app.routers import questions, practice

# 初始化服务
whisper_service = WhisperService()
scoring_service = ScoringService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时初始化数据库"""
    await init_db()
    # 将服务实例注入到 practice 路由
    practice.init_services(whisper_service, scoring_service)
    yield


app = FastAPI(
    title="English Pronunciation Scoring API",
    description="上传英语录音文件和参考文本，获取发音评分和详细反馈",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(questions.router)
app.include_router(practice.router)

# 支持的音频格式
SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


@app.get("/")
async def root():
    """健康检查"""
    return {"status": "ok", "message": "English Pronunciation Scoring API is running"}


@app.post("/api/v1/score", response_model=PronunciationResult)
async def score_pronunciation(
    audio: UploadFile = File(..., description="录音文件 (支持 wav, mp3, m4a, flac, ogg, webm)"),
    reference_text: str = Form(..., description="参考英文文本（用户应该朗读的内容）"),
):
    """
    对英语发音进行评分（自由模式，手动输入参考文本）

    - **audio**: 用户的录音文件
    - **reference_text**: 参考英文文本

    返回整体评分和每个单词的详细评分。
    """
    # 校验文件格式
    file_ext = os.path.splitext(audio.filename or "")[1].lower()
    if file_ext not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的音频格式: {file_ext}。支持的格式: {', '.join(SUPPORTED_FORMATS)}",
        )

    # 校验参考文本
    reference_text = reference_text.strip()
    if not reference_text:
        raise HTTPException(status_code=400, detail="参考文本不能为空")

    # 保存上传的音频到临时文件
    tmp_path = None
    try:
        suffix = file_ext if file_ext else ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await audio.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Step 1: 使用 Whisper 进行语音识别
        transcription_result = whisper_service.transcribe(tmp_path)

        # Step 2: 对发音进行评分
        result = scoring_service.score(
            reference_text=reference_text,
            transcription_result=transcription_result,
            audio_path=tmp_path,
        )

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理音频时出错: {str(e)}")
    finally:
        # 清理临时文件
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/api/v1/health")
async def health_check():
    """详细健康检查，包括模型加载状态"""
    return {
        "status": "ok",
        "whisper_model_loaded": whisper_service.is_loaded(),
        "whisper_model_name": whisper_service.model_name,
    }