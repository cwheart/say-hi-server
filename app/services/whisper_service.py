"""
Whisper 语音识别服务
使用 OpenAI Whisper 模型进行语音转文字
"""

import os
import logging
from typing import Optional

import whisper
import numpy as np

from app.models.schemas import TranscriptionResult

logger = logging.getLogger(__name__)

# 模型大小说明:
# tiny   - 最快, 精度最低 (~39M 参数)
# base   - 较快, 精度一般 (~74M 参数)
# small  - 平衡速度与精度 (~244M 参数)
# medium - 精度较高 (~769M 参数)
# large  - 精度最高, 最慢 (~1550M 参数)
DEFAULT_MODEL = os.getenv("WHISPER_MODEL", "base")


class WhisperService:
    """Whisper 语音识别服务"""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or DEFAULT_MODEL
        self._model = None
        logger.info(f"WhisperService 初始化，模型: {self.model_name}")

    def _load_model(self):
        """懒加载 Whisper 模型"""
        if self._model is None:
            logger.info(f"正在加载 Whisper 模型: {self.model_name}...")
            self._model = whisper.load_model(self.model_name)
            logger.info(f"Whisper 模型 {self.model_name} 加载完成")
        return self._model

    def is_loaded(self) -> bool:
        """检查模型是否已加载"""
        return self._model is not None

    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        对音频文件进行语音识别

        Args:
            audio_path: 音频文件路径

        Returns:
            TranscriptionResult: 识别结果
        """
        model = self._load_model()

        logger.info(f"开始识别音频: {audio_path}")

        # 使用 Whisper 进行识别，启用单词级别时间戳
        result = model.transcribe(
            audio_path,
            language="en",  # 指定英语
            word_timestamps=True,  # 启用单词级别时间戳
            temperature=0,  # 使用贪心解码以获得更一致的结果
        )

        # 提取单词级别的时间戳信息
        word_timestamps = []
        for segment in result.get("segments", []):
            for word_info in segment.get("words", []):
                word_timestamps.append(
                    {
                        "word": word_info["word"].strip(),
                        "start": word_info["start"],
                        "end": word_info["end"],
                        "probability": word_info.get("probability", 0.0),
                    }
                )

        transcription = TranscriptionResult(
            text=result["text"].strip(),
            segments=result.get("segments", []),
            language=result.get("language", "en"),
            word_timestamps=word_timestamps,
        )

        logger.info(f"识别结果: {transcription.text}")
        return transcription
