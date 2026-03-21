"""
发音评分服务
结合 Whisper 识别结果和参考文本，计算发音评分
"""

import re
import logging
from typing import List, Tuple, Optional
from difflib import SequenceMatcher

import numpy as np
import librosa
from jiwer import wer, cer

from app.models.schemas import (
    PronunciationResult,
    WordScore,
    TranscriptionResult,
)

logger = logging.getLogger(__name__)

# 尝试导入 IPA 转换库
try:
    import eng_to_ipa as ipa

    HAS_IPA = True
except ImportError:
    HAS_IPA = False
    logger.warning("eng_to_ipa 未安装，将跳过 IPA 音标对比")


def _normalize_text(text: str) -> str:
    """标准化文本：小写 + 移除标点"""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s']", "", text)  # 保留字母、数字、空格、撇号
    text = re.sub(r"\s+", " ", text)
    return text


def _get_ipa(word: str) -> Optional[str]:
    """获取单词的 IPA 音标"""
    if not HAS_IPA:
        return None
    try:
        result = ipa.convert(word)
        if result and result != word:  # eng_to_ipa 无法转换时返回原词
            return result
        return None
    except Exception:
        return None


def _word_similarity(ref_word: str, rec_word: str) -> float:
    """
    计算两个单词的相似度 (0.0 - 1.0)
    综合使用字符级别的序列匹配和 IPA 音标对比
    """
    if ref_word == rec_word:
        return 1.0

    # 字符级别的相似度
    char_sim = SequenceMatcher(None, ref_word, rec_word).ratio()

    # IPA 音标级别的相似度
    ipa_sim = char_sim  # 默认使用字符相似度
    ref_ipa = _get_ipa(ref_word)
    rec_ipa = _get_ipa(rec_word)
    if ref_ipa and rec_ipa:
        ipa_sim = SequenceMatcher(None, ref_ipa, rec_ipa).ratio()

    # 综合评分：IPA 相似度权重更高
    combined = 0.4 * char_sim + 0.6 * ipa_sim
    return combined


def _align_words(
    ref_words: List[str], rec_words: List[str]
) -> List[Tuple[str, Optional[str], float]]:
    """
    对齐参考单词和识别出的单词
    使用动态规划实现最优对齐

    Returns:
        List of (ref_word, rec_word_or_None, similarity_score)
    """
    n = len(ref_words)
    m = len(rec_words)

    # DP 表：dp[i][j] = 前 i 个 ref 和前 j 个 rec 的最佳匹配总相似度
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    backtrack = [[(0, 0)] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            # 选项 1: 匹配 ref_words[i-1] 和 rec_words[j-1]
            sim = _word_similarity(ref_words[i - 1], rec_words[j - 1])
            match_score = dp[i - 1][j - 1] + sim

            # 选项 2: 跳过 ref_words[i-1] (deletion)
            skip_ref = dp[i - 1][j]

            # 选项 3: 跳过 rec_words[j-1] (insertion)
            skip_rec = dp[i][j - 1]

            if match_score >= skip_ref and match_score >= skip_rec:
                dp[i][j] = match_score
                backtrack[i][j] = (i - 1, j - 1)
            elif skip_ref >= skip_rec:
                dp[i][j] = skip_ref
                backtrack[i][j] = (i - 1, j)
            else:
                dp[i][j] = skip_rec
                backtrack[i][j] = (i, j - 1)

    # 回溯
    alignments = []
    i, j = n, m
    while i > 0 or j > 0:
        pi, pj = backtrack[i][j] if i > 0 and j > 0 else (i - 1, j) if i > 0 else (i, j - 1)

        if i > 0 and j > 0 and pi == i - 1 and pj == j - 1:
            # 匹配
            sim = _word_similarity(ref_words[i - 1], rec_words[j - 1])
            alignments.append((ref_words[i - 1], rec_words[j - 1], sim))
        elif i > 0 and pi == i - 1 and pj == j:
            # ref 单词被跳过（用户漏读）
            alignments.append((ref_words[i - 1], None, 0.0))
        elif j > 0 and pi == i and pj == j - 1:
            # rec 单词是多余的（用户多读）
            j = pj
            continue
        else:
            break

        i, j = pi, pj

    alignments.reverse()
    return alignments


class ScoringService:
    """发音评分服务"""

    def score(
        self,
        reference_text: str,
        transcription_result: TranscriptionResult,
        audio_path: str,
    ) -> PronunciationResult:
        """
        根据参考文本和语音识别结果计算发音评分

        Args:
            reference_text: 参考英文文本
            transcription_result: Whisper 识别结果
            audio_path: 音频文件路径（用于音频分析）

        Returns:
            PronunciationResult: 完整的评分结果
        """
        # 标准化文本
        norm_ref = _normalize_text(reference_text)
        norm_rec = _normalize_text(transcription_result.text)

        ref_words = norm_ref.split()
        rec_words = norm_rec.split()

        logger.info(f"参考文本单词: {ref_words}")
        logger.info(f"识别文本单词: {rec_words}")

        # 1. 计算完整度评分 - 基于 WER (Word Error Rate)
        if ref_words:
            word_error_rate = wer(norm_ref, norm_rec)
            completeness_score = max(0, (1 - word_error_rate)) * 100
        else:
            completeness_score = 0.0

        # 2. 对齐单词并计算逐词评分
        alignments = _align_words(ref_words, rec_words)

        word_scores: List[WordScore] = []
        accuracy_scores: List[float] = []

        for ref_word, rec_word, similarity in alignments:
            word_accuracy = similarity * 100

            # 获取 IPA 音标
            ref_ipa = _get_ipa(ref_word)
            rec_ipa = _get_ipa(rec_word) if rec_word else None

            is_correct = word_accuracy >= 70  # 70 分以上视为正确

            # 生成反馈
            if rec_word is None:
                feedback = f"单词 '{ref_word}' 未被识别到，可能漏读了"
                word_accuracy = 0.0
                is_correct = False
            elif is_correct:
                feedback = "发音正确 ✓"
            else:
                feedback = f"发音需要改善，参考音标: {ref_ipa or ref_word}"

            word_score = WordScore(
                word=ref_word,
                recognized_word=rec_word,
                ipa_reference=ref_ipa,
                ipa_recognized=rec_ipa,
                accuracy_score=round(word_accuracy, 1),
                is_correct=is_correct,
                feedback=feedback,
            )
            word_scores.append(word_score)
            accuracy_scores.append(word_accuracy)

        # 3. 计算准确度评分
        accuracy_score = float(np.mean(accuracy_scores)) if accuracy_scores else 0.0

        # 4. 计算流畅度评分 (基于 Whisper 置信度和音频分析)
        fluency_score = self._calculate_fluency(
            transcription_result, audio_path, ref_words, rec_words
        )

        # 5. 计算整体评分（加权平均）
        overall_score = (
            accuracy_score * 0.50  # 准确度权重 50%
            + fluency_score * 0.25  # 流畅度权重 25%
            + completeness_score * 0.25  # 完整度权重 25%
        )

        # 6. 生成整体反馈
        feedback = self._generate_feedback(overall_score, accuracy_score, fluency_score, completeness_score)

        result = PronunciationResult(
            overall_score=round(overall_score, 1),
            accuracy_score=round(accuracy_score, 1),
            fluency_score=round(fluency_score, 1),
            completeness_score=round(completeness_score, 1),
            reference_text=reference_text,
            recognized_text=transcription_result.text,
            word_scores=word_scores,
            feedback=feedback,
        )

        logger.info(f"评分结果: overall={result.overall_score}, accuracy={result.accuracy_score}, "
                     f"fluency={result.fluency_score}, completeness={result.completeness_score}")
        return result

    def _calculate_fluency(
        self,
        transcription_result: TranscriptionResult,
        audio_path: str,
        ref_words: List[str],
        rec_words: List[str],
    ) -> float:
        """
        计算流畅度评分

        基于以下因素:
        1. Whisper 单词置信度 - 置信度高说明发音清晰
        2. 语速分析 - 过快或过慢都会扣分
        3. 停顿分析 - 过多不自然的停顿会扣分
        """
        scores = []

        # 1. 基于 Whisper 单词置信度
        if transcription_result.word_timestamps:
            confidences = [
                w.get("probability", 0.5)
                for w in transcription_result.word_timestamps
            ]
            avg_confidence = np.mean(confidences) if confidences else 0.5
            confidence_score = avg_confidence * 100
            scores.append(confidence_score)

        # 2. 语速分析
        try:
            y, sr = librosa.load(audio_path, sr=None)
            duration = librosa.get_duration(y=y, sr=sr)

            if duration > 0 and rec_words:
                words_per_minute = (len(rec_words) / duration) * 60

                # 正常英语语速: 120-180 词/分钟
                if 100 <= words_per_minute <= 200:
                    speed_score = 100.0
                elif 80 <= words_per_minute < 100 or 200 < words_per_minute <= 240:
                    speed_score = 80.0
                elif 60 <= words_per_minute < 80 or 240 < words_per_minute <= 280:
                    speed_score = 60.0
                else:
                    speed_score = 40.0

                scores.append(speed_score)
        except Exception as e:
            logger.warning(f"音频分析失败: {e}")

        # 3. 停顿分析（基于单词时间戳之间的间隔）
        if transcription_result.word_timestamps and len(transcription_result.word_timestamps) > 1:
            gaps = []
            timestamps = transcription_result.word_timestamps
            for i in range(1, len(timestamps)):
                gap = timestamps[i]["start"] - timestamps[i - 1]["end"]
                if gap > 0:
                    gaps.append(gap)

            if gaps:
                avg_gap = np.mean(gaps)
                long_pauses = sum(1 for g in gaps if g > 1.0)  # 超过 1 秒的停顿

                # 平均间隔合理且长停顿少
                if avg_gap < 0.5 and long_pauses == 0:
                    pause_score = 100.0
                elif avg_gap < 0.8 and long_pauses <= 1:
                    pause_score = 80.0
                elif avg_gap < 1.2 and long_pauses <= 2:
                    pause_score = 60.0
                else:
                    pause_score = 40.0

                scores.append(pause_score)

        # 综合流畅度评分
        if scores:
            return float(np.mean(scores))
        return 60.0  # 默认评分

    def _generate_feedback(
        self,
        overall: float,
        accuracy: float,
        fluency: float,
        completeness: float,
    ) -> str:
        """根据各项评分生成文字反馈"""
        parts = []

        # 整体评价
        if overall >= 90:
            parts.append("🌟 发音非常棒！继续保持！")
        elif overall >= 75:
            parts.append("👍 发音不错，还有一些可以改善的地方。")
        elif overall >= 60:
            parts.append("💪 发音基本可以理解，但需要更多练习。")
        else:
            parts.append("📚 发音需要较多改善，建议多听多练。")

        # 具体维度建议
        if accuracy < 70:
            parts.append("⚠️ 准确度较低，注意纠正个别单词的发音。")
        if fluency < 70:
            parts.append("⚠️ 流畅度有待提高，试着更自然地连续朗读。")
        if completeness < 70:
            parts.append("⚠️ 完整度不够，确保每个单词都读到。")

        return " ".join(parts)
