"""
题目管理路由
管理员 CRUD 操作
"""

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.question import Question
from app.models.schemas import (
    QuestionCreate,
    QuestionUpdate,
    QuestionResponse,
    QuestionListResponse,
)

router = APIRouter(prefix="/api/v1/questions", tags=["题目管理"])


@router.post("", response_model=QuestionResponse, status_code=201)
async def create_question(
    payload: QuestionCreate,
    db: AsyncSession = Depends(get_db),
):
    """
    创建英语题目

    管理员录入一道英语题目，包含英文内容和中文翻译。
    """
    question = Question(
        english_content=payload.english_content.strip(),
        chinese_content=payload.chinese_content.strip(),
    )
    db.add(question)
    await db.commit()
    await db.refresh(question)
    return question


@router.get("", response_model=QuestionListResponse)
async def list_questions(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    keyword: Optional[str] = Query(None, description="搜索关键字（匹配英文或中文内容）"),
    db: AsyncSession = Depends(get_db),
):
    """
    获取题目列表

    支持分页和关键字搜索。用户可以浏览所有题目，选择一个来练习发音。
    """
    # 构建查询
    query = select(Question)
    count_query = select(func.count()).select_from(Question)

    if keyword:
        keyword_filter = Question.english_content.ilike(f"%{keyword}%") | Question.chinese_content.ilike(f"%{keyword}%")
        query = query.where(keyword_filter)
        count_query = count_query.where(keyword_filter)

    # 查询总数
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # 分页查询
    offset = (page - 1) * page_size
    query = query.order_by(Question.created_at.desc()).offset(offset).limit(page_size)
    result = await db.execute(query)
    items = result.scalars().all()

    return QuestionListResponse(total=total, items=items)


@router.get("/{question_id}", response_model=QuestionResponse)
async def get_question(
    question_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """
    获取单个题目详情
    """
    result = await db.execute(select(Question).where(Question.id == question_id))
    question = result.scalar_one_or_none()
    if not question:
        raise HTTPException(status_code=404, detail="题目不存在")
    return question


@router.put("/{question_id}", response_model=QuestionResponse)
async def update_question(
    question_id: uuid.UUID,
    payload: QuestionUpdate,
    db: AsyncSession = Depends(get_db),
):
    """
    更新题目

    可以只更新英文内容、中文内容，或同时更新。
    """
    result = await db.execute(select(Question).where(Question.id == question_id))
    question = result.scalar_one_or_none()
    if not question:
        raise HTTPException(status_code=404, detail="题目不存在")

    if payload.english_content is not None:
        question.english_content = payload.english_content.strip()
    if payload.chinese_content is not None:
        question.chinese_content = payload.chinese_content.strip()

    await db.commit()
    await db.refresh(question)
    return question


@router.delete("/{question_id}", status_code=204)
async def delete_question(
    question_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """
    删除题目
    """
    result = await db.execute(select(Question).where(Question.id == question_id))
    question = result.scalar_one_or_none()
    if not question:
        raise HTTPException(status_code=404, detail="题目不存在")

    await db.delete(question)
    await db.commit()
