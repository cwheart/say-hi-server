"""
SQLAlchemy ORM 数据库模型
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import String, Text, DateTime, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Question(Base):
    """英语题目表"""

    __tablename__ = "questions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    english_content: Mapped[str] = mapped_column(
        Text, nullable=False, comment="英文内容"
    )
    chinese_content: Mapped[str] = mapped_column(
        Text, nullable=False, comment="中文内容"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), comment="创建时间"
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        comment="更新时间",
    )

    def __repr__(self) -> str:
        return f"<Question(id={self.id}, english='{self.english_content[:30]}...')>"
