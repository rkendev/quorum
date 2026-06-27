"""SQLAlchemy 2.0 declarative models for the Quorum corpus.

Four tables: Document (one ingested work), Chunk (deterministic split of a
document), Embedding (one dense vector per chunk), Claim (populated at Phase 3,
created empty now). The Vector column uses pgvector; index DDL (HNSW on the
vector, GIN on the chunk tsvector) lives in the Alembic migration, not here.
"""

from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Date,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

EMBEDDING_DIM = 768


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("source", "external_id", name="uq_document_source_external"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(32))  # openalex | arxiv
    external_id: Mapped[str] = mapped_column(String(128))
    doi: Mapped[str | None] = mapped_column(String(256), nullable=True)
    title: Mapped[str] = mapped_column(Text)
    abstract: Mapped[str] = mapped_column(Text)
    license: Mapped[str] = mapped_column(String(64))
    published: Mapped[date | None] = mapped_column(Date, nullable=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime)
    snapshot_id: Mapped[str] = mapped_column(String(64))

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)  # sha1 hex
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    ordinal: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer)

    document: Mapped["Document"] = relationship(back_populates="chunks")
    embedding: Mapped["Embedding"] = relationship(
        back_populates="chunk", cascade="all, delete-orphan", uselist=False
    )


class Embedding(Base):
    __tablename__ = "embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    chunk_id: Mapped[str] = mapped_column(ForeignKey("chunks.id", ondelete="CASCADE"), unique=True)
    vector: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    model: Mapped[str] = mapped_column(String(128))
    model_revision: Mapped[str] = mapped_column(String(64))

    chunk: Mapped["Chunk"] = relationship(back_populates="embedding")


class Claim(Base):
    """Created now, populated at Phase 3. Left empty by Phase 1 ingestion."""

    __tablename__ = "claims"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    claim_text: Mapped[str] = mapped_column(Text)
    # Wider than Document.external_id so a composite "source:external_id" form
    # cannot truncate when Phase 3 populates this.
    source_id: Mapped[str] = mapped_column(String(256))
    polarity: Mapped[str] = mapped_column(String(16))
    span: Mapped[str | None] = mapped_column(Text, nullable=True)
