import asyncio
import hashlib
import json
import logging
from datetime import datetime
from typing import Optional

from celery import Celery
from celery.exceptions import MaxRetriesExceededError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from app.config import settings
from app.db.session import async_session
from app.models.document import Document, ProcessingStatus
from app.services.ocr_engine import ocr_engine, OCRException
from app.services.storage import storage_service

logger = logging.getLogger(__name__)

celery_app = Celery(
    "ocr_tasks",
    broker=str(settings.redis_url),
    backend=str(settings.redis_url),
    include=["app.tasks.ocr_tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=300,  # 5 minutes max
    worker_prefetch_multiplier=1,  # Fair task distribution
)


@celery_app.task(bind=True, max_retries=3)
def process_document(self, document_id: str, storage_path: str):
    """
    Celery task for async OCR processing with retry logic.
    """
    try:
        # Run async processing in sync Celery context
        asyncio.run(_process_async(self, document_id, storage_path))

    except OCRException as exc:
        logger.error(f"OCR failed for {document_id}: {exc}")
        # Update status to failed
        asyncio.run(_update_status(document_id, ProcessingStatus.FAILED, str(exc)))
        raise self.retry(exc=exc, countdown=60)

    except Exception as exc:
        logger.exception(f"Unexpected error processing {document_id}")
        asyncio.run(
            _update_status(document_id, ProcessingStatus.FAILED, "Internal error")
        )
        raise self.retry(exc=exc, countdown=120)


async def _process_async(task, document_id: str, storage_path: str):
    """Async processing logic."""
    async with async_session() as session:
        try:
            # Fetch document
            result = await session.execute(
                select(Document).where(Document.id == document_id)
            )
            doc = result.scalar_one_or_none()

            if not doc:
                raise ValueError(f"Document {document_id} not found")

            # Update status to processing
            doc.status = ProcessingStatus.PROCESSING
            doc.processing_started_at = datetime.utcnow()
            await session.commit()

            # Download from storage
            image_bytes = await storage_service.download(storage_path)

            # Perform OCR
            ocr_result = ocr_engine.extract_text(
                image_bytes, languages=doc.languages, extract_regions=True
            )

            # Update document with results
            doc.status = ProcessingStatus.COMPLETED
            doc.extracted_text = ocr_result["text"]
            doc.confidence_score = ocr_result["confidence"]
            doc.regions = ocr_result.get("regions", [])
            doc.processing_completed_at = datetime.utcnow()
            doc.processing_duration_ms = (
                doc.processing_completed_at - doc.processing_started_at
            ).total_seconds() * 1000

            # Generate search vector (if using PostgreSQL full-text search)
            # doc.search_vector = func.to_tsvector('english', ocr_result["text"])

            await session.commit()

            # Cache result in Redis for quick retrieval
            await _cache_result(document_id, ocr_result)

            logger.info(f"Successfully processed document {document_id}")

        except Exception as e:
            await session.rollback()
            raise e


async def _update_status(
    document_id: str, status: ProcessingStatus, error_msg: Optional[str] = None
):
    """Update document status on failure."""
    async with async_session() as session:
        result = await session.execute(
            select(Document).where(Document.id == document_id)
        )
        doc = result.scalar_one_or_none()
        if doc:
            doc.status = status
            doc.error_message = error_msg
            await session.commit()


async def _cache_result(document_id: str, result: dict):
    """Cache OCR results for 1 hour."""
    # Implementation using aioredis
    pass
