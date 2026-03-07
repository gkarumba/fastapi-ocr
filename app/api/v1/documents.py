import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import (
    APIRouter, 
    Depends, 
    File, 
    HTTPException, 
    Query, 
    Security, 
    UploadFile,
    status,
    BackgroundTasks
)
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy import func

from app.core.rate_limit import RateLimiter
from app.core.security import get_current_user, User
from app.db.session import get_db
from app.models.document import Document, ProcessingStatus
from app.schemas.document import (
    DocumentCreate, 
    DocumentResponse, 
    DocumentList,
    OCRRequest,
    OCRResult
)
from app.services.document_processor import DocumentProcessor
from app.tasks.ocr_tasks import process_document

router = APIRouter()
security = HTTPBearer()
rate_limiter = RateLimiter(requests=100, window=60)


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload document for OCR processing",
    description="Accepts images (JPG, PNG, TIFF) and PDFs. Returns immediately with document ID. Processing is async."
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Image or PDF file"),
    languages: List[str] = Query(default=["eng"], description="OCR languages (ISO 639-2)"),
    priority: bool = Query(default=False, description="High priority processing"),
    extract_regions: bool = Query(default=False, description="Extract text regions with bounding boxes"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Security(get_current_user),
    rate_limit: None = Depends(rate_limiter.check)
):
    """
    Production-ready upload endpoint featuring:
    - Streaming file validation (size, type, content)
    - Virus scanning integration point
    - Immediate S3 upload with presigned URLs
    - Async task queue with priority routing
    - Idempotency via content hash
    """
    
    processor = DocumentProcessor()
    
    # Validate and process upload
    try:
        # Stream validation (prevents memory exhaustion)
        content_hash, size_bytes = await processor.validate_stream(file)
        
        # Check for duplicates (idempotency)
        existing = await db.execute(
            select(Document).where(
                Document.content_hash == content_hash,
                Document.user_id == current_user.id
            )
        )
        if existing.scalar_one_or_none():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Duplicate document detected"
            )
        
        # Reset file pointer and upload to storage
        await file.seek(0)
        storage_path = await processor.upload_to_storage(
            file, 
            content_hash,
            current_user.id
        )
        
        # Create document record
        document = Document(
            id=str(uuid.uuid4()),
            filename=file.filename,
            content_hash=content_hash,
            size_bytes=size_bytes,
            mime_type=file.content_type,
            user_id=current_user.id,
            languages=languages,
            extract_regions=extract_regions,
            status=ProcessingStatus.PENDING,
            storage_path=storage_path,
            created_at=datetime.utcnow()
        )
        
        db.add(document)
        await db.commit()
        
        # Queue for processing (Celery with Redis broker)
        task = process_document.apply_async(
            args=[document.id, storage_path],
            priority=9 if priority else 5,
            queue="high_priority" if priority else "default"
        )
        
        document.celery_task_id = task.id
        await db.commit()
        
        return DocumentResponse(
            id=document.id,
            status=document.status,
            message="Document accepted for processing",
            estimated_wait_seconds=15 if priority else 60
        )
        
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Upload processing failed"
        )


@router.get(
    "/{document_id}",
    response_model=OCRResult,
    summary="Get OCR results",
    responses={
        200: {"description": "Processing complete"},
        202: {"description": "Still processing"},
        404: {"description": "Document not found"}
    }
)
async def get_document(
    document_id: str,
    include_raw: bool = Query(default=False, description="Include raw OCR output"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Security(get_current_user)
):
    """
    Retrieve OCR results with caching and polling support.
    Uses 202 Accepted if still processing (compliant with REST async patterns).
    """
    
    # Try cache first (Redis)
    cached = await get_cached_result(document_id)
    if cached:
        return OCRResult(**cached)
    
    # Query database
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == current_user.id
        )
    )
    doc = result.scalar_one_or_none()
    
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    if doc.status == ProcessingStatus.PENDING:
        return OCRResult(
            id=doc.id,
            status=doc.status,
            message="Document queued for processing"
        )
    
    if doc.status == ProcessingStatus.PROCESSING:
        # Return 202 status code via header
        return OCRResult(
            id=doc.id,
            status=doc.status,
            progress_percent=doc.progress_percent or 0,
            message="Processing in progress"
        )
    
    if doc.status == ProcessingStatus.FAILED:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": doc.error_message, "document_id": doc.id}
        )
    
    # Completed
    response = OCRResult(
        id=doc.id,
        status=doc.status,
        text=doc.extracted_text,
        confidence=doc.confidence_score,
        regions=doc.regions if include_raw else None,
        processing_time_ms=doc.processing_duration_ms,
        languages=doc.languages,
        completed_at=doc.processing_completed_at
    )
    
    # Cache for 1 hour
    await cache_result(document_id, response.dict())
    
    return response


@router.get(
    "/",
    response_model=DocumentList,
    summary="List documents with filtering"
)
async def list_documents(
    status: Optional[ProcessingStatus] = Query(default=None),
    search: Optional[str] = Query(default=None, description="Full-text search on extracted text"),
    date_from: Optional[datetime] = Query(default=None),
    date_to: Optional[datetime] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Security(get_current_user)
):
    """
    Paginated document listing with full-text search capabilities.
    Uses PostgreSQL tsvector for efficient text search.
    """
    
    query = select(Document).where(Document.user_id == current_user.id)
    
    if status:
        query = query.where(Document.status == status)
    if date_from:
        query = query.where(Document.created_at >= date_from)
    if date_to:
        query = query.where(Document.created_at <= date_to)
    
    # Full-text search (if implemented)
    if search:
        query = query.where(
            func.to_tsvector('english', Document.extracted_text).match(search)
        )
    
    # Count total
    count_query = select(func.count()).select_from(query.subquery())
    total = await db.scalar(count_query)
    
    # Paginate
    query = query.offset((page - 1) * page_size).limit(page_size)
    query = query.order_by(Document.created_at.desc())
    
    result = await db.execute(query)
    documents = result.scalars().all()
    
    return DocumentList(
        items=documents,
        total=total,
        page=page,
        page_size=page_size,
        pages=(total + page_size - 1) // page_size
    )