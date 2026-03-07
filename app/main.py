import logging
from contextlib import asynccontextmanager

import aioredis
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

from app.api.v1 import documents, health
from app.config import settings
from app.core.exceptions import OCRServiceException
from app.db.session import engine
from app.models.document import Base

# Structured logging
logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager:
    - Startup: DB migrations, Redis connection pool, model warmup
    - Shutdown: Graceful cleanup
    """
    # Startup
    logger.info("Starting up OCR Service...")

    # Create tables (in production use Alembic)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Initialize Redis
    app.state.redis = await aioredis.from_url(str(settings.redis_url))

    # Warm up OCR engine (load models into memory)
    from app.services.ocr_engine import ocr_engine

    _ = ocr_engine.supported_languages

    logger.info("OCR Service ready")

    yield

    # Shutdown
    logger.info("Shutting down...")
    await app.state.redis.close()
    await engine.dispose()


def create_application() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        description="Enterprise OCR microservice with async processing",
        version="1.0.0",
        docs_url="/api/docs" if settings.debug else None,
        redoc_url="/api/redoc" if settings.debug else None,
        lifespan=lifespan,
    )

    # Middleware stack (order matters)
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.debug else [],  # Restrict in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Rate limiting
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter
    app.add_exception_handler(429, _rate_limit_exceeded_handler)

    # Exception handlers
    @app.exception_handler(OCRServiceException)
    async def ocr_exception_handler(request: Request, exc: OCRServiceException):
        return JSONResponse(
            status_code=500,
            content={"detail": "OCR processing error", "code": exc.code},
        )

    # Routes
    app.include_router(health.router, prefix="/api/v1/health", tags=["health"])
    app.include_router(documents.router, prefix="/api/v1/documents", tags=["documents"])

    # Metrics endpoint (Prometheus)
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    return app


app = create_application()


@app.get("/")
async def root():
    return {
        "service": settings.app_name,
        "version": "1.0.0",
        "status": "operational",
        "docs": "/api/docs",
    }
