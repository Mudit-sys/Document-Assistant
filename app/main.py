"""FastAPI application assembly."""

import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.api import ask, auth, chats, ingest, misc, vision
from app.rate_limit import RateLimiter
from app.upload_limit import UploadBodyLimitMiddleware

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

app = FastAPI(title="Dynamic RAG AI Server")
app.state.rate_limiter = RateLimiter(
    capacity=config.RATE_LIMIT_PER_MINUTE,
    refill_per_second=config.RATE_LIMIT_PER_MINUTE / 60,
    max_entries=config.RATE_LIMIT_MAX_KEYS,
    idle_ttl=config.RATE_LIMIT_IDLE_TTL_S,
)

app.add_middleware(
    UploadBodyLimitMiddleware,
    max_bytes=config.MAX_UPLOAD_BYTES + config.MULTIPART_OVERHEAD_BYTES,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for module in (auth, chats, ask, ingest, misc, vision):
    app.include_router(module.router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)