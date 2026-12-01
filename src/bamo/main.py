
from fastapi import FastAPI

from bamo.api.v1.router import api_router


app = FastAPI(
    title="BAMO API",
    description="Multi-tenant AI recommendation platform",
    version="0.1.0",
)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "BAMO API",
        "version": app.version,
    }


app.include_router(api_router)
