from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.serving.routers import kpis
from src.serving.schemas import HealthResponse

app = FastAPI(
    title="Parcl Enterprise API",
    description="Data Serving layer for Parcl Dashboard",
    version="3.0.1",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(kpis.router, prefix="/api/v1")


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    return HealthResponse(status="healthy", version="3.0.1")
