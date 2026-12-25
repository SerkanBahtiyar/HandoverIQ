from fastapi import FastAPI

from app.api.routes import router as simulation_router


app = FastAPI(
    title="HandoverIQ API",
    description="Intelligent Mobile Network Handover Simulation Platform",
    version="0.1.0"
)

app.include_router(simulation_router)


@app.get("/")
def root():
    return {
        "project": "HandoverIQ",
        "version": "0.1.0",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "HandoverIQ API"
    }
