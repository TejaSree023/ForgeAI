from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.pipeline import ForgeAIPipeline
from database.store import RunStore
from documents.processor import process_uploads
from tools.registry import tool_registry

app = FastAPI(title="ForgeAI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class BriefRequest(BaseModel):
    brief: str


@app.get("/health")
def health() -> dict:
    return {"status": "healthy"}


@app.get("/tools")
def tools() -> dict:
    return {"tools": tool_registry.list()}


@app.get("/runs")
def runs(limit: int = 20) -> dict:
    return {"runs": RunStore().list_runs(limit)}


@app.post("/factory/run")
async def create_agent(brief: str, files: list[UploadFile] = File(default=[])) -> dict:
    if not brief.strip():
        raise HTTPException(status_code=400, detail="Brief is required")
    uploaded = []
    for file in files:
        content = await file.read()
        uploaded.append((file.filename or "upload.bin", content))
    try:
        documents = process_uploads(uploaded)
        return ForgeAIPipeline().run(brief, documents)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
