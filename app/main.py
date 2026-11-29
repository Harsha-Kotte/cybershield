from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from app.message_module import analyze_message
from app.risk_engine import assess_risk
from app.url_module import analyze_url

app = FastAPI(title="CyberShield Lite")
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class MessageRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class UrlRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)


class AnalyzeRequest(BaseModel):
    text: Optional[str] = Field(None, max_length=5000)
    url: Optional[str] = Field(None, max_length=2048)

    @model_validator(mode="after")
    def validate_has_content(self):
        has_text = bool(self.text and self.text.strip())
        has_url = bool(self.url and self.url.strip())
        if not has_text and not has_url:
            raise ValueError("At least one non-empty field ('text' or 'url') must be provided.")
        return self


@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse(STATIC_INDEX)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze/message")
def analyze_message_endpoint(req: MessageRequest):
    # Nothing is stored: the text is analysed in memory and discarded.
    return analyze_message(req.text)


@app.post("/analyze/url")
def analyze_url_endpoint(req: UrlRequest):
    # The URL is only parsed as text. It is never opened, fetched or resolved, and nothing is stored.
    return analyze_url(req.url)


@app.post("/analyze")
def analyze_endpoint(req: AnalyzeRequest):
    # Evaluates message text, URL, or both without fetching or storing data.
    return assess_risk(text=req.text, url=req.url)

