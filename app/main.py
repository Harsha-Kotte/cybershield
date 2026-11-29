from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.message_module import analyze_message
from app.url_module import analyze_url

app = FastAPI(title="CyberShield Lite")


class MessageRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class UrlRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)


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
