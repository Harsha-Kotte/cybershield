from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.message_module import analyze_message

app = FastAPI(title="CyberShield Lite")


class MessageRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze/message")
def analyze_message_endpoint(req: MessageRequest):
    # Nothing is stored: the text is analysed in memory and discarded.
    return analyze_message(req.text)