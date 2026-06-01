import os
import uuid
import time
import base64
import cv2
import numpy as np
from pathlib import Path

import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dotenv import load_dotenv
load_dotenv()


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash:generateContent"
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="VSS-lite (Stable)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


video_store = {}

frame_store = {}   # video_id -> list of base64 frames


class AnalyzeRequest(BaseModel):
    video_id: str
    analysis_type: str

class ChatRequest(BaseModel):
    video_id: str
    message: str


def extract_frames(video_path, fps=1):
    cap = cv2.VideoCapture(video_path)

    frames = []
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = int(video_fps / fps)

    i = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if i % step == 0:
            _, buffer = cv2.imencode(".jpg", frame)
            b64 = base64.b64encode(buffer).decode("utf-8")
            frames.append(b64)

        i += 1

    cap.release()
    return frames


async def call_gemini(text, images=None):

    if not GEMINI_API_KEY:
        raise HTTPException(500, "Missing GEMINI_API_KEY")

    parts = [{"text": text}]

    if images:
        for img in images[:3]:  # IMPORTANT: LIMIT TOKENS
            parts.append({
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": img
                }
            })

    payload = {
        "contents": [{
            "parts": parts
        }]
    }

    async with httpx.AsyncClient(timeout=60) as client:
        res = await client.post(
            f"{GEMINI_URL}?key={GEMINI_API_KEY}",
            json=payload
        )

    if res.status_code != 200:
        print("GEMINI ERROR:", res.text)
        raise HTTPException(res.status_code, res.text)

    data = res.json()

    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        raise HTTPException(500, f"Bad Gemini response: {data}")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):

    vid = str(uuid.uuid4())
    path = UPLOAD_DIR / f"{vid}.mp4"

    content = await file.read()
    path.write_bytes(content)

    frames = extract_frames(str(path))

    video_store[vid] = {
        "path": str(path),
        "created": time.time()
    }

  
    frame_store[vid] = {
        "frames": frames
    }

    return {
        "video_id": vid,
        "frames_extracted": len(frames)
    }


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):

    if req.video_id not in frame_store:
        raise HTTPException(404, "Video not found")

    frames = frame_store[req.video_id]["frames"]

    prompts = {
        "summary": "Summarize this video based on frames.",
        "objects": "List all visible objects.",
        "events": "Describe timeline of events."
    }

    prompt = prompts.get(req.analysis_type)

    if not prompt:
        raise HTTPException(400, "Invalid analysis type")

    result = await call_gemini(
        prompt,
        images=frames[:3]
    )

    return {"result": result}


@app.post("/chat")
async def chat(req: ChatRequest):

    if req.video_id not in frame_store:
        raise HTTPException(404, "Video not found")

    frames = frame_store[req.video_id]["frames"]

    result = await call_gemini(
        req.message,
        images=frames[:3]
    )

    return {"response": result}


class SearchRequest(BaseModel):
    video_id: str
    query: str


@app.post("/search")
async def search(req: SearchRequest):

    if req.video_id not in frame_store:
        raise HTTPException(404, "Video not found")

    frames = frame_store[req.video_id]["frames"]

    prompt = f"""
    You are analyzing video frames.

    Task:
    Search if the following appears in the video:
    "{req.query}"

    If yes:
    - describe where it appears
    - what is happening

    If no:
    - say not found in visible frames
    """

    result = await call_gemini(
        prompt,
        images=frames[:3]
    )

    return {"result": result}


@app.get("/health")
def health():
    return {
        "videos": len(video_store),
        "indexed": len(frame_store)
    }
 
