"""
Whisper API - Speech to Text Service
Using OpenAI Whisper large-v3 model with GPU acceleration
"""

import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import torch
import whisper
from fastapi import FastAPI, File, HTTPException, UploadFile, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Initialize FastAPI app
app = FastAPI(
    title="Whisper API",
    description="Speech-to-Text API using OpenAI Whisper large-v3 model with GPU acceleration",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable
model = None
MODEL_NAME = os.getenv("WHISPER_MODEL", "large-v3")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TranscriptionResponse(BaseModel):
    """Response model for transcription"""
    text: str
    language: str
    duration: float
    segments: Optional[list] = None


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    model: str
    device: str
    cuda_available: bool
    gpu_name: Optional[str] = None


def load_model():
    """Load Whisper model on startup"""
    global model
    print(f"Loading Whisper model: {MODEL_NAME}")
    print(f"Using device: {DEVICE}")
    
    if DEVICE == "cuda":
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    
    model = whisper.load_model(MODEL_NAME, device=DEVICE)
    print(f"Model {MODEL_NAME} loaded successfully!")
    return model


@app.on_event("startup")
async def startup_event():
    """Load model on application startup"""
    load_model()


@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "Whisper API - Speech to Text Service",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    gpu_name = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    
    return HealthResponse(
        status="healthy" if model is not None else "loading",
        model=MODEL_NAME,
        device=DEVICE,
        cuda_available=torch.cuda.is_available(),
        gpu_name=gpu_name
    )


@app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(..., description="Audio file to transcribe"),
    language: Optional[str] = Form(None, description="Language code (e.g., 'en', 'id', 'ja'). Auto-detect if not specified."),
    task: str = Form("transcribe", description="Task: 'transcribe' or 'translate' (translate to English)"),
    include_segments: bool = Form(False, description="Include word-level segments in response")
):
    """
    Transcribe audio file to text
    
    Supported formats: mp3, wav, m4a, flac, ogg, webm
    Maximum file size: 25MB
    
    - **file**: Audio file to transcribe
    - **language**: Optional language code for faster processing
    - **task**: 'transcribe' (keep original language) or 'translate' (convert to English)
    - **include_segments**: Include detailed word-level segments
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still loading. Please try again.")
    
    # Validate file type
    allowed_extensions = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {file_ext}. Allowed: {', '.join(allowed_extensions)}"
        )
    
    # Check file size (25MB limit)
    max_size = 25 * 1024 * 1024  # 25MB
    content = await file.read()
    
    if len(content) > max_size:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is 25MB, got {len(content) / 1024 / 1024:.2f}MB"
        )
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        start_time = time.time()
        
        # Prepare transcription options
        options = {
            "task": task,
            "verbose": False
        }
        
        if language:
            options["language"] = language
        
        # Perform transcription
        result = model.transcribe(tmp_path, **options)
        
        duration = time.time() - start_time
        
        response = TranscriptionResponse(
            text=result["text"].strip(),
            language=result.get("language", "unknown"),
            duration=round(duration, 2)
        )
        
        if include_segments and "segments" in result:
            response.segments = [
                {
                    "id": seg["id"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"].strip()
                }
                for seg in result["segments"]
            ]
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    
    finally:
        # Cleanup temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/transcribe/batch")
async def transcribe_batch(
    files: list[UploadFile] = File(..., description="Multiple audio files to transcribe"),
    language: Optional[str] = Form(None),
    task: str = Form("transcribe")
):
    """
    Batch transcribe multiple audio files
    
    Returns a list of transcription results for each file.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still loading. Please try again.")
    
    results = []
    
    for file in files:
        try:
            # Save to temporary file
            content = await file.read()
            file_ext = Path(file.filename).suffix.lower()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            
            start_time = time.time()
            
            options = {"task": task, "verbose": False}
            if language:
                options["language"] = language
            
            result = model.transcribe(tmp_path, **options)
            duration = time.time() - start_time
            
            results.append({
                "filename": file.filename,
                "success": True,
                "text": result["text"].strip(),
                "language": result.get("language", "unknown"),
                "duration": round(duration, 2)
            })
            
            # Cleanup
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
                
        except Exception as e:
            results.append({
                "filename": file.filename,
                "success": False,
                "error": str(e)
            })
    
    return {"results": results, "total": len(results)}


@app.get("/models")
async def list_models():
    """List available Whisper models and their requirements"""
    return {
        "available_models": [
            {"name": "tiny", "parameters": "39M", "vram": "~1GB", "speed": "~32x"},
            {"name": "base", "parameters": "74M", "vram": "~1GB", "speed": "~16x"},
            {"name": "small", "parameters": "244M", "vram": "~2GB", "speed": "~6x"},
            {"name": "medium", "parameters": "769M", "vram": "~5GB", "speed": "~2x"},
            {"name": "large", "parameters": "1550M", "vram": "~10GB", "speed": "~1x"},
            {"name": "large-v2", "parameters": "1550M", "vram": "~10GB", "speed": "~1x"},
            {"name": "large-v3", "parameters": "1550M", "vram": "~10GB", "speed": "~1x"},
        ],
        "current_model": MODEL_NAME,
        "current_device": DEVICE
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
