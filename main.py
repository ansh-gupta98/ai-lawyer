import os
import base64
import tempfile
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional
from openai import OpenAI
from fastapi.middleware.cors import CORSMiddleware
import pytesseract
from PIL import Image
import fitz  # PyMuPDF

# Load Cerebras API Key
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
if not CEREBRAS_API_KEY:
    raise ValueError("CEREBRAS_API_KEY environment variable not set")

# Configure Cerebras client (OpenAI-compatible)
client = OpenAI(
    api_key=CEREBRAS_API_KEY,
    base_url="https://api.cerebras.ai/v1"
)
CEREBRAS_MODEL = "llama-4-scout-17b-16e-instruct"  # or "llama3.1-70b"

# FastAPI App
app = FastAPI(title="AI Lawyer Chatbot")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Changed from [""] to ["*"] to allow access
    allow_credentials=True,
    allow_methods=["*"],  # Changed from [""] to ["*"]
    allow_headers=["*"],
)

# Request/Response Models
class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str

# System Prompt
SYSTEM_PROMPT = """
You are an AI Lawyer Assistant.
Your job is to:
Answer legal questions in simple language.
Provide general legal guidance.
Explain Indian laws clearly.
Do NOT provide fake legal advice.
Always suggest consulting a professional lawyer for serious legal matters.
"""

def extract_text_from_image(file_bytes: bytes) -> str:
    """OCR image using pytesseract."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    img = Image.open(tmp_path)
    text = pytesseract.image_to_string(img)
    os.unlink(tmp_path)
    return text.strip()

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF using PyMuPDF; fallback OCR if scanned."""
    extracted = []
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    doc = fitz.open(tmp_path)
    for page in doc:
        text = page.get_text()
        if text.strip():
            extracted.append(text)
        else:
            # Scanned page — render and OCR
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            extracted.append(pytesseract.image_to_string(img))
    doc.close()
    os.unlink(tmp_path)
    return "\n".join(extracted).strip()

def call_cerebras(prompt: str) -> str:
    response = client.chat.completions.create(
        model=CEREBRAS_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        max_tokens=1024,
    )
    return response.choices[0].message.content

@app.get("/")
def home():
    return {"message": "AI Lawyer Chatbot API Running (Cerebras)"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Text-only chat endpoint."""
    try:
        answer = call_cerebras(request.question)
        return ChatResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat-with-file", response_model=ChatResponse)
async def chat_with_file(
    question: str = Form(...),
    file: Optional[UploadFile] = File(None)
):
    """Chat endpoint accepting optional image or PDF."""
    try:
        extracted_text = ""
        if file:
            file_bytes = await file.read()
            filename = file.filename.lower()
            if filename.endswith(".pdf"):
                extracted_text = extract_text_from_pdf(file_bytes)
            elif filename.endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp")):
                extracted_text = extract_text_from_image(file_bytes)
            else:
                raise HTTPException(status_code=400, detail="Unsupported file type. Send PDF or image.")
        
        if extracted_text:
            prompt = f"{question}\n\n[Extracted from uploaded file]:\n{extracted_text}"
        else:
            prompt = question
            
        answer = call_cerebras(prompt)
        return ChatResponse(answer=answer)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
