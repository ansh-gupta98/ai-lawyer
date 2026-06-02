import os
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional
from openai import OpenAI
from fastapi.middleware.cors import CORSMiddleware
import pypdf  # Clean, pure-python replacement for PyMuPDF/Tesseract

# Load Cerebras API Key
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
if not CEREBRAS_API_KEY:
    raise ValueError("CEREBRAS_API_KEY environment variable not set")

# Configure Cerebras client
client = OpenAI(
    api_key=CEREBRAS_API_KEY,
    base_url="https://api.cerebras.ai/v1"
)
# Fixed: Using supported production model
CEREBRAS_MODEL = "llama-3.3-70b"  

# FastAPI App
app = FastAPI(title="AI Lawyer Chatbot")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str

SYSTEM_PROMPT = """
You are an AI Lawyer Assistant.
Your job is to:
Answer legal questions in simple language.
Provide general legal guidance.
Explain Indian laws clearly.
Do NOT provide fake legal advice.
Always suggest consulting a professional lawyer for serious legal matters.
"""

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF using pure-Python pypdf (Vercel compatible)."""
    import io
    extracted = []
    pdf_file = io.BytesIO(file_bytes)
    reader = pypdf.PdfReader(pdf_file)
    
    for page in reader.pages:
        text = page.extract_text()
        if text:
            extracted.append(text)
            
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
    try:
        extracted_text = ""
        if file:
            file_bytes = await file.read()
            filename = file.filename.lower()
            
            if filename.endswith(".pdf"):
                extracted_text = extract_text_from_pdf(file_bytes)
            else:
                # Removed image processing to prevent OS binary errors on Vercel
                raise HTTPException(status_code=400, detail="Vercel deployment only supports text-based PDF files.")
        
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
