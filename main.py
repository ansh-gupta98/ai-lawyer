# main.py

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import google.generativeai as genai
from fastapi.middleware.cors import CORSMiddleware

# Load Gemini API Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable not set")

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)

# Gemini Model
model = genai.GenerativeModel("gemini-1.5-flash")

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

# Request Model
class ChatRequest(BaseModel):
    question: str

# Response Model
class ChatResponse(BaseModel):
    answer: str

# System Prompt
SYSTEM_PROMPT = """
You are an AI Lawyer Assistant.
Your job is to:
- Answer legal questions in simple language.
- Provide general legal guidance.
- Explain Indian laws clearly.
- Do NOT provide fake legal advice.
- Always suggest consulting a professional lawyer for serious legal matters.
"""

@app.get("/")
def home():
    return {"message": "AI Lawyer Chatbot API Running"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        prompt = f"""
        {SYSTEM_PROMPT}

        User Question:
        {request.question}
        """

        response = model.generate_content(prompt)

        return ChatResponse(answer=response.text)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))