from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import os
import ssl
from dotenv import load_dotenv
load_dotenv()
app = FastAPI(title="Movie AI Service")
app.add_middleware(
   CORSMiddleware,
   allow_origins=["*"],
   allow_methods=["*"],
   allow_headers=["*"],
)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "llama-3.3-70b-versatile"

class AskRequest(BaseModel):
   prompt: str

class AskResponse(BaseModel):
   answer: str

@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
   if not GROQ_API_KEY:
       raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured")
   headers = {
       "Authorization": f"Bearer {GROQ_API_KEY}",
       "Content-Type": "application/json",
   }
   payload = {
       "model": MODEL,
       "messages": [
           {"role": "user", "content": request.prompt}
       ],
       "max_tokens": 512,
       "temperature": 0.7,
   }
   # Fix: disable SSL verification (Windows corporate/self-signed cert issue)
   ssl_context = ssl.create_default_context()
   ssl_context.check_hostname = False
   ssl_context.verify_mode = ssl.CERT_NONE
   async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
       try:
           response = await client.post(GROQ_URL, json=payload, headers=headers)
           response.raise_for_status()
           data = response.json()
           answer = data["choices"][0]["message"]["content"]
           return AskResponse(answer=answer)
       except httpx.HTTPStatusError as e:
           raise HTTPException(status_code=502, detail=f"Groq API error: {e.response.text}")
       except Exception as e:
           raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
   return {"status": "ok", "model": MODEL}