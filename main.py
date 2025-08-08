# FastAPI wrapper for HackRx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from typing import List
import os
from rag_insurance import run_rag_single_doc

app = FastAPI()

API_KEY = os.getenv("API_KEY", "dev-token")  # set on Render

class RequestBody(BaseModel):
    documents: str
    questions: List[str]

class ResponseBody(BaseModel):
    answers: List[str]

@app.post("/hackrx/run", response_model=ResponseBody)
async def hackrx_run(body: RequestBody, authorization: str = Header(default="")):
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    return run_rag_single_doc(body.dict())
