import os
import importlib.util
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# active-function.py can't be imported directly (hyphen in filename), so use importlib
_spec = importlib.util.spec_from_file_location(
    "active_function",
    os.path.join(os.path.dirname(__file__), "active-function.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
run_agent = _mod.run_agent

app = FastAPI(title="Local AI Agent")

MODEL = os.getenv("LOCAL_MODEL", "llama3.2")


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        reply = await run_agent(req.message)
        return {"reply": reply}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))