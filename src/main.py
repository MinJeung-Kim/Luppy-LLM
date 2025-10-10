from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.routers import analyze
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Ollama LLM Image Suggest", version="1.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze.router)
