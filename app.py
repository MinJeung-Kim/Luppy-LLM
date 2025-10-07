from fastapi import FastAPI
from typing import List, Dict, Any
from pydantic import BaseModel
from dotenv import load_dotenv
import os, json, time, hashlib, requests
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()
app = FastAPI(title="Ollama LLM Image Suggest", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Ollama 기반 LLM 설정
# (기본 포트 11434로 ollama serve가 실행 중이어야 함)
llm = ChatOllama(model="llama3.1", temperature=0.2)

parser = JsonOutputParser()  # JSON으로만 파싱
# 파서의 format_instructions를 넣어 "정확한 형식"을 강제
prompt = ChatPromptTemplate.from_template(
    """당신은 시각적 UI 어시스턴트입니다.
사용자가 {shape} 도형을 그렸습니다. 색상은 {color}, 문맥은 "{context}"입니다.

이 도형과 어울리는 '이미지 주제' 3개를 제안하세요.

{format_instructions}"""
)

# LLM 호출 체인 구성
chain = prompt | llm | parser


# ── Unsplash ────────────────────────────────────────────────
UNSPLASH_ACCESS_KEY = os.getenv("UNSPLASH_ACCESS_KEY", "")
UNSPLASH_PER_PAGE = int(os.getenv("UNSPLASH_PER_PAGE", "4"))


def search_unsplash(
    query: str, per_page: int = UNSPLASH_PER_PAGE
) -> List[Dict[str, Any]]:
    if not UNSPLASH_ACCESS_KEY:
        return []
    url = "https://api.unsplash.com/search/photos"
    headers = {
        "Accept-Version": "v1",
        "Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}",
    }
    params = {"query": query, "per_page": per_page, "orientation": "squarish"}
    r = requests.get(url, headers=headers, params=params, timeout=8)
    if r.status_code != 200:
        return []
    data = r.json()
    out = []
    for item in data.get("results", []):
        out.append(
            {
                "id": item.get("id"),
                "alt": item.get("alt_description"),
                "urls": item.get("urls", {}),  # small, regular, full 등
                "user": {
                    "name": item.get("user", {}).get("name"),
                    "link": item.get("user", {}).get("links", {}).get("html"),
                },
            }
        )
    return out


# 간단 캐시
_CACHE: Dict[str, Dict[str, Any]] = {}


def cache_get(key: str, ttl: int = 120):
    v = _CACHE.get(key)
    if not v:
        return None
    if time.time() - v["ts"] > ttl:
        _CACHE.pop(key, None)
        return None
    return v["val"]


def cache_set(key: str, val: Any):
    _CACHE[key] = {"ts": time.time(), "val": val}


# 요청 모델 정의
class ShapeRequest(BaseModel):
    shape: str
    color: str | None = "gray"
    context: str | None = ""


# API 엔드포인트
@app.post("/analyze")
async def analyze(req: ShapeRequest):
    try:
        topics = await chain.ainvoke(
            {
                "shape": req.shape,
                "color": req.color or "gray",
                "context": req.context or "",
                "format_instructions": parser.get_format_instructions(),  # 중요
            }
        )
        # topics는 이미 파싱된 Python 객체 (list/dict) 입니다.
        # 우리가 배열을 요구했으니 list가 되어야 정상
        if not isinstance(topics, list):
            topics = [str(topics)]
    except Exception as e:
        return {"ok": False, "stage": "llm", "error": str(e)}

    # 2) 각 주제로 이미지 검색
    images: Dict[str, List[Dict[str, Any]]] = {}
    for topic in topics:
        q = str(topic).strip()
        if not q:
            images[q] = []
            continue
        key = hashlib.sha1(("unsplash:" + q).encode()).hexdigest()
        cached = cache_get(key)
        if cached is not None:
            images[q] = cached
        else:
            result = search_unsplash(q)
            images[q] = result
            cache_set(key, result)

    return {"ok": True, "topics": topics, "images": images}
