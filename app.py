from fastapi import FastAPI
from typing import List, Dict, Any
from pydantic import BaseModel
from dotenv import load_dotenv
import os, json, time, hashlib, requests
from fastapi.middleware.cors import CORSMiddleware

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from fastapi import UploadFile, File, Form
from io import BytesIO
from PIL import Image
import numpy as np
import cv2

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

이 도형과 어울리는 창의적이고 흥미로운 '이미지 주제' 3개를 영어 단어로 제안하세요.
일반적인 단어(circle, shape, geometry 등)는 피하고, 구체적이고 매력적인 주제를 선택하세요.
예: ["sunset", "waves", "forest"]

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
    # 간단한 쿼리 파라미터로 변경
    params = {"query": query, "per_page": per_page, "orientation": "squarish"}
    r = requests.get(url, headers=headers, params=params, timeout=8)
    if r.status_code != 200:
        return []
    data = r.json()
    out = []
    for item in data.get("results", []):
        # 더 깔끔한 URL 구조로 변경
        urls = item.get("urls", {})
        out.append(
            {
                "id": item.get("id"),
                "alt": item.get("alt_description"),
                "urls": {
                    "thumb": urls.get("thumb"),
                    "small": urls.get("small"),
                    "regular": urls.get("regular"),
                    "full": urls.get("full"),
                },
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
async def analyze_image(file: UploadFile = File(...), hint: str | None = Form(None)):
    # 1) 이미지 로드
    content = await file.read()
    img = Image.open(BytesIO(content)).convert("RGB")
    arr = np.array(img)

    # 2) (간단) OpenCV로 도형 감지: 사각형/원 정도
    shape = detect_shape_basic(arr)  # 아래 함수

    # 3) 색상 힌트(대략적인 대표 색)
    color_name = dominant_color_name(arr)

    # 4) 기존 LLM 체인 재사용 (shape/color/context 하이브리드)
    ctx = ""
    try:
        topics = await chain.ainvoke(
            {
                "shape": shape,
                "color": color_name,
                "context": ctx,
                "format_instructions": parser.get_format_instructions(),
            }
        )
        try:
            # JSON 파싱 시도
            if isinstance(topics, str):
                topics = json.loads(topics)

            # 리스트가 아닌 경우 처리
            if not isinstance(topics, list):
                topics = [str(topics)]

            # 토픽을 간단한 문자열로 변환
            clean_topics = []
            for topic in topics:
                if isinstance(topic, dict) and "topic" in topic:
                    clean_topics.append(str(topic["topic"]).strip())
                else:
                    clean_topics.append(str(topic).strip())
            topics = [t for t in clean_topics if t]  # 빈 문자열 제거

        except Exception:
            # JSON 파싱 실패 시 기본값
            topics = ["nature", "abstract", "art"]
    except Exception as e:
        return {"ok": False, "stage": "llm", "error": str(e)}

    # 5) Unsplash 검색(선택)
    all_images: List[Dict[str, Any]] = []
    for t in topics:
        q = str(t).strip()
        if not q:
            continue
        key = hashlib.sha1(("unsplash:" + q).encode()).hexdigest()
        cached = cache_get(key)
        if cached is not None:
            all_images.extend(cached)
        else:
            result = search_unsplash(q)
            all_images.extend(result)
            cache_set(key, result)

    return {
        "ok": True,
        "shape": shape,
        "color": color_name,
        "topics": topics,
        "images": all_images,
    }


def detect_shape_basic(arr: np.ndarray) -> str:
    """가볍게 사각형/원 정도만 구분 (노이즈 많은 스케치에 강하지는 않음)"""
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # 간단 임계/엣지
    edges = cv2.Canny(gray, 50, 150)
    # 컨투어
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = "other"
    max_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300:  # 너무 작은 노이즈 제거
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        # 가장 큰 컨투어만 보자
        if area > max_area:
            max_area = area
            if len(approx) == 4:
                best = "rectangle"
            elif len(approx) > 6:
                best = "circle"  # 다각형 꼭짓점 많으면 원으로 간주
            else:
                best = "other"
    return best


def dominant_color_name(arr: np.ndarray) -> str:
    """대충 대표색 이름을 뽑아주는 아주 간단한 버전 (정밀 X)"""
    # 다운샘플로 비용 절감
    small = cv2.resize(arr, (32, 32), interpolation=cv2.INTER_AREA)
    rgb = small.reshape(-1, 3).astype(np.float32)

    # k-means로 대표색 추정
    K = 3
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    compactness, labels, centers = cv2.kmeans(
        rgb, K, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    centers = centers.astype(int)
    # 가장 많이 등장한 클러스터
    counts = np.bincount(labels.flatten())
    dom = centers[np.argmax(counts)]
    r, g, b = int(dom[0]), int(dom[1]), int(dom[2])

    # 매우 러프한 이름 매핑
    if r > 180 and g < 80 and b < 80:
        return "red"
    if g > 160 and r < 120 and b < 120:
        return "green"
    if b > 160 and r < 120 and g < 120:
        return "blue"
    if r > 200 and g > 200 and b > 200:
        return "white"
    if r < 60 and g < 60 and b < 60:
        return "black"
    if r > 200 and g > 180 and b < 100:
        return "yellow"
    return f"rgb({r},{g},{b})"
