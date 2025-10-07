from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import json
from fastapi.middleware.cors import CORSMiddleware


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
llm = ChatOllama(model="llama3.1", temperature=0.7)

# LangChain 프롬프트 템플릿 정의
prompt = PromptTemplate.from_template(
    """
당신은 UI 어시스턴트입니다.
사용자가 {shape} 도형을 그렸습니다. 색상은 {color}, 문맥은 "{context}"입니다.

1) 이 도형의 의미를 간단히 설명하고,  
2) 어울리는 이미지 주제 3개를 추천하세요.

반드시 JSON 배열 형태로 출력하세요. 예: ["사진 프레임","UI 카드","인포그래픽 박스"]
"""
)

# LLM 호출 체인 구성
chain = prompt | llm | StrOutputParser()


# 요청 모델 정의
class ShapeRequest(BaseModel):
    shape: str
    color: str | None = "gray"
    context: str | None = ""


# API 엔드포인트
@app.post("/analyze")
async def analyze(req: ShapeRequest):
    try:
        result_text = await chain.ainvoke(
            {
                "shape": req.shape,
                "color": req.color or "gray",
                "context": req.context or "",
            }
        )
        try:
            # LLM이 준 응답을 JSON 파싱
            data = json.loads(result_text)
            if not isinstance(data, list):
                data = [str(result_text)]
        except Exception:
            data = [str(result_text)]

        return {"ok": True, "recommendations": data}
    except Exception as e:
        return {"ok": False, "error": str(e)}
