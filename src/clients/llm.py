from typing import List
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from src.core.config import settings
import json

_prompt = ChatPromptTemplate.from_template(
    """당신은 시각적 UI 어시스턴트입니다.
사용자가 {shape} 도형을 그렸습니다. 색상은 {color}, 문맥은 "{context}"입니다.
구체적이고 매력적인 영어 '이미지 주제' 3개를 JSON 배열만으로 반환하세요.
다른 텍스트 없이 오직 JSON 배열만 반환하세요.
예: ["sunset", "waves", "forest"]

응답:"""
)


class LLMClient:
    def __init__(self):
        self._llm = ChatOllama(
            model=settings.llm_model, temperature=settings.llm_temperature
        )

    async def suggest_topics(
        self, shape: str, color: str, context: str = ""
    ) -> List[str]:
        messages = _prompt.format_messages(shape=shape, color=color, context=context)
        out = await self._llm.ainvoke(messages)
        raw = getattr(out, "content", out)
        try:
            # JSON 블록에서 추출 시도
            if "```json" in raw:
                json_start = raw.find("```json") + 7
                json_end = raw.find("```", json_start)
                raw = raw[json_start:json_end].strip()
            elif "[" in raw and "]" in raw:
                # JSON 배열 부분만 추출
                start = raw.find("[")
                end = raw.rfind("]") + 1
                raw = raw[start:end]

            topics = json.loads(raw)
            topics = [str(t).strip() for t in topics if t]
            return topics[:3] or ["nature", "abstract", "art"]
        except Exception:
            # 대안적 파싱 시도
            if '"' in raw:
                import re

                matches = re.findall(r'"([^"]+)"', raw)
                if matches:
                    return matches[:3]

            return ["nature", "abstract", "art"]
