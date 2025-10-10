from typing import Dict, Any, List
from src.clients.unsplash import UnsplashClient
from src.clients.llm import LLMClient


class SuggestService:
    def __init__(self, llm: LLMClient, unsplash: UnsplashClient):
        self.llm = llm
        self.unsplash = unsplash

    async def suggest_images(
        self, shape: str, color: str, context: str = ""
    ) -> Dict[str, Any]:
        topics = await self.llm.suggest_topics(shape, color, context)
        images: List[Dict[str, Any]] = []
        for t in topics:
            topic_images = await self.unsplash.search(t)
            images.extend(topic_images)
        return {"topics": topics, "images": images}
