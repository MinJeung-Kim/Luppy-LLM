from typing import Any, Dict, List
import httpx
from cachetools import TTLCache
from src.core.config import settings

_cache = TTLCache(maxsize=512, ttl=120)


class UnsplashClient:
    BASE_URL = "https://api.unsplash.com"

    def __init__(self, client: httpx.AsyncClient | None = None):
        self._client = client or httpx.AsyncClient(timeout=settings.request_timeout)

    async def search(
        self, query: str, per_page: int | None = None
    ) -> List[Dict[str, Any]]:
        if not settings.unsplash_key:
            return []
        key = f"unsplash:{query}:{per_page or settings.unsplash_per_page}"
        if key in _cache:
            return _cache[key]

        headers = {
            "Accept-Version": "v1",
            "Authorization": f"Client-ID {settings.unsplash_key}",
        }
        params = {
            "query": query,
            "per_page": per_page or settings.unsplash_per_page,
            "orientation": "squarish",
        }
        try:
            r = await self._client.get(
                f"{self.BASE_URL}/search/photos", headers=headers, params=params
            )
            r.raise_for_status()
            data = r.json()
            results = []
            for item in data.get("results", []):
                urls = item.get("urls", {})
                results.append(
                    {
                        "id": item.get("id"),
                        "alt": item.get("alt_description"),
                        "urls": {
                            k: urls.get(k)
                            for k in ("thumb", "small", "regular", "full")
                        },
                        "user": {
                            "name": item.get("user", {}).get("name"),
                            "link": item.get("user", {}).get("links", {}).get("html"),
                        },
                    }
                )
            _cache[key] = results
            return results
        except Exception:
            return []
