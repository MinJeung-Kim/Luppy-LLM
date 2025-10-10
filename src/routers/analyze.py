from fastapi import APIRouter, UploadFile, File, Form, Depends
from typing import Optional
from src.services.image_analyzer import ImageAnalyzer
from src.services.suggest import SuggestService
from src.clients.llm import LLMClient
from src.clients.unsplash import UnsplashClient
from src.models.dto import AnalyzeResponse

router = APIRouter()


def get_services() -> SuggestService:
    return SuggestService(LLMClient(), UnsplashClient())


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_image(
    file: UploadFile = File(...),
    hint: Optional[str] = Form(None),
    analyzer: ImageAnalyzer = Depends(ImageAnalyzer),
    svc: SuggestService = Depends(get_services),
):
    content = await file.read()
    arr = await analyzer.load_array(content)
    shape = await analyzer.detect_shape(arr)
    color = await analyzer.dominant_color(arr)

    result = await svc.suggest_images(shape=shape, color=color, context=hint or "")
    return AnalyzeResponse(
        ok=True,
        shape=shape,
        color=color,
        topics=result["topics"],
        images=result["images"],
    )
