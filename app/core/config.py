from pydantic import BaseModel
import os

class Settings(BaseModel):
    PROJECT_NAME: str = "Real-Time Deep Learning Vision & Perception Service"
    VERSION: str = "1.0.0"
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", 8000))
    CONFIDENCE_THRESHOLD: float = 0.50
    IOU_THRESHOLD: float = 0.45
    TARGET_IMAGE_SIZE: int = 640

settings = Settings()
