from ultralytics import YOLO
from transformers import CLIPProcessor, CLIPModel
from config.paths import MODEL_GENERAL, MODEL_FIRE, device

def load_models():
    """Load YOLO and CLIP models (call this from your main app)."""
    yolo_general = YOLO(MODEL_GENERAL)
    yolo_fire = YOLO(MODEL_FIRE)

    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    return yolo_general, yolo_fire, clip_model, processor
