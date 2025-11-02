import torch
import os

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"

# Relative model paths (place your models in the models/ directory)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_GENERAL = os.path.join(BASE_DIR, "models", "best150.pt")
MODEL_FIRE = os.path.join(BASE_DIR, "models", "best.pt")
