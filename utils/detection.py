import cv2
import torch
import collections
from PIL import Image
from config.paths import device
from utils.privacy import blur_faces

def vision_language_filter(crops, text_query, processor, clip_model):
    """CLIP similarity between crops and text query."""
    scores = []
    for crop in crops:
        if crop is None or crop.size == 0:
            scores.append(0)
            continue
        inputs = processor(
            text=[text_query],
            images=Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)),
            return_tensors="pt",
            padding=True
        ).to(device)
        with torch.no_grad():
            outputs = clip_model(**inputs)
            logits_per_image = outputs.logits_per_image
            similarity = logits_per_image.softmax(dim=1).item()
        scores.append(similarity)
    return scores


def process_frame(frame, query_text, blur_privacy, conf_threshold, detection_mode,
                  yolo_general, yolo_fire, processor, clip_model):
    """Process video frame using YOLO + CLIP."""
    annotated_frame = frame.copy()
    crops, detections = [], []
    class_counter = collections.Counter()

    model = yolo_general if detection_mode == "Fight / Loitering / Person" else yolo_fire
    results = model(frame)

    for det in results[0].boxes.data.tolist():
        x1, y1, x2, y2, conf, cls = det
        conf = float(conf)
        if conf < conf_threshold:
            continue
        cls = int(cls)
        cls_name = model.names[cls]

        crop = frame[int(y1):int(y2), int(x1):int(x2)]
        crops.append(crop)
        detections.append((int(x1), int(y1), int(x2), int(y2), conf, cls_name))
        class_counter[cls_name] += 1

    similarities = vision_language_filter(crops, query_text, processor, clip_model) if query_text else [1.0] * len(crops)

    alerts = []
    for i, (x1, y1, x2, y2, conf, cls_name) in enumerate(detections):
        score = similarities[i]
        color = (0, 255, 0)
        label = f"{cls_name} ({conf:.2f})"

        if score > 0.6 and query_text:
            color = (0, 0, 255)
            label += f" | match:{score:.2f}"
            alerts.append(f"⚠️ '{query_text}' detected in {cls_name}")

        if detection_mode == "Fire & Smoke" and cls_name.lower() in ["fire", "smoke"]:
            color = (255, 0, 0)
            alerts.append(f"🔥 Fire/Smoke Detected ({cls_name})")

        if detection_mode == "Fight / Loitering / Person" and "fight" in cls_name.lower():
            color = (255, 165, 0)
            alerts.append(f"🥊 Fight Detected ({cls_name})")

        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if blur_privacy:
        annotated_frame = blur_faces(annotated_frame)

    return annotated_frame, alerts, class_counter
