from ultralytics import YOLO
import yaml
import os
from collections import Counter

# ==================== CONFIGURATION ====================
MODEL_BASE = "yolov8m.pt"  # start from pretrained
DATASET_YAML = "roadmap1.v2i.yolov8/data.yaml"  # dataset yaml
EPOCHS = 200       # long training for better accuracy
IMG_SIZE = 640
BATCH_SIZE = 8
RUN_NAME = "poker_finetune"
SAVE_MODEL_PATH = "poker_model.pt"

# ==================== OPTIONAL: Dataset Quality Check ====================


# ==================== TRAINING ====================
print("\n🚀 Starting fine-tuning...")
model = YOLO(MODEL_BASE)

model.train(
    data=DATASET_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    name=RUN_NAME,
    exist_ok=True,
    patience=30,           # stop early if no improvement
    optimizer="AdamW",     # better convergence
    lr0=0.001,             # lower LR for fine-tuning
    lrf=0.0005,
    momentum=0.98,
    weight_decay=0.0005,
    warmup_epochs=5,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=15,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0005,
    flipud=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.2,
    copy_paste=0.5,
    dropout=0.2,
    val=True  # keep validation to track accuracy
)

# ==================== SAVE FINAL MODEL ====================
model.save(SAVE_MODEL_PATH)
print(f"\n✅ Model saved to {SAVE_MODEL_PATH}")