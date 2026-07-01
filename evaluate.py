"""评估云端训练的 YOLOv11l 模型
在 PyCharm 中直接右键 -> Run 即可运行
"""
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent

# 优先用 cloud_model 中的最佳模型
# 按优先级查找: best (3).pt > produce_detect_cloud.pt > best.pt
model_path = BASE_DIR / "cloud_model" / "best (4).pt"
if not model_path.exists():
    model_path = BASE_DIR / "cloud_model" / "produce_detect_cloud.pt"
if not model_path.exists():
    model_path = BASE_DIR / "cloud_model" / "best.pt"
if not model_path.exists():
    print(f"[ERROR] 未找到云端模型: {model_path}")
    exit(1)

data_yaml = BASE_DIR / "datasets_detect" / "dataset.yaml"
if not data_yaml.exists():
    print(f"[ERROR] 数据集不存在: {data_yaml}")
    exit(1)

model = YOLO(str(model_path))
print(f"模型: {model_path}")
print(f"数据集: {data_yaml}")

results = model.val(
    data=str(data_yaml),
    split="val",
    batch=2,        # 本地 6GB 显存只能 batch=2
    imgsz=640,      # 云端训练用的 imgsz=640
    workers=0,
    device=0,
)

print("\n" + "=" * 60)
print("  云端模型评估结果 (YOLOv11l)")
print("=" * 60)
print(f"  mAP50:    {results.box.map50:.4f}")
print(f"  mAP50-95: {results.box.map:.4f}")
print(f"  Precision: {results.box.mp:.4f}")
print(f"  Recall:    {results.box.mr:.4f}")
print("=" * 60)
