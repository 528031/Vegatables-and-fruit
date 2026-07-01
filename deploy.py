"""
部署脚本：将 cloud_model/best.pt 导出 ONNX + 生成 class_info.json
在 PyCharm 中右键 -> Run 运行
"""
from pathlib import Path
from ultralytics import YOLO
import json
import shutil

BASE = Path(__file__).parent

# ==================== 1. 导出 ONNX ====================
print("=" * 50)
print("  部署新模型 (YOLOv11l, 55类)")
print("=" * 50)

model_path = BASE / "cloud_model" / "best (4).pt"
if not model_path.exists():
    print(f"[ERROR] 模型不存在: {model_path}")
    exit(1)

print(f"加载模型: {model_path}")
model = YOLO(str(model_path))
print(f"类别数: {len(model.names)}")

# 导出 ONNX
print("\n导出 ONNX...")
onnx_path = model.export(format="onnx", imgsz=640, opset=12, dynamic=False, half=False)
print(f"ONNX 导出完成: {onnx_path}")

# 复制到 model/produce_detect.onnx
target_dir = BASE / "model"
target_dir.mkdir(exist_ok=True)
target_onnx = target_dir / "produce_detect.onnx"
shutil.copy2(str(onnx_path), str(target_onnx))
print(f"已复制到: {target_onnx}")

# ==================== 2. 生成 class_info.json ====================
cn_names = {
    "apple": "苹果", "banana": "香蕉", "orange": "橙子", "tomato": "番茄",
    "potato": "土豆", "cucumber": "黄瓜", "carrot": "胡萝卜", "bell_pepper": "甜椒",
    "strawberry": "草莓", "grape": "葡萄", "mango": "芒果", "peach": "桃子",
    "pear": "梨", "lemon": "柠檬", "broccoli": "西兰花", "allium": "葱",
    "cabbage": "卷心菜", "eggplant": "茄子", "ginger": "生姜",
    "watermelon": "西瓜", "pineapple": "菠萝", "kiwi": "猕猴桃",
    "avocado": "牛油果", "pomegranate": "石榴", "plum": "李子",
    "cherry": "樱桃", "cantaloupe": "哈密瓜", "papaya": "木瓜",
    "cauliflower": "花椰菜", "pumpkin": "南瓜", "radish": "萝卜",
    "celery": "芹菜", "bean": "豆角", "peanut_shell": "花生壳",
}

veg_name_map = {}
classes_dict = {}
for i, en_name in model.names.items():
    base = en_name.replace("_fresh", "").replace("_rotten", "")
    is_rotten = en_name.endswith("_rotten")
    cn = cn_names.get(base, base)
    veg_name_map[base] = cn
    classes_dict[str(i)] = [en_name, cn, is_rotten]

class_info = {"veg_name_map": veg_name_map, "classes": classes_dict}

class_info_path = BASE / "datasets_detect" / "class_info.json"
with open(class_info_path, "w", encoding="utf-8") as f:
    json.dump(class_info, f, ensure_ascii=False, indent=2)

print(f"\nclass_info.json 已生成: {class_info_path}")
print(f"  共 {len(classes_dict)} 类")

# ==================== 3. 完成 ====================
print("\n" + "=" * 50)
print("  部署完成！")
print(f"  ONNX: {target_onnx}")
print(f"  class_info: {class_info_path}")
print("=" * 50)

# 检查文件大小
size_mb = target_onnx.stat().st_size / (1024 * 1024)
print(f"  模型大小: {size_mb:.1f} MB")
