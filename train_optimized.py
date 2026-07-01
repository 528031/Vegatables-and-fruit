"""原数据集优化训练 —— yolo11n + 增强增强（适配 6GB 显存）python train_optimized.py --resume
用法:
  python train_optimized.py                   从头开始训练
  python train_optimized.py --resume          断点续训
使用完整 datasets_detect/ 数据集，针对性提升复杂场景 Recall
"""
import sys
import shutil
from pathlib import Path
import torch

BASE_DIR = Path(__file__).parent
DATA_YAML = BASE_DIR / "datasets_detect" / "dataset.yaml"
RUNS_DIR = BASE_DIR / "runs" / "detect" / "produce_detect_opt"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="从断点继续训练")
    args = parser.parse_args()

    print("=" * 60)
    print("  原数据集优化训练 —— yolo11n + 增强增强")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("[ERROR] CUDA 不可用!")
        return

    gpu = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    print(f"GPU: {gpu} ({vram:.1f} GB)")

    if not DATA_YAML.exists():
        print(f"[ERROR] 数据集不存在: {DATA_YAML}")
        return

    from ultralytics import YOLO

    if args.resume:
        last_pt = RUNS_DIR / "weights" / "last.pt"
        if last_pt.exists():
            print(f"[RESUME] 加载断点: {last_pt}")
            model = YOLO(str(last_pt))
        else:
            print(f"[WARN] 未找到断点, 从头开始")
            model = YOLO("yolo11n.pt")
    else:
        model = YOLO("yolo11n.pt")

    print(f"\n[CONFIG] model=yolo11n, batch=32, imgsz=416, epochs=80")
    print(f"[DATA] 完整数据集 (~272k 张)")
    print(f"[AUG] hsv_v=0.5, mixup=0.30, copy_paste=0.3, per-class NMS\n")

    results = model.train(
        data=str(DATA_YAML),
        epochs=80,
        batch=16,                 # 6GB 安全值（yolo11n, 416, 实测稳定）
        imgsz=416,
        device=0,
        workers=4,                 # Windows 下多进程不稳定，4 比较安全
        patience=15,              # 15 轮无提升早停
        resume=args.resume,
        optimizer="AdamW",
        lr0=5e-4,              # 降低学习率，防止梯度爆炸
        lrf=1e-2,
        momentum=0.937,
        weight_decay=5e-4,
        warmup_epochs=3,
        warmup_momentum=0.8,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # === 增强增强：多物体场景 ===
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.5,                # 更大亮度扰动
        degrees=15.0,
        translate=0.2,
        scale=0.7,
        shear=5.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.30,              # ↑ 从 0.10→0.30，更多混合多物体训练样本
        copy_paste=0.3,          # ↑ 从 0.1→0.3，更多物体粘贴场景
        cos_lr=True,
        close_mosaic=10,         # 提前关闭 mosaic，避免 NaN
        amp=True,
        cache=False,             # 关掉 RAM 缓存，272k 张图系统内存扛不住
        name="produce_detect_opt",
        exist_ok=True,
        verbose=True,
        seed=42,
        val=True,
        save=True,
        save_period=5,
        plots=True,
    )

    # 保存模型
    best_path = RUNS_DIR / "weights" / "best.pt"
    dst_path = BASE_DIR / "model" / "produce_detect_opt.pt"
    if best_path.exists():
        shutil.copy2(best_path, dst_path)
        print(f"\n[SAVE] 模型已保存: {dst_path}")

    # 导出 ONNX
    print("\n[EXPORT] 导出 ONNX...")
    model.export(format="onnx", imgsz=416, opset=12, simplify=True)

    onnx_src = RUNS_DIR / "weights" / "best.onnx"
    onnx_dst = BASE_DIR / "model" / "produce_detect_opt.onnx"
    if onnx_src.exists():
        shutil.copy2(onnx_src, onnx_dst)
        print(f"[SAVE] ONNX 已保存: {onnx_dst}")

    print("\n" + "=" * 60)
    print("  优化训练完成！")
    print(f"  模型: {dst_path}")
    print(f"  建议: python eval_detect.py --model model/produce_detect_opt.onnx")
    print("=" * 60)


if __name__ == "__main__":
    main()
