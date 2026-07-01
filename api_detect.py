import os
import sys
import json
import time
import logging
from datetime import datetime
from pathlib import Path

from PIL import Image
import io
import numpy as np
import cv2python

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# ==================== 日志 ====================
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ==================== 加载模型 ====================
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "produce_detect.onnx"

sys.path.insert(0, str(BASE_DIR))
from utils.inference import load_onnx, detect as onnx_detect

_model_loaded = False


def init_model():
    global _model_loaded
    if _model_loaded:
        return
    logger.info(f"Loading ONNX model: {MODEL_PATH}")
    # 优先加载 produce_detect_n.onnx（本地），否则用 produce_detect.onnx（云端）
    if load_onnx(None):
        _model_loaded = True
        logger.info("Model loaded successfully")
    else:
        logger.error("Failed to load ONNX model!")


# ==================== FastAPI App ====================
app = FastAPI(
    title="蔬果检测识别系统 v3.0",
    version="3.0.0",
    docs_url=None,
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 反馈图片静态目录
FEEDBACK_IMAGE_DIR = BASE_DIR / "feedback_images"
FEEDBACK_IMAGE_DIR.mkdir(exist_ok=True)
# 直接路由服务反馈图片
@app.get("/feedback_images/{filename}")
async def get_feedback_image(filename: str):
    file_path = FEEDBACK_IMAGE_DIR / filename
    if not file_path.exists():
        raise HTTPException(404, "Image not found")
    return FileResponse(str(file_path))

request_count = 0
success_count = 0
fail_count = 0
start_time = time.time()


@app.on_event("startup")
async def startup():
    init_model()


@app.get("/health")
async def health():
    return {
        "status": "ok" if _model_loaded else "model_not_loaded",
        "uptime_seconds": int(time.time() - start_time),
        "model": "YOLOv11 (ONNX)",
        "request_count": request_count,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(..., description="蔬果图片 JPG/PNG")):
    global request_count, success_count, fail_count
    request_count += 1

    if not file.content_type or not file.content_type.startswith("image/"):
        fail_count += 1
        raise HTTPException(400, "Please upload an image file")

    try:
        contents = await file.read()
        if len(contents) > 20 * 1024 * 1024:
            raise HTTPException(400, "Image too large (>20MB)")

        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            img_pil = Image.open(io.BytesIO(contents)).convert("RGB")
            img = np.array(img_pil)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    except Exception as e:
        fail_count += 1
        raise HTTPException(400, f"Image decode failed: {e}")

    result = onnx_detect(img)
    if result["code"] == 0:
        success_count += 1
        logger.info(f"Detection: {result['data']['detections']}")
    else:
        fail_count += 1

    return result


# ==================== 反馈存储 ====================
FEEDBACK_FILE = BASE_DIR / "feedback.json"


def _load_feedback():
    if FEEDBACK_FILE.exists():
        try:
            with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def _save_feedback(data):
    records = _load_feedback()
    records.append(data)
    with open(FEEDBACK_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


@app.post("/feedback")
async def submit_feedback(
    accuracy: str = Form(...),
    remark: str = Form(""),
    image: UploadFile = File(None),
    detections: str = Form("[]"),
    totalCount: str = Form("0"),
):
    try:
        # 保存图片
        image_url = ""
        if image and image.filename:
            ext = Path(image.filename).suffix or ".jpg"
            filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(4).hex()}{ext}"
            img_path = FEEDBACK_IMAGE_DIR / filename
            contents = await image.read()
            img_path.write_bytes(contents)
            image_url = f"/feedback_images/{filename}"

        data = {
            "accuracy": accuracy,
            "remark": remark,
            "detections": json.loads(detections),
            "totalCount": int(totalCount),
            "image_url": image_url,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        _save_feedback(data)
        logger.info(f"Feedback received: {accuracy}")
        return {"code": 0, "message": "反馈已记录，感谢您的帮助！"}
    except Exception as e:
        logger.error(f"Feedback save failed: {e}")
        return {"code": -1, "message": f"反馈提交失败: {e}"}


@app.get("/feedback")
async def list_feedback():
    records = _load_feedback()
    return {"code": 0, "total": len(records), "data": records}


@app.get("/admin/feedback")
async def admin_feedback():
    """开发者后台：以 HTML 表格展示所有用户反馈"""
    records = _load_feedback()

    # 统计（支持中英文两种格式）
    total = len(records)
    accurate = sum(1 for r in records if r.get("accuracy") in ("准确", "accurate"))
    partial = sum(1 for r in records if r.get("accuracy") in ("部分准确", "partial"))
    inaccurate = sum(1 for r in records if r.get("accuracy") in ("不准确", "inaccurate"))
    other = total - accurate - partial - inaccurate

    rows = ""
    acc_map = {"accurate": "准确", "partial": "部分准确", "inaccurate": "不准确"}
    for i, r in enumerate(reversed(records), 1):
        acc = r.get("accuracy", "")
        acc_display = acc_map.get(acc, acc)
        remark = r.get("remark", "").strip()
        time = r.get("time", "")
        img_url = r.get("image_url", "")
        dets = r.get("detections", [])
        det_summary = ", ".join(f"{d.get('class','?')}({d.get('confidence',0):.2f})" for d in dets[:5])
        if len(dets) > 5:
            det_summary += f"... 共{len(dets)}个"
        img_cell = f'<a href="{img_url}" target="_blank"><img src="{img_url}" class="thumb"></a>' if img_url else '<span style="color:#ccc">无</span>'
        rows += f"""<tr>
            <td>{i}</td>
            <td>{img_cell}</td>
            <td>{time}</td>
            <td><span class="badge badge-{acc}">{acc_display}</span></td>
            <td>{remark if remark else '-'}</td>
            <td style="font-size:12px;color:#666">{det_summary}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>反馈管理 - 蔬果检测系统</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: -apple-system, sans-serif; background: #f5f5f5; padding: 20px; }}
.header {{ max-width: 1200px; margin: 0 auto 20px; }}
.header h1 {{ font-size: 24px; color: #333; }}
.stats {{ display: flex; gap: 15px; margin: 15px 0; }}
.stat-card {{ flex:1; background: #fff; border-radius: 10px; padding: 15px 20px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }}
.stat-card .num {{ font-size: 28px; font-weight: bold; }}
.stat-card .label {{ font-size: 13px; color: #999; margin-top: 4px; }}
.stat-card.green .num {{ color: #4CAF50; }}
.stat-card.orange .num {{ color: #FF9800; }}
.stat-card.red .num {{ color: #f44336; }}
.stat-card.blue .num {{ color: #2196F3; }}
table {{ width: 100%; max-width: 1200px; margin: 0 auto; background: #fff; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,.06); border-collapse: collapse; overflow: hidden; }}
th {{ background: #4CAF50; color: #fff; padding: 12px 15px; text-align: left; font-size: 13px; }}
td {{ padding: 10px 15px; border-bottom: 1px solid #eee; font-size: 13px; }}
tr:hover {{ background: #f9f9f9; }}
.badge {{ display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 12px; }}
.badge-准确 {{ background: #e8f5e9; color: #2e7d32; }}
.badge-部分准确 {{ background: #fff3e0; color: #e65100; }}
.badge-不准确 {{ background: #ffebee; color: #c62828; }}
.thumb {{ width: 60px; height: 60px; object-fit: cover; border-radius: 6px; border: 1px solid #eee; cursor: pointer; transition: transform .2s; }}
.thumb:hover {{ transform: scale(3); z-index: 10; position: relative; }}
.footer {{ text-align: center; margin-top: 20px; color: #999; font-size: 13px; }}
</style>
</head>
<body>
<div class="header">
    <h1>📊 用户反馈管理</h1>
    <div class="stats">
        <div class="stat-card blue"><div class="num">{total}</div><div class="label">总反馈数</div></div>
        <div class="stat-card green"><div class="num">{accurate}</div><div class="label">👍 准确</div></div>
        <div class="stat-card orange"><div class="num">{partial}</div><div class="label">🤔 部分准确</div></div>
        <div class="stat-card red"><div class="num">{inaccurate}</div><div class="label">👎 不准确</div></div>
        <div class="stat-card"><div class="num" style="color:#999">{other}</div><div class="label">未评价</div></div>
    </div>
</div>
<table>
<thead><tr><th>#</th><th>图片</th><th>时间</th><th>准确度</th><th>备注</th><th>检测结果</th></tr></thead>
<tbody>{rows}</tbody>
</table>
<div class="footer">蔬果检测识别系统 v3.0 &middot; 反馈数据实时查看</div>
</body>
</html>"""
    return HTMLResponse(content=html, status_code=200)


@app.get("/")
async def root():
    return {
        "service": "蔬果检测识别系统 v3.0",
        "endpoints": {
            "predict": "POST /predict",
            "feedback": "POST /feedback",
            "health": "GET /health",
        }
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    logger.info("=" * 50)
    logger.info("  蔬果检测识别系统 v3.0 启动中...")
    logger.info(f"  Model: {MODEL_PATH}")
    logger.info(f"  Port: {port}")
    logger.info("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=port)
