import json
import logging
from pathlib import Path
import cv2
import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent

_session = None
_input_name = None
_output_name = None

CLASS_INFO = None
VEG_NAME_MAP = {}
CLASS_DETAILS = []


def _load_class_info():
    global CLASS_INFO, VEG_NAME_MAP, CLASS_DETAILS
    if CLASS_INFO is not None:
        return

    path = BASE_DIR / "datasets_detect" / "class_info.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            CLASS_INFO = json.load(f)
        VEG_NAME_MAP = CLASS_INFO.get("veg_name_map", {})
        CLASS_DETAILS = CLASS_INFO.get("classes", {})
    else:
        logger.warning("class_info.json not found, using defaults")


def load_onnx(model_path=None):
    global _session, _input_name, _output_name

    if model_path is None:
        # 优先加载本地训练模型（produce_detect_n），否则加载云端模型（produce_detect）
        local_path = str(BASE_DIR / "model" / "produce_detect_n.onnx")
        cloud_path = str(BASE_DIR / "model" / "produce_detect.onnx")
        model_path = local_path if Path(local_path).exists() else cloud_path

    if not Path(model_path).exists():
        logger.error(f"ONNX model not found: {model_path}")
        return False

    try:
        import onnxruntime as ort

        providers = [
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
        _session = ort.InferenceSession(model_path, providers=providers)
        _input_name = _session.get_inputs()[0].name
        _output_name = _session.get_outputs()[0].name
        logger.info(f"[ONNX] Loaded: {model_path}, provider: {_session.get_providers()[0]}")
        _load_class_info()
        return True
    except ImportError:
        logger.error("onnxruntime not installed!")
        return False
    except Exception as e:
        logger.error(f"[ONNX] Failed to load: {e}")
        return False


def _letterbox(img, new_shape=640, color=(114, 114, 114)):
    shape = img.shape[:2]
    r = min(new_shape / shape[0], new_shape / shape[1])
    ratio = r, r
    new_unpad = int(shape[1] * r), int(shape[0] * r)
    # 强制调整到 new_shape，填充偶数差异
    dw = new_shape - new_unpad[0]
    dh = new_shape - new_unpad[1]
    top = dh // 2
    bottom = dh - top
    left = dw // 2
    right = dw - left

    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (left, top)


def _preprocess(image, imgsz=None):
    if imgsz is None and _session is not None:
        # 自动从模型获取输入尺寸
        input_shape = _session.get_inputs()[0].shape
        imgsz = input_shape[2] if len(input_shape) == 4 else 640
    if imgsz is None:
        imgsz = 640
    img, ratio, pad = _letterbox(image, imgsz)
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    return img[None, ...], ratio, pad, image.shape[:2]


def _postprocess(predictions, ratio, pad, orig_shape, conf_thres=0.25, iou_thres=0.45):
    # ONNX 输出: (1, 4+num_classes, num_detections) → 转置为 (num_detections, 4+num_classes)
    preds = predictions[0].T  # (3549, 72)

    boxes, scores, class_ids = [], [], []
    for pred in preds:
        cls_scores = pred[4:]
        max_cls_score = np.max(cls_scores)
        max_cls_idx = np.argmax(cls_scores)

        if max_cls_score < conf_thres:
            continue

        cx, cy, w, h = pred[0], pred[1], pred[2], pred[3]

        img_h, img_w = orig_shape
        r_w, r_h = ratio
        pad_w, pad_h = pad

        cx = (cx - pad_w) / r_w
        cy = (cy - pad_h) / r_h
        w = w / r_w
        h = h / r_h

        x1 = max(0, int(cx - w / 2))
        y1 = max(0, int(cy - h / 2))
        x2 = min(img_w, int(cx + w / 2))
        y2 = min(img_h, int(cy + h / 2))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([x1, y1, x2, y2])
        scores.append(float(max_cls_score))
        class_ids.append(int(max_cls_idx))

    if not boxes:
        return [], [], []

    # 逐类 NMS：不同类别的框不互相抑制
    final_boxes, final_scores, final_classes = [], [], []
    unique_classes = set(class_ids)
    for cls_id in unique_classes:
        cls_indices = [i for i, c in enumerate(class_ids) if c == cls_id]
        cls_boxes = [boxes[i] for i in cls_indices]
        cls_scores = [scores[i] for i in cls_indices]
        cls_ids = [class_ids[i] for i in cls_indices]

        indices = cv2.dnn.NMSBoxes(cls_boxes, cls_scores, conf_thres, iou_thres)
        if len(indices) == 0:
            continue

        for i in indices.flatten():
            final_boxes.append(cls_boxes[i])
            final_scores.append(cls_scores[i])
            final_classes.append(cls_ids[i])

    return final_boxes, final_scores, final_classes


def _parse_class_name(class_id):
    _load_class_info()
    cls_str = str(class_id)
    if cls_str in CLASS_DETAILS:
        en_name, cn_name, is_rotten = CLASS_DETAILS[cls_str]
    else:
        en_name = f"class_{class_id}"
        cn_name = f"品类{class_id}"
        is_rotten = False

    base_name = en_name.replace("_fresh", "").replace("_rotten", "")
    return base_name, is_rotten, cn_name


def _aggregate_detections(boxes, scores, class_ids):
    groups = {}
    all_items = []
    for b, s, cid in zip(boxes, scores, class_ids):
        base_name, is_rotten, cn_name = _parse_class_name(cid)
        key = (base_name, is_rotten)
        if key not in groups:
            groups[key] = {"count": 0, "max_conf": 0.0, "cn_name": cn_name}
        groups[key]["count"] += 1
        groups[key]["max_conf"] = max(groups[key]["max_conf"], s)

        # 记录每个检测框的详细信息（用于前端可视化）
        all_items.append({
            "class": base_name,
            "name": cn_name,
            "rotten": is_rotten,
            "confidence": round(s, 4),
            "bbox": [int(b[0]), int(b[1]), int(b[2]), int(b[3])],
        })

    result = []
    for (base_name, is_rotten), info in groups.items():
        result.append({
            "class": base_name,
            "name": info["cn_name"],
            "count": info["count"],
            "rotten": is_rotten,
            "confidence": round(info["max_conf"], 4),
        })
    return result, all_items


def detect(image, conf_thres=0.15, iou_thres=0.6):
    if _session is None:
        logger.error("ONNX model not loaded!")
        return {"code": -1, "message": "Model not loaded", "data": {"detections": []}}

    if isinstance(image, str):
        img = cv2.imread(image)
    elif isinstance(image, bytes):
        nparr = np.frombuffer(image, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        img = image

    if img is None:
        return {"code": -1, "message": "Invalid image", "data": {"detections": []}}

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_tensor, ratio, pad, orig_shape = _preprocess(img_rgb)

    outputs = _session.run([_output_name], {_input_name: input_tensor.astype(np.float32)})
    boxes, scores, class_ids = _postprocess(outputs[0], ratio, pad, orig_shape,
                                              conf_thres, iou_thres)

    detections, items = _aggregate_detections(boxes, scores, class_ids)

    total_count = sum(d["count"] for d in detections)

    return {
        "code": 0,
        "message": "success",
        "data": {
            "detections": detections,
            "items": items,
            "total": total_count,
        }
    }
