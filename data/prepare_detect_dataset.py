"""prepare_detect_dataset.py v3.0 — 适配实际数据集结构
datasets located at: d:\PyCharm 2025.3.1\Vegatables-backend\dataset\
"""

import os
import re
import json
import yaml
import shutil
import random
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

# ==================== 路径配置 ====================
BASE_DIR = Path(__file__).parent.parent
DS_DIR = BASE_DIR / "dataset"           # 所有数据集根目录
OUT_DIR = BASE_DIR / "datasets_detect"  # 整合输出

random.seed(42)

# ==================== 统一 68 类（34蔬果 × fresh/rotten）====================
# fmt: class_id: (english_id, produce_name, is_rotten)
UNIFIED_CLASSES = [
    ("apple_fresh",       "apple",        False),
    ("apple_rotten",      "apple",        True),
    ("banana_fresh",      "banana",       False),
    ("banana_rotten",     "banana",       True),
    ("orange_fresh",      "orange",       False),
    ("orange_rotten",     "orange",       True),
    ("tomato_fresh",      "tomato",       False),
    ("tomato_rotten",     "tomato",       True),
    ("potato_fresh",      "potato",       False),
    ("potato_rotten",     "potato",       True),
    ("cucumber_fresh",    "cucumber",     False),
    ("cucumber_rotten",   "cucumber",     True),
    ("carrot_fresh",      "carrot",       False),
    ("carrot_rotten",     "carrot",       True),
    ("bell_pepper_fresh", "bell_pepper",  False),
    ("bell_pepper_rotten","bell_pepper",  True),
    ("strawberry_fresh",  "strawberry",   False),
    ("strawberry_rotten", "strawberry",   True),
    ("grape_fresh",       "grape",        False),
    ("grape_rotten",      "grape",        True),
    ("mango_fresh",       "mango",        False),
    ("mango_rotten",      "mango",        True),
    ("peach_fresh",       "peach",        False),
    ("peach_rotten",      "peach",        True),
    ("pear_fresh",        "pear",         False),
    ("pear_rotten",       "pear",         True),
    ("lemon_fresh",       "lemon",        False),
    ("lemon_rotten",      "lemon",        True),
    ("broccoli_fresh",    "broccoli",     False),
    ("broccoli_rotten",   "broccoli",     True),
    ("onion_fresh",       "onion",        False),
    ("onion_rotten",      "onion",        True),
    ("cabbage_fresh",     "cabbage",      False),
    ("cabbage_rotten",    "cabbage",      True),
    ("eggplant_fresh",    "eggplant",     False),
    ("eggplant_rotten",   "eggplant",     True),
    ("garlic_fresh",      "garlic",       False),
    ("garlic_rotten",     "garlic",       True),
    ("ginger_fresh",      "ginger",       False),
    ("ginger_rotten",     "ginger",       True),
    ("watermelon_fresh",  "watermelon",   False),
    ("watermelon_rotten", "watermelon",   True),
    ("pineapple_fresh",   "pineapple",    False),
    ("pineapple_rotten",  "pineapple",    True),
    ("kiwi_fresh",        "kiwi",         False),
    ("kiwi_rotten",       "kiwi",         True),
    ("avocado_fresh",     "avocado",      False),
    ("avocado_rotten",    "avocado",      True),
    ("pomegranate_fresh", "pomegranate",  False),
    ("pomegranate_rotten","pomegranate",  True),
    ("plum_fresh",        "plum",         False),
    ("plum_rotten",       "plum",         True),
    ("cherry_fresh",      "cherry",       False),
    ("cherry_rotten",     "cherry",       True),
    ("cantaloupe_fresh",  "cantaloupe",   False),
    ("cantaloupe_rotten", "cantaloupe",   True),
    ("papaya_fresh",      "papaya",       False),
    ("papaya_rotten",     "papaya",       True),
    ("cauliflower_fresh", "cauliflower",  False),
    ("cauliflower_rotten","cauliflower",  True),
    ("pumpkin_fresh",     "pumpkin",      False),
    ("pumpkin_rotten",    "pumpkin",      True),
    ("radish_fresh",      "radish",       False),
    ("radish_rotten",     "radish",       True),
    ("celery_fresh",      "celery",       False),
    ("celery_rotten",     "celery",       True),
    ("corn_fresh",        "corn",         False),
    ("corn_rotten",       "corn",         True),
]
NUM_CLASSES = len(UNIFIED_CLASSES)

# 快速查找：base_name → fresh_class_id
NAME2FRESH = {c[1]: i for i, c in enumerate(UNIFIED_CLASSES) if not c[2]}


def find_cls_id(produce, rotten=False):
    """produce: 如 'apple' 或 'bell_pepper'; rotten: True=腐败"""
    key = produce.lower().replace(" ", "_").replace("-", "_")
    if key in NAME2FRESH:
        return NAME2FRESH[key] + (1 if rotten else 0)
    for nm, fid in NAME2FRESH.items():
        if nm in key or key in nm:
            return fid + (1 if rotten else 0)
    return None


# ==================== 名称映射 (源数据集用名 → 统一名) ====================
NAME_ALIAS = {
    # Freshness44
    "apple": "apple", "apples": "apple",
    "banana": "banana", "bananas": "banana",
    "orange": "orange", "oranges": "orange",
    "tomato": "tomato", "tomatoes": "tomato",
    "potato": "potato", "potatoes": "potato",
    "cucumber": "cucumber",
    "carrot": "carrot", "carrots": "carrot",
    "bellpepper": "bell_pepper", "bell_pepper": "bell_pepper",
    "capsicum": "bell_pepper", "chilli": "bell_pepper",
    "strawberry": "strawberry", "strawberries": "strawberry",
    "grape": "grape", "grapes": "grape",
    "mango": "mango", "mangoes": "mango",
    "peach": "peach", "peaches": "peach",
    "pear": "pear", "pears": "pear",
    "lemon": "lemon", "lemons": "lemon",
    "broccoli": "broccoli",
    "onion": "onion", "onions": "onion",
    "cabbage": "cabbage",
    "eggplant": "eggplant", "brinjal": "eggplant",
    "garlic": "garlic",
    "ginger": "ginger",
    "watermelon": "watermelon",
    "pineapple": "pineapple", "pineapples": "pineapple",
    "kiwi": "kiwi", "kiwifruit": "kiwi",
    "avocado": "avocado",
    "pomegranate": "pomegranate",
    "plum": "plum",
    "cherry": "cherry", "cherries": "cherry",
    "cantaloupe": "cantaloupe", "melon": "cantaloupe", "hami_melon": "cantaloupe",
    "papaya": "papaya",
    "cauliflower": "cauliflower",
    "pumpkin": "pumpkin",
    "radish": "radish", "raddish": "radish",
    "celery": "celery",
    "corn": "corn", "maize": "corn",
    # FV40 / YOLOv4 special
    "limon": "lemon",
    "water_melon": "watermelon",
    "pera": "pear", "pear_": "pear",
    "pitaya": "kiwi",           # 火龙果 → kiwi (近似)
    "blueberries": "plum",      # 蓝莓 → plum (近似)
    "bitter_gourd": "cucumber",
    "bottle_gourd": "cucumber",
    "guava": "pear",            # 番石榴 → pear (近似)
    "jujube": "plum",           # 枣 → plum (近似)
    "kaki": "peach",            # 柿子 → peach (近似)
    "lime": "lemon",            # 青柠 → lemon
    "raspberry": "strawberry",  # 覆盆子 → strawberry
    "blackberry": "grape",     # 黑莓 → grape
    "chili": "bell_pepper",
    "bean": "celery",
    "pepper": "bell_pepper",
    # 63kinds extras
    "almond": "avocado",        # 杏仁 → avocado (近似坚果)
    "apricot": "peach",         # 杏 → peach
    "artichoke": "cabbage",     # 洋蓟 → cabbage
    "asparagus": "celery",      # 芦笋 → celery
    "tofu": "garlic",           # skip
    "brussels_sprouts": "cabbage",
    "cayenne": "bell_pepper",
    "chickpea": "corn",
    "clementine": "orange",
    "coconut": "avocado",
    "date": "plum",
    "fig": "kiwi",
    "gourd": "pumpkin",
    "green_bean": "celery",
    "green_onion": "onion",
    "lettuce": "cabbage",
    "mandarin": "orange",
    "mushroom": "garlic",       # 蘑菇(无此类别) → garlic
    "pea": "corn",
    "persimmon": "peach",
    "pickle": "cucumber",
    "prune": "plum",
    "sweet_potato": "potato",
    "turnip": "radish",
    "zucchini": "cucumber",
    "nectarine": "peach",
}


def resolve_name(raw):
    """raw→统一名, 不区分大小写/下划线"""
    k = raw.lower().strip().replace(" ", "_").replace("-", "_")
    k = re.sub(r'_\d+$', '', k)
    if k in NAME_ALIAS:
        return NAME_ALIAS[k]
    for a, v in NAME_ALIAS.items():
        if a in k or k in a:
            return v
    return None


# ==================== 工具函数 ====================
def mkdirs():
    for s in ["train", "val", "test"]:
        (OUT_DIR / "images" / s).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / s).mkdir(parents=True, exist_ok=True)


def write_yolo(lbl_path, cls_id, xc, yc, bw, bh):
    with open(lbl_path, "a") as f:
        f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")


def list_images(d):
    return sorted([f for f in os.listdir(d) if f.lower().endswith(('.jpg','.jpeg','.png','.bmp'))])


def copy_to_split(imgs, src_dir, cls_id, prefix, img_out, lbl_out, stats, full_box=True):
    """将一批图片拷贝到输出目录并生成 YOLO 标签"""
    for fname in imgs:
        src_path = os.path.join(src_dir, fname)
        dst_stem = f"{prefix}_{fname}"
        dst_img = img_out / dst_stem
        shutil.copy2(src_path, dst_img)
        write_yolo(lbl_out / f"{prefix}_{Path(fname).stem}.txt", cls_id, 0.5, 0.5, 1.0, 1.0)
    return len(imgs)


def split_copy(imgs, src_dir, cls_id, prefix, stats, full_box=True):
    """随机 80/10/10 拆分 + 拷贝"""
    random.shuffle(imgs)
    n = len(imgs)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    parts = [("train", imgs[:n_train]), ("val", imgs[n_train:n_train+n_val]),
             ("test", imgs[n_train+n_val:])]
    for sp, lst in parts:
        if not lst:
            continue
        copy_to_split(lst, src_dir, cls_id, prefix,
                      OUT_DIR / "images" / sp,
                      OUT_DIR / "labels" / sp, stats, full_box)
        stats.images[sp] += len(lst)
    return stats


class Stats:
    def __init__(self):
        self.images = {"train": 0, "val": 0, "test": 0}
        self.skipped = 0


_st = Stats()


# ====================================================================
#                   数据集处理器
# ====================================================================

def proc_freshness44():
    """Freshness44: 44 个文件夹 Apple_Fresh/Apple_Rotten/... """
    root = DS_DIR / "Freshness44" / "Freshness44"
    if not root.exists():
        print("[SKIP] Freshness44")
        return
    print("\n[Freshness44] 22蔬果 × fresh/rotten")
    for folder in sorted(os.listdir(root)):
        fp = root / folder
        if not fp.is_dir():
            continue
        low = folder.lower()
        if low.endswith("_fresh"):
            rotten = False
            raw = folder.rsplit("_Fresh", 1)[0]
        elif low.endswith("_rotten"):
            rotten = True
            raw = folder.rsplit("_Rotten", 1)[0]
        else:
            continue
        produce = resolve_name(raw)
        if produce is None:
            _st.skipped += 1
            continue
        cid = find_cls_id(produce, rotten)
        if cid is None:
            _st.skipped += 1
            continue
        imgs = list_images(str(fp))
        split_copy(imgs, str(fp), cid, f"f44_{folder}", _st, full_box=True)
    print(f"  OK (skipped={_st.skipped})")


def proc_fruitvision():
    """FruitVision: Fruits Original/{fruit}/{Fresh,Rotten,Formalin-mixed}/"""
    root = DS_DIR / "FruitVision" / "FruitVision A Benchmark Dataset for Fresh, Rotten, and Formalin-mixed Fruit Detection"
    orig = root / "Fruits Original"
    if not orig.exists():
        print("[SKIP] FruitVision (Fruits Original not found)")
        return
    print("\n[FruitVision] 5种水果 × fresh/rotten (formalin→rotten)")
    for fruit_dir in sorted(os.listdir(str(orig))):
        fp = orig / fruit_dir
        if not fp.is_dir():
            continue
        produce = resolve_name(fruit_dir)
        if produce is None:
            _st.skipped += 1
            continue
        for cond in os.listdir(str(fp)):
            cpath = fp / cond
            if not cpath.is_dir():
                continue
            c_low = cond.lower()
            if c_low == "fresh":
                rotten = False
            elif c_low in ("rotten", "formalin-mixed"):
                rotten = True
            else:
                continue
            cid = find_cls_id(produce, rotten)
            if cid is None:
                continue
            imgs = list_images(str(cpath))
            split_copy(imgs, str(cpath), cid, f"fv_{fruit_dir}_{cond}", _st, full_box=True)
    print(f"  OK")


def proc_fv40():
    """FV40: 4 个子数据集，均为 images/ + labels/ YOLO 格式"""
    base = DS_DIR / "FV40" / "Dataset_under continuous update"
    if not base.exists():
        print("[SKIP] FV40")
        return
    print("\n[FV40]")

    subsets = [
        # (name, path_to_dataset_folder, class_map_dict or None)
        ("13kind", base / "13 kinds of fruits" / "13 kinds of fruits",
         {0:"lemon", 1:"watermelon", 2:"pear", 3:"banana", 4:"orange",
          5:"grape", 6:"apple", 7:"pineapple", 8:"plum", 9:"cantaloupe",
          10:"peach", 11:"kiwi", 12:"strawberry"}),
        ("Fruits6", base / "Apple, Grapes, Pineapple, Orange, Banana, and Watermelon" / "Fruits-detection",
         {0:"apple", 1:"banana", 2:"grape", 3:"orange", 4:"pineapple", 5:"watermelon"}),
        ("63kind", base / "63 kinds of fruits" / "LVIS_Fruits_And_Vegetables",
         {0:"almond", 1:"apple", 2:"apricot", 3:"artichoke", 4:"asparagus",
          5:"avocado", 6:"banana", 7:"tofu", 8:"bell_pepper", 9:"blackberry",
          10:"blueberry", 11:"broccoli", 12:"brussels_sprouts", 13:"cantaloupe", 14:"carrot",
          15:"cauliflower", 16:"pepper", 17:"celery", 18:"cherry", 19:"chickpea",
          20:"chilli", 21:"clementine", 22:"coconut", 23:"corn", 24:"cucumber",
          25:"date", 26:"eggplant", 27:"fig", 28:"garlic", 29:"ginger",
          30:"strawberry", 31:"gourd", 32:"grape", 33:"green_bean", 34:"green_onion",
          35:"tomato", 36:"kiwi", 37:"lemon", 38:"lettuce", 39:"lime",
          40:"mandarin", 41:"melon", 42:"mushroom", 43:"onion", 44:"orange",
          45:"papaya", 46:"pea", 47:"peach", 48:"pear", 49:"persimmon",
          50:"pickle", 51:"pineapple", 52:"potato", 53:"prune", 54:"pumpkin",
          55:"radish", 56:"raspberry", 57:"strawberry", 58:"sweet_potato", 59:"tomato",
          60:"turnip", 61:"watermelon", 62:"zucchini"}),
    ]

    for name, root_p, cls_map in subsets:
        if not root_p.exists():
            continue
        img_d = root_p / "images"
        lbl_d = root_p / "labels"
        if not img_d.exists() or not lbl_d.exists():
            continue
        imgs_all = list_images(str(img_d))
        if not imgs_all:
            continue
        print(f"  {name}: {len(imgs_all)} images, {len(list(lbl_d.glob('*.txt')))} labels")
        for fname in tqdm(sorted(imgs_all), desc=f"    {name}"):
            stem = Path(fname).stem
            lbl_file = lbl_d / f"{stem}.txt"
            if not lbl_file.exists():
                continue
            with open(lbl_file) as f:
                lines = f.readlines()
            if not lines:
                continue
            new_lines = []
            for ln in lines:
                p = ln.strip().split()
                if len(p) < 5:
                    continue
                orig = int(p[0])
                if cls_map and orig in cls_map:
                    produce = resolve_name(cls_map[orig])
                else:
                    produce = None
                if produce is None:
                    continue
                # FV40 都是新鲜蔬果
                cid = find_cls_id(produce, rotten=False)
                if cid is None:
                    continue
                new_lines.append(f"{cid} {p[1]} {p[2]} {p[3]} {p[4]}")
            if not new_lines:
                continue
            src_img = img_d / fname
            dst_name = f"f40_{name}_{fname}"
            # 80% train, 20% val
            if random.random() < 0.8:
                sp = "train"
            else:
                sp = "val"
            shutil.copy2(str(src_img), str(OUT_DIR / "images" / sp / dst_name))
            with open(OUT_DIR / "labels" / sp / f"f40_{name}_{stem}.txt", "w") as f:
                f.write("\n".join(new_lines))
            _st.images[sp] += 1
    print(f"  OK")


def proc_minneapple():
    """MinneApple: mask→bbox; train/val → train/test → train/val"""
    root = DS_DIR / "minneApple" / "detection"
    if not root.exists():
        print("[SKIP] MinneApple")
        return
    print("\n[MinneApple] 苹果弱光数据集 (mask→bbox)")

    apple_cid = find_cls_id("apple", rotten=False)

    for src_sp, tgt_sp in [("train", "train"), ("test", "val")]:
        img_d = root / src_sp / "images"
        mask_d = root / src_sp / "masks"
        if not img_d.exists():
            continue
        has_masks = mask_d.exists()
        pngs = list(img_d.glob("*.png"))
        for png in tqdm(pngs, desc=f"  {src_sp}->{tgt_sp}"):
            img = cv2.imread(str(png))
            if img is None:
                continue
            h, w = img.shape[:2]
            dst_img = OUT_DIR / "images" / tgt_sp / f"ma_{png.name}"
            dst_lbl = OUT_DIR / "labels" / tgt_sp / f"ma_{png.stem}.txt"
            shutil.copy2(str(png), str(dst_img))

            if has_masks:
                mask_path = mask_d / f"{png.stem}.png"
                if mask_path.exists():
                    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    if mask is not None:
                        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        any_box = False
                        for cnt in contours:
                            if cv2.contourArea(cnt) < 50:
                                continue
                            x, y, bw, bh = cv2.boundingRect(cnt)
                            if bw * bh / (w * h) < 0.001:
                                continue
                            write_yolo(dst_lbl, apple_cid,
                                       (x+bw/2)/w, (y+bh/2)/h, bw/w, bh/h)
                            any_box = True
                        if not any_box:
                            continue
            else:
                write_yolo(dst_lbl, apple_cid, 0.5, 0.5, 1.0, 1.0)
            _st.images[tgt_sp] += 1
    print(f"  OK")


def proc_yolov4():
    """YOLOv4: obj/ 含 jpg+txt, YOLO 格式, 14 类"""
    obj_dir = DS_DIR / "YOLOv4" / "archive" / "obj (1)" / "obj"
    if not obj_dir.exists():
        print("[SKIP] YOLOv4")
        return
    print("\n[YOLOv4] 14类蔬果检测（有袋/无袋）")

    # 从文件名推断类别映射
    # label 内容是 class_id xc yc w h，class_id 来自 Darknet 标注
    # 文件名格式: CLASSID_INDEX_PRODUCT_CONDITION.jpg
    # 我们直接用文件名推断产品名
    veg_from_file = {}
    for f in obj_dir.glob("*.jpg"):
        parts = f.stem.split("_")
        if len(parts) >= 3:
            prod = parts[2].lower()
            veg_from_file[f.stem] = resolve_name(prod)

    jpgs = sorted(obj_dir.glob("*.jpg"))
    for jpg in tqdm(jpgs, desc="  YOLOv4"):
        stem = jpg.stem
        lbl = obj_dir / f"{stem}.txt"
        if not lbl.exists():
            continue
        produce = veg_from_file.get(stem)
        if produce is None:
            continue
        cid = find_cls_id(produce, rotten=False)
        if cid is None:
            continue
        with open(lbl) as f:
            lines = f.readlines()
        new_lines = []
        for ln in lines:
            p = ln.strip().split()
            if len(p) < 5:
                continue
            new_lines.append(f"{cid} {p[1]} {p[2]} {p[3]} {p[4]}")
        if not new_lines:
            continue
        sp = "train" if random.random() < 0.8 else "val"
        shutil.copy2(str(jpg), str(OUT_DIR / "images" / sp / f"yv4_{jpg.name}"))
        with open(OUT_DIR / "labels" / sp / f"yv4_{stem}.txt", "w") as f:
            f.write("\n".join(new_lines))
        _st.images[sp] += 1
    print(f"  OK")


def proc_vegetables():
    """旧的 Vegatables 15 类，分类格式 → 包装为检测格式"""
    root = DS_DIR / "Vegatables" / "Vegetable Images"
    if not root.exists():
        print("[SKIP] Vegatables")
        return
    print("\n[Vegatables] 旧15类蔬菜")

    class_aliases = {
        "bean": "celery", "bitter_gourd": "cucumber", "bottle_gourd": "cucumber",
        "brinjal": "eggplant", "broccoli": "broccoli", "cabbage": "cabbage",
        "capsicum": "bell_pepper", "carrot": "carrot", "cauliflower": "cauliflower",
        "cucumber": "cucumber", "papaya": "papaya", "potato": "potato",
        "pumpkin": "pumpkin", "radish": "radish", "tomato": "tomato",
    }

    for split, target_split in [("train", "train"), ("validation", "val"), ("test", "test")]:
        sp_dir = root / split
        if not sp_dir.exists():
            continue
        for cls_name in os.listdir(str(sp_dir)):
            cp = sp_dir / cls_name
            if not cp.is_dir():
                continue
            produce = class_aliases.get(cls_name.lower())
            if produce is None:
                continue
            cid = find_cls_id(produce, rotten=False)
            if cid is None:
                continue
            imgs = list_images(str(cp))
            if not imgs:
                continue
            copy_to_split(imgs, str(cp), cid, f"veg_{cls_name}",
                          OUT_DIR / "images" / target_split,
                          OUT_DIR / "labels" / target_split, _st, full_box=True)
            _st.images[target_split] += len(imgs)
    print(f"  OK")


def proc_fruits360():
    """Fruits-360: 144 类文件夹，分类格式 → 包装为检测"""
    training = DS_DIR / "Fruit360" / "archive" / "fruits-360_original-size" / "fruits-360-original-size" / "Training"
    if not training.exists():
        print("[SKIP] Fruits-360 Training")
        return
    print("\n[Fruits-360] 144类文件夹 → 检测格式")

    for folder in sorted(os.listdir(str(training))):
        fp = training / folder
        if not fp.is_dir():
            continue
        produce = resolve_name(folder)
        if produce is None:
            _st.skipped += 1
            continue
        cid = find_cls_id(produce, rotten=False)
        if cid is None:
            _st.skipped += 1
            continue
        imgs = list_images(str(fp))
        if len(imgs) < 20:
            continue
        split_copy(imgs, str(fp), cid, f"f360_{folder[:20]}", _st, full_box=True)
    print(f"  OK (skipped={_st.skipped})")


# ==================== 弱光增强 ====================
def gen_lowlight():
    try:
        import albumentations as A
    except ImportError:
        print("[WARN] albumentations 未安装，跳过弱光合成")
        return
    print("\n[LowLight] 合成弱光训练图...")
    t = A.Compose([
        A.RandomBrightnessContrast(brightness_limit=(-0.5, -0.1), contrast_limit=(-0.3, 0.1), p=1.0),
        A.RandomGamma(gamma_limit=(50, 120), p=0.7),
    ])
    img_d = OUT_DIR / "images" / "train"
    lbl_d = OUT_DIR / "labels" / "train"
    all_imgs = list(img_d.glob("*.jpg")) + list(img_d.glob("*.png"))
    cnt = 0
    for p in tqdm(all_imgs, desc="  合成中"):
        im = cv2.imread(str(p))
        if im is None:
            continue
        aug = t(image=im)["image"]
        out = img_d / f"low_{p.name}"
        cv2.imwrite(str(out), aug)
        ls = lbl_d / f"{p.stem}.txt"
        if ls.exists():
            shutil.copy2(str(ls), str(lbl_d / f"low_{p.stem}.txt"))
            cnt += 1
    _st.images["train"] += cnt
    print(f"  生成 {cnt} 张弱光图")


# ==================== 输出 ====================
def gen_config():
    names = [c[0] for c in UNIFIED_CLASSES]
    yml = {
        "path": str(OUT_DIR),
        "train": str(OUT_DIR / "images" / "train"),
        "val": str(OUT_DIR / "images" / "val"),
        "test": str(OUT_DIR / "images" / "test"),
        "nc": NUM_CLASSES,
        "names": names,
    }
    (OUT_DIR / "dataset.yaml").write_text(yaml.dump(yml, allow_unicode=True), encoding="utf-8")

    info = {
        "num_classes": NUM_CLASSES,
        "classes": {str(i): list(c) for i, c in enumerate(UNIFIED_CLASSES)},
        "veg_name_map": {c[1]: c[1] for c in UNIFIED_CLASSES if not c[2]},
    }
    (OUT_DIR / "class_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def verify():
    print("\n[VERIFY]")
    for sp in ["train", "val", "test"]:
        i_s = {f.stem for f in (OUT_DIR / "images" / sp).glob("*")}
        l_s = {f.stem for f in (OUT_DIR / "labels" / sp).glob("*.txt")}
        print(f"  {sp}: {len(i_s)} images, {len(l_s)} labels, missing={len(i_s - l_s)}")


# ==================== main ====================
if __name__ == "__main__":
    print("=" * 60)
    print(f"  蔬果检测数据集整合 v3.0  ({NUM_CLASSES}类)")
    print("=" * 60)
    mkdirs()
    proc_freshness44()
    proc_fruitvision()
    proc_fv40()
    proc_minneapple()
    proc_yolov4()
    proc_vegetables()
    proc_fruits360()
    gen_lowlight()
    gen_config()
    verify()
    t = sum(_st.images.values())
    print(f"\n[DONE] {t} images | train={_st.images['train']} val={_st.images['val']} test={_st.images['test']}")
    print(f"[NEXT] python train_detect.py --mode train")
