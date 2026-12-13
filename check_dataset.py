"""
合併前檢查：公開資料集 + 自己拍的資料能不能安全合併。

用法（在 yolo 資料夾裡執行）：
  python check_dataset.py
  python check_dataset.py --public public_dataset --own dataset

它會：
  1. 自動讀 public_dataset/data.yaml 的 names，判斷類別順序
     （不用再手動貼 names 給別人看，也不用自己改 PUBLIC_CLASS_MAP）
  2. 統計公開 / 自己兩邊 train、val 的 awake、drowsy 數量
  3. 抓缺標籤、標籤格式錯誤、座標超出 0~1、兩類數量差太多
  4. 最後印出「可以合併」或「先修哪幾項」
     第一版可以先只用公開資料集跑通流程：自己拍的還沒拍、張數還不夠，
     或兩類比例差比較多，只會列為提醒，不會擋下合併。
     真正擋下來的只有類別對應不了（例如只有疲乏、沒有清醒）這類問題。

不需要安裝任何套件，Python 3 內建功能就夠。
"""

import argparse
import os
import re
import sys
from collections import Counter

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 公開資料集常見的類別名稱 -> 我們的 0=awake、1=drowsy
AWAKE_WORDS = {"awake", "alert", "open", "eyes_open", "eye_open", "normal",
               "not_drowsy", "non_drowsy", "active"}
DROWSY_WORDS = {"drowsy", "sleepy", "closed", "eyes_closed", "eye_closed",
                "fatigue", "fatigued", "tired", "microsleep", "asleep"}


def parse_names(yaml_path):
    """從 data.yaml 解析 names，支援 list 和 dict 兩種寫法，不依賴 PyYAML。"""
    if not os.path.isfile(yaml_path):
        return None
    with open(yaml_path, encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # names: ['awake', 'drowsy']  或  names: [awake, drowsy]
    m = re.search(r"^names\s*:\s*\[(.*?)\]", text, re.M | re.S)
    if m:
        items = [s.strip().strip("'\"") for s in m.group(1).split(",")]
        return [s for s in items if s]

    # names:\n  0: awake\n  1: drowsy
    m = re.search(r"^names\s*:\s*\n((?:[ \t]+.*\n?)+)", text, re.M)
    if m:
        pairs = {}
        for line in m.group(1).splitlines():
            mm = re.match(r"\s*(\d+)\s*:\s*['\"]?([^'\"#]+?)['\"]?\s*$", line)
            if mm:
                pairs[int(mm.group(1))] = mm.group(2).strip()
        if pairs:
            return [pairs.get(i, f"class_{i}") for i in range(max(pairs) + 1)]

    # names:\n  - awake\n  - drowsy
    m = re.search(r"^names\s*:\s*\n((?:[ \t]+-\s*.*\n?)+)", text, re.M)
    if m:
        return [re.sub(r"^\s*-\s*['\"]?|['\"]?\s*$", "", line).strip()
                for line in m.group(1).splitlines() if line.strip()]
    return None


def infer_class_map(names):
    """回傳 ({公開id: 我們的id或None}, [無法判斷的類別名稱])。"""
    mapping, unknown = {}, []
    for idx, name in enumerate(names or []):
        key = re.sub(r"[\s\-]+", "_", name.strip().lower())
        if key in AWAKE_WORDS:
            mapping[idx] = 0
        elif key in DROWSY_WORDS:
            mapping[idx] = 1
        else:
            mapping[idx] = None
            unknown.append(name)
    return mapping, unknown


def find_split_dirs(root):
    """支援 train/images 與 images/train 兩種結構；valid 視為 val。"""
    result = {}
    for split, aliases in (("train", ["train"]), ("val", ["valid", "val"]),
                           ("test", ["test"])):
        for alias in aliases:
            for img_dir, lbl_dir in (
                    (os.path.join(root, alias, "images"),
                     os.path.join(root, alias, "labels")),
                    (os.path.join(root, "images", alias),
                     os.path.join(root, "labels", alias))):
                if os.path.isdir(img_dir):
                    result[split] = (img_dir, lbl_dir)
                    break
            if split in result:
                break
    return result


def scan(root, class_map):
    """統計一個資料集。class_map 把原始 id 對到 0/1，None 表示丟掉。"""
    stats = {"splits": {}, "missing_label": 0, "bad_lines": 0,
             "dropped_labels": 0}
    for split, (img_dir, lbl_dir) in find_split_dirs(root).items():
        counts = Counter()
        images = [f for f in os.listdir(img_dir)
                  if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        for fname in images:
            label_path = os.path.join(
                lbl_dir, os.path.splitext(fname)[0] + ".txt")
            if not os.path.isfile(label_path):
                stats["missing_label"] += 1
                continue
            with open(label_path, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.split()
                    if not parts:
                        continue
                    if len(parts) != 5:
                        stats["bad_lines"] += 1
                        continue
                    try:
                        cid = int(float(parts[0]))
                        coords = [float(x) for x in parts[1:]]
                    except ValueError:
                        stats["bad_lines"] += 1
                        continue
                    if any(c < 0 or c > 1 for c in coords):
                        stats["bad_lines"] += 1
                        continue
                    mapped = class_map.get(cid)
                    if mapped is None:
                        stats["dropped_labels"] += 1
                    else:
                        counts[mapped] += 1
        stats["splits"][split] = {"images": len(images),
                                  "awake": counts[0], "drowsy": counts[1]}
    return stats


def report(title, stats):
    print(f"\n[{title}]")
    if not stats["splits"]:
        print("  找不到 train/val 資料夾（確認解壓後的資料夾結構）")
        return 0, 0
    total_a = total_d = 0
    for split in ("train", "val", "test"):
        s = stats["splits"].get(split)
        if s:
            note = "（test 不會被合併，留著當最後驗證）" if split == "test" else ""
            print(f"  {split:5s} 圖片 {s['images']:5d} 張｜"
                  f"awake 標籤 {s['awake']:5d}｜drowsy 標籤 {s['drowsy']:5d}{note}")
            if split != "test":
                total_a += s["awake"]
                total_d += s["drowsy"]
    if stats["missing_label"]:
        print(f"  ⚠ {stats['missing_label']} 張圖片沒有對應標籤（合併時會被跳過）")
    if stats["bad_lines"]:
        print(f"  ⚠ {stats['bad_lines']} 行標籤格式錯誤或座標超出 0~1（會被跳過）")
    if stats["dropped_labels"]:
        print(f"  ⚠ {stats['dropped_labels']} 個標籤屬於無法對應的類別（會被丟掉）")
    return total_a, total_d


def main():
    ap = argparse.ArgumentParser(description="合併前檢查 YOLO 資料集")
    ap.add_argument("--public", default="public_dataset")
    ap.add_argument("--own", default="dataset")
    args = ap.parse_args()

    problems = []   # 擋下合併的問題（類別學反、缺一類等）
    warnings = []   # 可以先跑第一版、之後再補的提醒

    # --- 公開資料集 ---
    public_map = {}
    if os.path.isdir(args.public):
        names = parse_names(os.path.join(args.public, "data.yaml"))
        if names:
            public_map, unknown = infer_class_map(names)
            print(f"公開資料集 names 順序：{names}")
            print(f"自動對應到我們的類別：{public_map}（0=awake、1=drowsy）")
            if set(v for v in public_map.values() if v is not None) != {0, 1}:
                problems.append(
                    f"公開資料集沒有同時包含 awake 和 drowsy 兩類"
                    f"（讀到的類別是 {names}），這份不能單獨訓練，"
                    "請改下載 awake/drowsy 兩類的資料集")
            elif unknown:
                warnings.append(
                    f"公開資料集有看不懂的類別 {unknown}，合併時會被丟掉，"
                    "awake/drowsy 兩類本身沒問題，可以先跑")
        else:
            problems.append(
                f"{args.public}/data.yaml 讀不到 names，無法自動判斷類別順序")
        pub_a, pub_d = report("公開資料集", scan(args.public, public_map))
    else:
        print(f"找不到 {args.public} 資料夾，先下載並解壓公開資料集。")
        problems.append("公開資料集還沒放好")
        pub_a = pub_d = 0

    # --- 自己拍的（capture_frames.py 固定 0=awake、1=drowsy）---
    if os.path.isdir(args.own):
        own_a, own_d = report("自己拍的資料", scan(args.own, {0: 0, 1: 1}))
        if own_a < 200 or own_d < 200:
            warnings.append(
                f"自己拍的還不夠（awake {own_a}、drowsy {own_d}，建議每類 200–300 張），"
                "第一版可以先跑，補拍後再重新合併訓練")
    else:
        print(f"\n找不到 {args.own} 資料夾（自己拍的還沒拍）。")
        warnings.append(
            "自己拍的還沒拍：第一版先只用公開資料集跑通流程沒問題，"
            "之後補拍每類 200–300 張再重新合併訓練，展示時才認得你")
        own_a = own_d = 0

    # --- 合併後比例 ---
    total_a, total_d = pub_a + own_a, pub_d + own_d
    print(f"\n合併後預估：awake {total_a}、drowsy {total_d}")
    if total_a and total_d:
        ratio = max(total_a, total_d) / min(total_a, total_d)
        if ratio > 1.5:
            less = "awake" if total_a < total_d else "drowsy"
            warnings.append(
                f"兩類數量差 {ratio:.1f} 倍，第一版可以先跑，"
                f"之後補拍 {less} 讓比例接近 1:1，模型才不會偏心")

    if warnings:
        print("\n提醒（不擋合併）：")
        for w in warnings:
            print(f"   - {w}")
    print()
    if problems:
        print("❌ 先修這幾項再合併：")
        for p in problems:
            print(f"   - {p}")
        return 2
    if own_a == 0 and own_d == 0:
        print("✅ 可以合併了（第一版只用公開資料集）：直接跑 python merge_datasets.py"
              "（它會自動用上面的類別對應，不用手動改）")
    else:
        print("✅ 可以合併了：直接跑 python merge_datasets.py"
              "（它會自動用上面的類別對應，不用手動改）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
