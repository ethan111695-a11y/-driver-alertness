"""
把「網路公開資料集」和「自己拍的資料集」合併成一份 YOLO 資料集。

用法：
  1. 從 Roboflow 下載 YOLO 格式資料集，解壓後改名為 public_dataset
     （支援 train/valid/images 與 images/train 兩種常見結構）
  2. 用 capture_frames.py 自己拍的資料放在 dataset/
  3. python merge_datasets.py
     結果輸出到 merged_dataset/，並自動產生 merged_dataset/data.yaml

類別對應（重要）：
  程式會自動讀 public_dataset/data.yaml 的 names，依「名稱」對應到
  我們的 0=awake、1=drowsy，不用再手動改 PUBLIC_CLASS_MAP，
  也不用把 names 順序貼給別人確認。
  若 names 裡找不到 awake / drowsy（或常見同義詞），程式會直接停下來
  並印出它讀到的 names，避免把清醒和疲乏學反了還不知道。
"""

import os
import re
import shutil
import sys

PUBLIC_DIR = "public_dataset"   # 下載解壓後的公開資料集資料夾
OWN_DIR = "dataset"             # capture_frames.py 拍的自己資料
OUT_DIR = "merged_dataset"

# 自己的照片在 train 裡複製幾份（oversampling）。
# 公開資料約 4,135 張標籤、自己的只有 400 張（不到一成），
# 不加權的話模型幾乎只學公開資料，還是認不得本人和自己的鏡頭角度。
# train 複製 3 份後，自己的照片約占 train 兩成；val 不複製，
# 保留誠實的驗證（mAP 才不會被重複照片灌水）。
OWN_TRAIN_REPEAT = 3

# None = 自動依 public_dataset/data.yaml 的 names 對應（建議）
# 只有自動對應失敗、且你很確定順序時，才手動改成例如 {0: 1, 1: 0}
PUBLIC_CLASS_MAP = None

# 公開資料集常見的類別寫法 -> 我們的 class id（0=awake, 1=drowsy）
NAME_ALIASES = {
    "awake": 0, "alert": 0, "non-drowsy": 0, "nondrowsy": 0,
    "not_drowsy": 0, "not-drowsy": 0, "eyes_open": 0, "open": 0,
    "drowsy": 1, "sleepy": 1, "fatigue": 1, "fatigued": 1,
    "tired": 1, "eyes_closed": 1, "closed": 1,
}


def read_public_names(root):
    """從 data.yaml 讀 names，支援 [a, b]、- a、0: a 三種寫法（不需 PyYAML）。"""
    for fname in ("data.yaml", "data.yml"):
        path = os.path.join(root, fname)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        m = re.search(r"^names:\s*\[(.*?)\]", text, re.M | re.S)
        if m:
            return [n.strip().strip("'\"") for n in m.group(1).split(",") if n.strip()]
        m = re.search(r"^names:\s*\n((?:[ \t]+.*\n?)+)", text, re.M)
        if m:
            names = []
            for line in m.group(1).splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("-"):
                    names.append(line[1:].strip().strip("'\""))
                elif ":" in line:
                    idx, name = line.split(":", 1)
                    idx = int(idx.strip())
                    while len(names) <= idx:
                        names.append("")
                    names[idx] = name.strip().strip("'\"")
            return names
    return None


def build_public_class_map(root):
    if PUBLIC_CLASS_MAP is not None:
        print(f"使用手動 PUBLIC_CLASS_MAP：{PUBLIC_CLASS_MAP}")
        return PUBLIC_CLASS_MAP
    names = read_public_names(root)
    if not names:
        sys.exit(f"找不到 {root}/data.yaml 的 names，無法確認類別順序，已停止合併。\n"
                 "請確認公開資料集已解壓成 public_dataset，且裡面有 data.yaml。")
    class_map, found = {}, set()
    for idx, name in enumerate(names):
        target = NAME_ALIASES.get(name.strip().lower())
        class_map[idx] = target  # 不認得的類別 -> None，合併時丟掉
        if target is not None:
            found.add(target)
    print(f"公開資料集 names = {names}")
    print(f"自動對應（公開 id -> 我們的 id，0=awake, 1=drowsy）：{class_map}")
    if found != {0, 1}:
        sys.exit("names 裡找不到完整的 awake / drowsy，已停止合併，避免學反。\n"
                 "把上面印出的 names 貼給小黃，我幫你確認對應方式。")
    return class_map


def find_split_dirs(root):
    """回傳 {split: (images_dir, labels_dir)}，支援兩種常見結構。"""
    result = {}
    for split, aliases in (("train", ["train"]), ("val", ["valid", "val"])):
        for alias in aliases:
            a = (os.path.join(root, alias, "images"),
                 os.path.join(root, alias, "labels"))
            b = (os.path.join(root, "images", alias),
                 os.path.join(root, "labels", alias))
            if os.path.isdir(a[0]):
                result[split] = a
                break
            if os.path.isdir(b[0]):
                result[split] = b
                break
    return result


def valid_box(parts):
    try:
        x, y, w, h = (float(v) for v in parts[1:5])
    except ValueError:
        return False
    return 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1


def copy_split(src_root, prefix, class_map, counts, train_repeat=1):
    skipped = 0
    for split, (img_dir, lbl_dir) in find_split_dirs(src_root).items():
        out_img = os.path.join(OUT_DIR, "images", split)
        out_lbl = os.path.join(OUT_DIR, "labels", split)
        os.makedirs(out_img, exist_ok=True)
        os.makedirs(out_lbl, exist_ok=True)
        for fname in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(fname)
            label_path = os.path.join(lbl_dir, stem + ".txt")
            if not os.path.exists(label_path):
                skipped += 1
                continue
            lines, mapped_ids = [], []
            with open(label_path, encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) != 5 or not valid_box(parts):
                        skipped += 1
                        continue
                    mapped = class_map.get(int(parts[0]))
                    if mapped is None:
                        continue
                    lines.append(" ".join([str(mapped)] + parts[1:]))
                    mapped_ids.append(mapped)
            if not lines:
                continue
            # 只有 train 可以複製加權；val 永遠只放一份
            repeat = train_repeat if split == "train" else 1
            for r in range(repeat):
                suffix = "" if r == 0 else f"_r{r + 1}"
                new_stem = f"{prefix}_{stem}{suffix}"
                shutil.copy(os.path.join(img_dir, fname),
                            os.path.join(out_img, new_stem + ext))
                with open(os.path.join(out_lbl, new_stem + ".txt"),
                          "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                for mapped in mapped_ids:
                    counts[(split, mapped)] = counts.get((split, mapped), 0) + 1
    return skipped


def main():
    # 先確認公開類別對應沒問題，再動輸出資料夾
    public_map = build_public_class_map(PUBLIC_DIR) if os.path.isdir(PUBLIC_DIR) else None

    # 清掉上次的合併結果，避免舊圖殘留混進這次訓練
    if os.path.basename(os.path.abspath(OUT_DIR)) == "merged_dataset" and os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)

    counts = {}
    if public_map is not None:
        skipped = copy_split(PUBLIC_DIR, "public", public_map, counts)
        if skipped:
            print(f"公開資料：跳過 {skipped} 個無標籤或座標不合法的項目")
    else:
        print(f"找不到 {PUBLIC_DIR}，只合併自己的資料。")
    if os.path.isdir(OWN_DIR):
        copy_split(OWN_DIR, "own", {0: 0, 1: 1}, counts,
                   train_repeat=OWN_TRAIN_REPEAT)
        print(f"自己的照片：train 已複製 {OWN_TRAIN_REPEAT} 份加權"
              "（val 不複製，驗證保持誠實）")
    else:
        print(f"找不到 {OWN_DIR}，只合併公開資料。")

    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("train: images/train\nval: images/val\nnames:\n  0: awake\n  1: drowsy\n")

    total = {0: 0, 1: 0}
    for split in ("train", "val"):
        a, d = counts.get((split, 0), 0), counts.get((split, 1), 0)
        total[0] += a
        total[1] += d
        print(f"{split}: awake={a}、drowsy={d}")
    print(f"合併完成 -> {OUT_DIR}（總標籤 awake={total[0]}、drowsy={total[1]}）")
    if total[0] and total[1] and max(total.values()) / min(total.values()) > 1.5:
        print("提醒：兩類數量差超過 1.5 倍，建議補拍較少的那一類，模型才不會偏心。")
    print("下一步：把 merged_dataset 壓成 zip 上傳 Drive，用 Colab notebook 訓練。")


if __name__ == "__main__":
    main()
