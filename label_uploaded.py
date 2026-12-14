"""把已分好 awake / drowsy 的手機照片自動標註成 YOLO 資料集（v2）。

用法：
1. 在專案資料夾建立 upload/awake 和 upload/drowsy 兩個資料夾
2. 把清醒照片放進 upload/awake，未清醒照片放進 upload/drowsy
   （子資料夾裡的照片也會一起找）
3. 執行：python label_uploaded.py

v2 修正：
- HEIC/HEIF（iPhone 常見格式）不再被默默略過，會明確列出張數與處理方式
- 中文檔名的照片在 Windows 上也能正確讀寫
- 輸出檔名加 upload_ 前綴，不會覆蓋 capture_frames.py 拍的照片；
  重跑時只清掉上次 upload_ 的輸出，不會殘留舊圖
- 跳過原因分開列：格式不支援／讀不到／找不到人臉
"""
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
UPLOAD = BASE / "upload"
OUT = BASE / "dataset"
CLASSES = {"awake": 0, "drowsy": 1}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HEIC_EXTS = {".heic", ".heif"}
PAD = 0.15  # 人臉框外擴比例


def read_image(path):
    """用 bytes 讀圖，避開 Windows 上 cv2.imread 讀不了中文路徑的問題。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, img):
    ok, buf = cv2.imencode(".jpg", img)
    if ok:
        buf.tofile(str(path))
    return ok


def face_bbox(landmarks):
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    bw, bh = x_max - x_min, y_max - y_min
    x_min = max(0.0, x_min - bw * PAD)
    x_max = min(1.0, x_max + bw * PAD)
    y_min = max(0.0, y_min - bh * PAD)
    y_max = min(1.0, y_max + bh * PAD)
    return (x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min


def clear_previous_upload_output():
    """只清上次本程式產生的 upload_* 檔案，capture_frames 拍的不動。"""
    removed = 0
    for split in ("train", "val"):
        for folder in (OUT / "images" / split, OUT / "labels" / split):
            if folder.exists():
                for old in folder.glob("upload_*"):
                    old.unlink()
                    removed += 1
    if removed:
        print(f"已清掉上次 upload 輸出 {removed} 個檔案，重新產生。")


def main():
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    clear_previous_upload_output()

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=False
    )
    counts = {"awake": 0, "drowsy": 0}
    heic, unreadable, no_face = [], [], []

    for name, cls in CLASSES.items():
        folder = UPLOAD / name
        if not folder.exists():
            print(f"找不到資料夾 {folder}，請先建立並放入照片")
            continue
        photos = sorted(p for p in folder.rglob("*") if p.is_file())
        for photo in photos:
            ext = photo.suffix.lower()
            if ext in HEIC_EXTS:
                heic.append(photo.name)
                continue
            if ext not in EXTS:
                continue
            img = read_image(photo)
            if img is None:
                unreadable.append(photo.name)
                continue
            result = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not result.multi_face_landmarks:
                no_face.append(photo.name)
                continue
            cx, cy, bw, bh = face_bbox(result.multi_face_landmarks[0].landmark)
            split = "val" if counts[name] % 5 == 4 else "train"
            stem = f"upload_{name}_{counts[name]:04d}"
            if not write_image(OUT / "images" / split / f"{stem}.jpg", img):
                unreadable.append(photo.name)
                continue
            (OUT / "labels" / split / f"{stem}.txt").write_text(
                f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
            )
            counts[name] += 1

    print(f"完成：awake {counts['awake']} 張、drowsy {counts['drowsy']} 張，已輸出到 dataset/")
    if heic:
        print(f"HEIC 格式 {len(heic)} 張無法直接讀（例如 {heic[0]}）。"
              "請先轉成 JPG 再放回來：iPhone 可在「設定→相機→格式」改最相容後重傳，"
              "或用電腦轉檔工具批次轉 JPG。")
    if unreadable:
        print(f"讀不到 {len(unreadable)} 張：{', '.join(unreadable[:10])}")
    if no_face:
        print(f"找不到人臉跳過 {len(no_face)} 張：{', '.join(no_face[:10])}"
              "（側臉太偏、太暗或臉太小都可能；這幾張可以不用）")
    if counts["awake"] == 0 or counts["drowsy"] == 0:
        print("警告：有一類是 0 張，請檢查 upload 資料夾的照片有沒有放對、格式是不是 HEIC。")


if __name__ == "__main__":
    main()
