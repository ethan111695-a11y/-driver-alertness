"""
YOLO 資料蒐集（本地）：邊拍邊自動標註，不用手動畫框。

原理：MediaPipe 先抓人臉位置算出 bounding box，你只要負責擺姿勢：
  按住 1：拍「awake 清醒」（正常睜眼看前方、自然表情、左右看）
  按住 2：拍「drowsy 疲乏」（閉眼、半閉眼、打哈欠、點頭輪流）
  q：結束

每 0.3 秒存一張，自動分 train/val（每 5 張有 1 張進 val），
圖片與 YOLO 格式標籤（class x_center y_center width height，皆為 0~1）
存到 dataset/ 底下。建議每類至少 300 張，換光線/距離/角度/眼鏡各拍一些。

安裝：pip install opencv-python mediapipe
"""

import os
import time

import cv2
import mediapipe as mp

CLASSES = {ord("1"): (0, "awake"), ord("2"): (1, "drowsy")}
SAVE_INTERVAL = 0.3
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")


def ensure_dirs():
    for split in ("train", "val"):
        os.makedirs(os.path.join(BASE, "images", split), exist_ok=True)
        os.makedirs(os.path.join(BASE, "labels", split), exist_ok=True)


def face_bbox(landmarks, pad=0.08):
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    x_min, x_max = max(0.0, min(xs) - pad), min(1.0, max(xs) + pad)
    y_min, y_max = max(0.0, min(ys) - pad), min(1.0, max(ys) + pad)
    return ((x_min + x_max) / 2, (y_min + y_max) / 2,
            x_max - x_min, y_max - y_min)


def main():
    ensure_dirs()
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("打不開鏡頭，請確認權限與鏡頭未被佔用。")
        return

    counts = {"awake": 0, "drowsy": 0}
    last_saved = 0.0
    print("按住 1 拍清醒、按住 2 拍疲乏、q 結束。")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        bbox = None
        if result.multi_face_landmarks:
            bbox = face_bbox(result.multi_face_landmarks[0].landmark)
            h, w = frame.shape[:2]
            cx, cy, bw, bh = bbox
            cv2.rectangle(frame,
                          (int((cx - bw / 2) * w), int((cy - bh / 2) * h)),
                          (int((cx + bw / 2) * w), int((cy + bh / 2) * h)),
                          (0, 255, 0), 2)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        now = time.time()
        if key in CLASSES and bbox and now - last_saved >= SAVE_INTERVAL:
            class_id, name = CLASSES[key]
            counts[name] += 1
            split = "val" if counts[name] % 5 == 0 else "train"
            stamp = f"{name}_{int(now * 1000)}"
            cv2.imwrite(os.path.join(BASE, "images", split, stamp + ".jpg"), frame)
            cx, cy, bw, bh = bbox
            with open(os.path.join(BASE, "labels", split, stamp + ".txt"),
                      "w", encoding="utf-8") as f:
                f.write(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            last_saved = now

        cv2.putText(frame,
                    f"awake: {counts['awake']}  drowsy: {counts['drowsy']}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "Hold 1=awake  2=drowsy  q=quit", (20, frame.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Capture YOLO Dataset", frame)

    cap.release()
    cv2.destroyAllWindows()
    print(f"完成：awake={counts['awake']}、drowsy={counts['drowsy']}，資料在 {BASE}")


if __name__ == "__main__":
    main()
