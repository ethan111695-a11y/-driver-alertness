"""
用訓練好的 YOLO 模型即時偵測（本地）

把 best.pt 放在這個資料夾（或改 MODEL_PATH），執行：
  pip install ultralytics opencv-python
  python predict_yolo.py
偵測到 drowsy 且信心 > 0.6 持續 1.5 秒 -> 警報。按 q 離開。
"""

import time
from datetime import datetime

import cv2
from ultralytics import YOLO

MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.6
ALARM_SECONDS = 1.5


def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("打不開鏡頭，請確認權限與鏡頭未被佔用。")
        return

    drowsy_since = None
    alarm_active = False
    print("即時偵測中，按 q 離開。")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        results = model.predict(frame, conf=0.4, verbose=False)[0]

        drowsy_conf = 0.0
        for box in results.boxes:
            cls_name = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = (0, 0, 255) if cls_name == "drowsy" else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if cls_name == "drowsy":
                drowsy_conf = max(drowsy_conf, conf)

        now = time.time()
        if drowsy_conf > CONF_THRESHOLD:
            if drowsy_since is None:
                drowsy_since = now
        else:
            drowsy_since = None
            alarm_active = False

        held = now - drowsy_since if drowsy_since else 0.0
        if held >= ALARM_SECONDS and not alarm_active:
            alarm_active = True
            print(f"[{datetime.now():%H:%M:%S}] 警報：drowsy 信心 {drowsy_conf:.2f} 持續 {held:.1f} 秒")
            print("\a")

        h = frame.shape[0]
        status = "ALARM! Wake up!" if alarm_active else "Awake"
        color = (0, 0, 255) if alarm_active else (0, 255, 0)
        cv2.putText(frame, f"{status}  held: {held:.1f}s", (20, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Driver Alertness - YOLO", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
