"""
用訓練好的 YOLO 模型即時偵測（本地）v2

把 best.pt 放在這個資料夾，執行：
  conda activate driver
  python predict_yolo.py
也可以指定模型位置：
  python predict_yolo.py C:\\path\\to\\best.pt

判定規則：
  - drowsy 信心 > 0.6，而且不低於同一畫面的 awake 信心，
    持續 1.5 秒 -> 警報（Windows 會嗶聲，並寫入 alert_log.csv）
  - 中間短暫掉一兩幀（0.5 秒內）不會把計時歸零，避免閃爍害警報永遠觸發不了
  - 畫面下方狀態：NO FACE / AWAKE / DROWSY counting / ALARM
按 q 離開。
"""

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

CONF_THRESHOLD = 0.6
DISPLAY_CONF = 0.4
ALARM_SECONDS = 1.5
GAP_TOLERANCE = 0.5
LOG_PATH = Path(__file__).resolve().parent / "alert_log.csv"


def is_drowsy_frame(awake_conf, drowsy_conf):
    """這一幀算不算疲乏：信心夠高，且沒有被 awake 壓過去。"""
    return drowsy_conf > CONF_THRESHOLD and drowsy_conf >= awake_conf


def find_model():
    """依序找：命令列參數 -> 程式同資料夾 -> 目前工作資料夾。"""
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    here = Path(__file__).resolve().parent / "best.pt"
    if here.exists():
        return here
    cwd = Path.cwd() / "best.pt"
    if cwd.exists():
        return cwd
    return here


def beep():
    try:
        import winsound
        winsound.Beep(880, 350)
    except Exception:
        print("\a", end="", flush=True)


def log_alert(drowsy_conf, awake_conf, held):
    new_file = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "drowsy_conf", "awake_conf", "held_seconds"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"),
                         f"{drowsy_conf:.2f}", f"{awake_conf:.2f}", f"{held:.1f}"])


def main():
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as e:
        print(f"缺少套件：{e.name}")
        print("請先確認終端機開頭是 (driver)，再跑：pip install opencv-python ultralytics")
        return

    model_path = find_model()
    if not model_path.exists():
        print(f"找不到模型檔：{model_path}")
        print("請把 Colab 下載的 best.pt 放到跟 predict_yolo.py 同一個資料夾，"
              "或用 python predict_yolo.py <best.pt 的完整路徑> 指定位置。")
        return

    model = YOLO(str(model_path))
    names = [str(n).lower() for n in model.names.values()]
    print(f"模型：{model_path}")
    print(f"類別：{list(model.names.values())}")
    if "awake" not in names or "drowsy" not in names:
        print("警告：模型類別裡沒有 awake / drowsy，"
              "請確認這是這次訓練下載的 best.pt。")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("打不開鏡頭，請確認 Windows 相機權限已允許，且鏡頭沒有被其他程式佔用。")
        return

    drowsy_since = None
    last_drowsy_seen = None
    alarm_active = False
    last_beep = 0.0
    fps = 0.0
    prev_t = time.time()
    print("即時偵測中，按 q 離開。")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("鏡頭畫面中斷，結束偵測。")
            break
        frame = cv2.flip(frame, 1)
        results = model.predict(frame, conf=DISPLAY_CONF, verbose=False)[0]

        awake_conf = 0.0
        drowsy_conf = 0.0
        for box in results.boxes:
            cls_name = str(model.names[int(box.cls[0])]).lower()
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = (0, 0, 255) if cls_name == "drowsy" else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if cls_name == "drowsy":
                drowsy_conf = max(drowsy_conf, conf)
            elif cls_name == "awake":
                awake_conf = max(awake_conf, conf)

        now = time.time()
        if now > prev_t:
            fps = 0.9 * fps + 0.1 * (1.0 / (now - prev_t))
        prev_t = now

        if is_drowsy_frame(awake_conf, drowsy_conf):
            if drowsy_since is None:
                drowsy_since = now
            last_drowsy_seen = now
        elif last_drowsy_seen is None or now - last_drowsy_seen > GAP_TOLERANCE:
            drowsy_since = None
            alarm_active = False

        held = now - drowsy_since if drowsy_since else 0.0
        if held >= ALARM_SECONDS:
            if not alarm_active:
                alarm_active = True
                print(f"[{datetime.now():%H:%M:%S}] 警報：drowsy {drowsy_conf:.2f}"
                      f"（awake {awake_conf:.2f}）持續 {held:.1f} 秒")
                log_alert(drowsy_conf, awake_conf, held)
            if now - last_beep >= 2.0:
                beep()
                last_beep = now

        if alarm_active:
            status, color = "ALARM! Wake up!", (0, 0, 255)
        elif drowsy_since is not None:
            status, color = f"DROWSY counting {held:.1f}s", (0, 165, 255)
        elif awake_conf > 0 or drowsy_conf > 0:
            status, color = "AWAKE", (0, 255, 0)
        else:
            status, color = "NO FACE", (0, 255, 255)

        h = frame.shape[0]
        cv2.putText(frame, f"{status}  FPS:{fps:.0f}", (20, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Driver Alertness - YOLO", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
