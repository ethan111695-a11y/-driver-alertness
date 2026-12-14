"""把 best.pt 轉成網頁用的 best.onnx（在專案資料夾、driver 環境執行）。"""
from ultralytics import YOLO

model = YOLO("best.pt")
model.export(format="onnx", imgsz=640, opset=12, simplify=True)
print("完成：把產生的 best.onnx 放到 web 資料夾裡，和 index.html 同一層")
