# YOLO 路線：本地蒐集 → Colab 訓練 → 本地即時偵測

## 設計決定

- 類別先做 2 類：`awake`（清醒）、`drowsy`（疲乏），框住整張臉
- 模型用 **YOLO11n**（最小最快，即時偵測順，課堂專題夠用）
- 本地負責拍資料和最後即時偵測；訓練丟 Colab 用免費 GPU，不用等本地 CPU 慢慢跑

## 步驟 1：本地拍資料（自動標註）

```bash
pip install opencv-python mediapipe
python capture_frames.py
```

- 按住 `1` 拍 awake：正常睜眼、自然表情、左右看
- 按住 `2` 拍 drowsy：閉眼、半閉眼、打哈欠、點頭輪流做
- 每類至少 300 張；換光線（亮/暗）、距離、角度、戴/不戴眼鏡各拍一些
- 程式用 MediaPipe 自動算人臉框、寫 YOLO 標籤，不用手動畫框
- 資料自動分好：`dataset/images|labels/train|val`

注意：拍到的是你的人像照片，只放自己的 Drive/電腦，不要公開上傳。

## 步驟 2：上傳 Colab 訓練

1. 把 `dataset` 資料夾壓成 `dataset.zip`，上傳到 Google Drive 根目錄
2. 把 `train_on_colab.ipynb` 上傳到 Colab 開啟
3. 執行階段類型選 **GPU**
4. 由上往下逐格執行：安裝 → 掛載 Drive 解壓 → 寫 data.yaml → 訓練 → 看 mAP/混淆矩陣 → 下載 `best.pt`

## 步驟 3：本地即時偵測

```bash
pip install ultralytics opencv-python
# 把下載的 best.pt 放到這個資料夾
python predict_yolo.py
```

偵測到 drowsy 信心 > 0.6 持續 1.5 秒就警報（避免眨眼誤觸）。

## 本地直接訓練（有 GPU 才建議）

```bash
pip install ultralytics
python train_yolo.py
# 結果：runs/detect/driver_alertness/weights/best.pt
```

## 效果不好時先檢查

- 兩類張數差太多 → 補少的那類，盡量 1:1
- 只在同一光線/角度拍 → 補不同情境，尤其暗光和戴眼鏡
- drowsy 只拍閉眼 → 補打哈欠、點頭、半閉眼
- 準確率看 val 的 mAP50 與混淆矩陣，不要只看訓練 loss
- 驗證目標：10 次情境測試至少成功 7 次（課堂成功標準）

## 之後可擴充

- 加第 3 類 `yawning`，或把眼睛裁切出來做 eyes_open/eyes_closed
- 匯出 ONNX/TFLite，搬到手機或邊緣裝置（ESP32-CAM 跑不動完整 YOLO，要用更小模型或把推論放手機/電腦）
- 與心率訊號融合：YOLO 判疲乏 + 心率相對基準下降 → 提高警報可信度
