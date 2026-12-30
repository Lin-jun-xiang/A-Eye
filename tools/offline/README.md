# 離線 pipeline 跑機（不需要瀏覽器）

用 node 直接跑 `src/core/pipeline.js`，把每一步的內部狀態印出來。
與 `replay.html` / `analyze.html` 跑的是**同一份 pipeline**，差別只在執行環境：
這裡用 `onnxruntime-node` 跑偵測器。

## 為什麼需要它

在這之前，每一輪除錯都得「使用者用手機路測 → 貼除錯面板的截圖」。
一次往返成本很高，而且只看得到當下那一格數字 —— 沒辦法回答
「這 18 秒裡光流失敗了幾次、各是什麼原因」這種問題。

2026-09-09 的除錯就是靠它才找到真正的根因：夜間近距離的車尾在原始灰階上
**只撒得出 1 個特徵點**（下限 12），於是 `needAnchor` 永遠成立、
240ms 基線永遠完成不了、起步判定永遠收不到量測。
在瀏覽器裡只看得到「證據 0%」，看不到這一層。

## 前置作業

依賴**不進 repo**，避免讓這個專案背上 npm 依賴：

```bash
cd tools/offline
npm init -y
npm i onnxruntime-node      # 約 100MB
```

（要拿 v7 舊版當 `tools/bench` 的對照組才另外需要 `opencv.js`。）

## 用法

```bash
# 分析 in.mp4 的第 148~166 秒，每秒取 10 幀
ffmpeg -v error -i in.mp4 -ss 148 -t 18 \
  -vf "fps=10,crop=588:940:0:0" -pix_fmt rgba -f rawvideo pipe:1 \
  | node run.mjs 588 940 10 148
```

四個位置參數是 `<寬> <高> <fps> <起始秒>`，必須與 `-vf` 的 crop/fps 一致
（跑機沒辦法從 rawvideo 得知尺寸）。

環境變數：

| | |
|---|---|
| `ASSUME_STILL=1` | 強制假設自車靜止。不設的話由背景尺度變化率自己判斷 |
| `MODEL=...` | onnx 模型路徑（預設依 `config.js` 的 `detector.family`） |

**注意 `-ss` 的位置**：`-ss` 放在 `-i` **前面**是快速搜尋，會吸附到最近的關鍵幀 ——
實測在這支影片上偏移了 5~6 秒。那會讓你分析到完全不同的時段而毫無察覺
（我在這個專案裡被它騙了三次，包括把「起步在 163 秒」誤判成「157 秒」）。
分析特定時段時 **`-ss` 一律放在 `-i` 後面**（精確搜尋，代價是要從頭解碼）：

```bash
ffmpeg -v error -i in.mp4 -ss 158 -t 14 ...      # ✅ 精確
ffmpeg -v error -ss 158 -i in.mp4 -t 14 ...      # ❌ 會吸附到關鍵幀
```

**注意 crop**：如果來源是「app 執行畫面的螢幕錄影」，要把 UI 面板裁掉
（例如 588x1280 的錄影，`crop=588:940:0:0` 只留影片區）。
這種輸入與 app 實際餵給 YOLO 的相機幀並不完全相同（水平被 `object-fit: cover`
裁掉一部分、又多經過一次 H.264 壓縮），所以偵測率是「不高於」實際值的估計。

## 輸出

每秒印一行內部狀態，最後是總結：

```
t=5.0s  target=#1 212x165  新鮮100%  ego=still  起步 armed/watching 位移=0.1%/3.5% V=0.001 雜訊=0.05% 點=70/70 背景=49  剎車燈=on
```

| 欄位 | 看什麼 |
|---|---|
| `armed/watching` | 狀態／原因。一直停在 `settle` = 前車沒被認定停穩；`idle/no-target` = 沒選到前車 |
| `位移 a/b` | 前車已縮小的比例 / 觸發門檻 |
| `點 a/b` | 還對得上關鍵幀的點數；驟降 = 被遮住 |
| `背景` | 可用的背景點數，`無` 時自車是否靜止只能靠 GPS / IMU |

## 載入 opencv.js（舊版對照組）時三個會靜默無限等待的坑

如果自己改這個跑機，這三個都會讓程式卡住而不報錯：

1. **`await cv`** —— opencv.js 的 Module 有一個相容性用的 `then()`，
   它用 Module 自己來 resolve，而 Module 又是 thenable → Promise 機制無限遞迴。
2. **async function 裡 `return cv`** —— 同一個坑的第二個化身：
   async 的 promise 會用回傳值 resolve，於是又去呼叫 `cv.then()`。
3. **只掛 `onRuntimeInitialized`** —— runtime 可能在掛上 handler 之前就初始化完成，
   那時 callback 永遠不會被呼叫。必須同時輪詢 `cv.Mat`。
