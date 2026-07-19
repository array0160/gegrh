# TimePortal RVM v13

這一版停止使用 MediaPipe Selfie Segmentation。

## 新架構

```text
觀眾手機
└─ 只傳送正常相機 MediaStream

大螢幕
├─ 接收手機影片
├─ TensorFlow.js 載入 Robust Video Matting
├─ 保存 r1、r2、r3、r4 recurrent states
├─ 取得 fgr 與 pha
└─ 與 background.jpg 合成
```

RVM 的四組 recurrent states 會逐幀交給下一次推論，
不是自行對遮罩做固定平均。

## 檔案

將以下檔案放在 GitHub Pages 專案根目錄：

- `index.html`
- `style.css`
- `script.js`
- `background.jpg`

## 使用方式

首頁：

```text
https://你的網址/
```

大螢幕：

```text
https://你的網址/?mode=screen
```

大螢幕會產生手機 QR Code。

## 畫質選項

大螢幕可以選擇：

- 高清：RVM 最長邊 1280
- 標準：RVM 最長邊 960
- 相容：RVM 最長邊 640

手機仍會盡量傳送 1280×720 的原始影片。
畫質選項只控制固定大螢幕端的 RVM 推論負擔。

## 模型來源

程式預設從官方 RVM `tfjs` branch 經 jsDelivr 載入：

```text
https://cdn.jsdelivr.net/gh/PeterL1n/RobustVideoMatting@tfjs/model/model.json
```

並以 GitHub Raw 作為備援。

正式展覽若要避免外部模型 CDN，可以把官方 `model` 資料夾
放到網站根目錄，然後在 `script.js` 的 `RVM_MODEL_URLS`
加入：

```js
"./model/model.json"
```

## 授權提醒

Robust Video Matting 官方專案採 GPL-3.0。
若專案要封閉商業交付、販售或以其他方式散布，
需要先確認 GPL-3.0 對整體交付方式的要求。
