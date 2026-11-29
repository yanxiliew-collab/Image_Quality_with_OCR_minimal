# Image_Quality_with_OCR_minimal

[Image_Quality_with_OCR](https://github.com/yanxiliew-collab/Image_Quality_with_OCR) 的最小版本：只保留研究計算本身，用來讀懂「每個數字是怎麼算出來的」。

核心數字和原專案**完全相同**（已逐張比對過，見最後一節）。

## 檔案

| 檔案 | 做什麼 |
|---|---|
| `analyze_one_image.py` | 對**一張**圖片：讀圖 → 品質指標 → OCR → 和正確答案比對算 CER |
| `run_all.py` | 對每張圖呼叫上面的函式 → 存 CSV → 整體 CER → 相關性 → 散佈圖 |
| `data/images/` | 67 張原始圖片（從原專案複製） |
| `data/labels.csv` | 人工標註：正確答案、可讀性、單一／多路牌、文字方向（從原專案的 `image_review.csv`、`sign_roi.csv` 整理） |

建議閱讀順序：`analyze_one_image.py` 從上到下讀一次，再讀 `run_all.py`。

## 執行

直接用原專案已經裝好的環境，版本才會完全一樣：

```powershell
cd C:\roadocr\Image_Quality_with_OCR_minimal
C:\roadocr\Image_Quality_with_OCR\.venv\Scripts\python.exe run_all.py
```

輸出在 `results/`：`results.csv`（每張圖一列）和 3 張散佈圖。

## 跑完應該看到的數字

和原專案 `results/reports/` 中的報告一致：

```
評估圖片：45 張（CLEAR），共 583 字
S / D / I = 62 / 101 / 37
Micro CER = 34.31%   Macro CER = 31.64%   完全正確 = 10 張

相關性（SINGLE，Spearman 對 CER）
  sharpness              N=40  rho=-0.177  P=0.2736  Q=0.4103
  local_contrast_mean    N=38  rho=-0.287  P=0.0803  Q=0.2410
  noise_estimate         N=40  rho=-0.091  P=0.5777  Q=0.5777

依文字方向（SINGLE）
  H      n=11  CER 中位數 = 11.1%
  V      n=27  CER 中位數 = 25.0%
  MIXED  n=2   CER 中位數 = 26.2%
```

數字不同，代表 OCR 結果和原專案不一樣，最可能是 PaddleOCR／PaddlePaddle 版本不同。

## 和原專案的差別

**保留**（計算方式和原專案一模一樣）：
- 品質指標：亮度、灰階標準差、Local Contrast、Sharpness（Laplacian）、Tenengrad、Edge Density、雜訊估計、SNR、FFT
- 短邊 < 32 px 時 Local Contrast、FFT 填 NA 的規則
- OCR 模型與全部參數
- 文字排序、正規化、編輯距離（S／D／I）、CER、命中率、完全正確
- 只有 CLEAR 計算 CER；PARTIAL、UNREADABLE 填 NA
- 主要分析只用單一路牌（SINGLE）、Spearman、BH 校正

**拿掉**，以及為什麼可以拿掉：

| 原專案的功能 | 為什麼這裡不需要 |
|---|---|
| 框選工具、自動切字、字元尺寸統計 | 標註已經完成；字元尺寸只是 Pilot 的描述資料 |
| 保護人工 CSV、備份、編碼檢查 | 這裡只**讀** `labels.csv`，從來不寫回去 |
| 快取、Run 紀錄、版本紀錄 | 67 張圖重跑一次不到一分鐘 |
| EXIF 方向、16-bit、中文路徑以外的讀圖處理 | 這批圖都是 8-bit PNG，沒有 EXIF |
| 色彩指標（RGB、HSV、Lab） | 沒有用在相關性分析 |
| 偵測縮放倍率、旋轉紀錄 | 要碰 PaddleOCR 內部程式，屬於進階分析 |
| Markdown 報告、16 張圖 | 只保留終端機摘要和 3 張散佈圖 |
| Vision API | 正確答案已經人工填好 |

要新增圖片、重新標註、或需要上面這些功能時，請用原專案。

## 驗證方式

在雲端環境無法執行 PaddleOCR，所以驗證時把原專案 `ocr_results.csv` 中的 OCR 文字區域餵給這裡的 `evaluate()`，其餘全部用這裡的程式重新計算：

- 10 個品質指標：67 張圖與原專案 `image_metrics.csv` 相同（最大相對誤差 5×10⁻¹⁴，是浮點數運算順序造成的）
- CER：67 張圖逐張相同
- 上面「應該看到的數字」全部相同

OCR 本身這一段，要在你的電腦上跑一次 `run_all.py` 才算驗證完成。
