"""
analyze_one_image.py

對「一張圖片」做完全部計算：
    1. 讀圖
    2. 影像品質指標
    3. OCR（PP-OCRv5 Mobile）
    4. 和正確答案比對，算 CER

run_all.py 會對每一張圖片呼叫這裡的函式。
所有計算規則都和原專案 Image_Quality_with_OCR 相同，結果可以互相對照。
"""

import math
import re
import unicodedata

import cv2
import numpy as np


# ============================================================
# 1. 讀圖
# ============================================================

def read_image(image_path):
    """
    讀一張圖片，回傳 8-bit BGR 影像。

    本資料集全部是 8-bit PNG（RGBA，Alpha 全部不透明），
    所以只需要處理灰階和 Alpha；原專案另外處理 EXIF 方向與 16-bit，這裡用不到。
    """
    # np.fromfile + imdecode：Windows 上路徑有中文也讀得到
    data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)

    if image.ndim == 2:
        # 灰階 → 複製成 3 個通道
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        # 4 通道（含 Alpha）→ 直接去掉 Alpha
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


# ============================================================
# 2. 影像品質指標
# ============================================================

def local_contrast_mean(gray):
    """
    局部對比：把灰階圖切成 16×16 的區塊，算每塊的標準差，再取平均。
    邊緣不滿 16×16 的區塊也算，但寬或高小於 4 px 的殘塊跳過（太小，標準差不穩定）。
    """
    height, width = gray.shape
    block_stds = []
    for top in range(0, height, 16):
        for left in range(0, width, 16):
            block = gray[top:top + 16, left:left + 16]
            if block.shape[0] < 4 or block.shape[1] < 4:
                continue
            block_stds.append(np.std(block))
    return float(np.mean(block_stds))


def fft_metrics(gray):
    """
    頻率分析：回傳 (高頻能量比例, 頻譜重心)。
    """
    # 減去平均亮度：不然「零頻率」會吃掉幾乎全部能量
    gray = gray - np.mean(gray)

    # 乘上 Hann Window：讓影像邊緣漸漸變成 0，避免邊界斷崖被當成假的高頻
    height, width = gray.shape
    window = np.outer(np.hanning(height), np.hanning(width))
    power = np.abs(np.fft.fft2(gray * window)) ** 2       # 能量 = |F|²

    # 每個頻率點離原點多遠（單位：cycles/pixel，最高約 0.7）
    fx, fy = np.meshgrid(np.fft.fftfreq(width), np.fft.fftfreq(height))
    radius = np.sqrt(fx ** 2 + fy ** 2)

    not_dc = radius > 0                                   # 排除零頻率
    total_power = np.sum(power[not_dc])
    high_power = np.sum(power[radius >= 0.25])            # 0.25 以上算高頻

    high_frequency_ratio = high_power / total_power
    spectral_centroid = np.sum(radius[not_dc] * power[not_dc]) / total_power
    return float(high_frequency_ratio), float(spectral_centroid)


def quality_metrics(image):
    """
    計算一張圖的品質指標，回傳 dict。無法計算的值是 None（之後輸出成 NA，不補 0）。
    """
    gray_uint8 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = gray_uint8.astype(np.float64)
    height, width = gray.shape
    m = {}

    m["width"] = width
    m["height"] = height
    m["total_pixels"] = width * height

    # 亮度、整體對比
    m["brightness"] = float(np.mean(gray))
    m["gray_std"] = float(np.std(gray))

    # 清晰度：Laplacian（二階導數）的變異數。
    # 平坦處 ≈ 0，邊緣處有很大的正負值；邊緣越銳利，數值散得越開。
    # 一定要用 CV_64F（浮點數），用 uint8 會把負值截掉。
    laplacian = cv2.Laplacian(gray_uint8, cv2.CV_64F, ksize=3)
    m["sharpness"] = float(laplacian.var())

    # Tenengrad：一階梯度（Sobel）的能量平均
    gx = cv2.Sobel(gray_uint8, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_uint8, cv2.CV_64F, 0, 1, ksize=3)
    m["tenengrad"] = float(np.mean(gx ** 2 + gy ** 2))

    # 邊緣密度：Canny 找到的邊緣像素佔多少比例
    edges = cv2.Canny(gray_uint8, 100, 200)
    m["edge_density"] = np.count_nonzero(edges) / edges.size

    # 雜訊估計：原圖 − 模糊圖 = 高頻殘差；用 MAD（中位數）估計它的大小。
    # 對高斯雜訊，MAD ÷ 0.6745 = 標準差。文字邊緣也會進入殘差，所以這只是「代理值」。
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
    residual = gray - blurred
    mad = np.median(np.abs(residual - np.median(residual)))
    noise = mad / 0.6745
    m["noise_estimate"] = float(noise)

    # SNR（dB）= 20 × log10(訊號 ÷ 雜訊)；雜訊為 0 時無法計算
    if noise > 0 and m["gray_std"] > 0:
        m["snr_db"] = 20 * math.log10(m["gray_std"] / noise)
    else:
        m["snr_db"] = None

    # 短邊 < 32 px 的圖太小：切不出足夠的 16×16 區塊，頻譜也太粗 → 填 None
    if min(height, width) < 32:
        m["local_contrast_mean"] = None
        m["fft_high_frequency_ratio"] = None
        m["fft_spectral_centroid"] = None
    else:
        m["local_contrast_mean"] = local_contrast_mean(gray)
        ratio, centroid = fft_metrics(gray)
        m["fft_high_frequency_ratio"] = ratio
        m["fft_spectral_centroid"] = centroid
    return m


# ============================================================
# 3. OCR
# ============================================================

def create_ocr():
    """
    建立 PP-OCRv5 Mobile。參數和原專案完全相同，結果才能比較。
    （PaddleOCR 3.7 不指定模型時預設是 PP-OCRv6，所以一定要寫出模型名稱。）
    """
    from paddleocr import PaddleOCR

    return PaddleOCR(
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,   # 不做文件方向分類
        use_doc_unwarping=False,              # 不做文件去扭曲
        use_textline_orientation=False,       # 不做文字行 180 度分類
        text_det_limit_side_len=64,           # 短邊不足 64 px 的圖會先放大
        text_det_limit_type="min",
        text_det_thresh=0.3,
        text_det_box_thresh=0.6,
        text_det_unclip_ratio=1.5,
        text_rec_score_thresh=0.0,
        device="cpu",
        enable_mkldnn=True,
        cpu_threads=10,
    )


def run_ocr(ocr, image):
    """
    對一張圖跑 OCR，回傳文字區域清單：[{"text", "score", "polygon"}, ...]
    polygon 是原圖座標的四個點（左上、右上、右下、左下）。
    """
    result = ocr.predict(image)[0].json["res"]
    regions = []
    for text, score, polygon in zip(result["rec_texts"], result["rec_scores"], result["rec_polys"]):
        regions.append({
            "text": str(text),
            "score": float(score),
            "polygon": [[float(x), float(y)] for x, y in polygon],
        })
    return regions


# ============================================================
# 4. 和正確答案比對
# ============================================================

def bounding_box(polygon):
    """多邊形 → 外接矩形 (x_min, y_min, x_max, y_max)。"""
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def is_same_line(box_a, box_b):
    """垂直方向的重疊 ≥ 較矮框高度的一半 → 同一行。"""
    shorter = min(box_a[3] - box_a[1], box_b[3] - box_b[1])
    if shorter <= 0:
        return False
    overlap = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
    return overlap >= shorter * 0.5


def sort_regions(regions):
    """
    把文字區域排成閱讀順序：先分行，行與行由上到下，同一行由左到右。
    """
    entries = []
    for index, region in enumerate(regions):
        box = bounding_box(region["polygon"])
        center_y = (box[1] + box[3]) / 2
        entries.append({"region": region, "box": box, "center_y": center_y, "index": index})

    # 依中心 Y 逐一放進第一個「同一行」的行；都不是就自己開一行
    entries.sort(key=lambda e: (e["center_y"], e["box"][0], e["index"]))
    lines = []
    for entry in entries:
        placed = False
        for line in lines:
            if any(is_same_line(entry["box"], member["box"]) for member in line):
                line.append(entry)
                placed = True
                break
        if not placed:
            lines.append([entry])

    # 行：依該行的平均中心 Y 由上到下；行內：依左邊界 X 由左到右
    lines.sort(key=lambda line: sum(e["center_y"] for e in line) / len(line))
    result = []
    for line in lines:
        line.sort(key=lambda e: (e["box"][0], e["index"]))
        for entry in line:
            result.append(entry["region"])
    return result


def normalize_text(text):
    """NFKC（例如全形數字 → 半形）+ 移除所有空白。不做簡繁轉換。"""
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", "", text)


def levenshtein(reference, hypothesis):
    """
    編輯距離：把 OCR 結果（hypothesis）改成正確答案（reference）最少要幾步。
    回傳 (S, D, I)：替換、漏字（OCR 少了）、多字（OCR 多了）。
    """
    n = len(reference)
    m = len(hypothesis)

    # table[i][j] = 正確答案前 i 個字 與 OCR 前 j 個字 的最小編輯距離
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        table[i][0] = i
    for j in range(m + 1):
        table[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            table[i][j] = min(table[i - 1][j - 1] + cost,   # 對齊（相同或替換）
                              table[i - 1][j] + 1,          # 漏字
                              table[i][j - 1] + 1)          # 多字

    # 從右下角走回左上角，數出 S、D、I。
    # 成本相同的走法可能不只一種，固定優先順序（相同 → 替換 → 漏字 → 多字），結果才會每次一樣。
    s = d = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        same = i > 0 and j > 0 and reference[i - 1] == hypothesis[j - 1]
        if same and table[i][j] == table[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and not same and table[i][j] == table[i - 1][j - 1] + 1:
            s += 1
            i, j = i - 1, j - 1
        elif i > 0 and table[i][j] == table[i - 1][j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return s, d, ins


def evaluate(ground_truth, readability, regions):
    """
    算一張圖的 OCR 指標。只有 CLEAR 的圖才計算；PARTIAL、UNREADABLE 填 None（NA），
    因為連正確答案都不完整，算出來的 CER 沒有意義（不是 100%，也不是 0%）。
    """
    ocr_text = "".join(region["text"] for region in sort_regions(regions))
    reference = normalize_text(ground_truth)
    hypothesis = normalize_text(ocr_text)

    result = {"ocr_text": hypothesis, "n_chars": len(reference),
              "S": None, "D": None, "I": None, "cer": None, "hit_rate": None, "exact_match": None}
    if readability != "CLEAR" or len(reference) == 0:
        return result

    s, d, ins = levenshtein(reference, hypothesis)
    n = len(reference)
    result["S"], result["D"], result["I"] = s, d, ins
    result["cer"] = (s + d + ins) / n * 100          # CER = (S + D + I) / N，可以超過 100%
    result["hit_rate"] = (n - s - d) / n * 100       # 命中 = N − S − D
    result["exact_match"] = 1 if reference == hypothesis else 0
    return result


def analyze_one_image(image_path, ground_truth, readability, ocr):
    """
    一張圖片的全部流程：讀圖 → 品質指標 → OCR → 評估。回傳一列結果（dict）。
    """
    image = read_image(image_path)
    row = quality_metrics(image)
    regions = run_ocr(ocr, image)
    row["region_count"] = len(regions)
    row.update(evaluate(ground_truth, readability, regions))
    return row
