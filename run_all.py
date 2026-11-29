"""
run_all.py

1. 對 data/images/ 的每一張圖片呼叫 analyze_one_image()
2. 把每張圖一列的結果存成 results/results.csv
3. 整體 CER（Micro、Macro）
4. 品質指標和 CER 的相關性（Spearman + BH 校正）
5. 依文字方向分組的 CER、散佈圖

執行：python run_all.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")              # 不開視窗，直接存成圖檔
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from analyze_one_image import analyze_one_image, create_ocr

IMAGE_DIR = Path("data/images")
LABELS_CSV = Path("data/labels.csv")
RESULTS_DIR = Path("results")

# 要和 CER 做相關性的品質指標
X_METRICS = ["sharpness", "local_contrast_mean", "noise_estimate"]


# ============================================================
# 讀寫 CSV
# ============================================================

def read_labels():
    """
    讀人工標註：image_id → {ground_truth, readability, roi_type, text_direction}
    utf-8-sig：可以讀有 BOM 的 UTF-8（Excel 存的「CSV UTF-8」）。
    """
    labels = {}
    with open(LABELS_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            labels[row["image_id"]] = row
    return labels


def write_results(rows):
    """每張圖一列寫成 CSV。None 寫成 NA（無法計算），不寫成 0。"""
    RESULTS_DIR.mkdir(exist_ok=True)
    columns = list(rows[0].keys())
    with open(RESULTS_DIR / "results.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("NA" if value is None else value) for key, value in row.items()})


# ============================================================
# 統計
# ============================================================

def benjamini_hochberg(p_values):
    """
    BH 校正：一次做很多組檢定，總會有幾組「碰巧」顯著，所以把 P 值換成 Q 值。
    P 值由小到大排，第 k 個：Q = P × m / k；再由大往小取累積最小值，Q 最大為 1。
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda index: p_values[index])
    q_values = [None] * m
    running_min = 1.0
    for rank in range(m, 0, -1):                 # rank = m, m-1, ..., 1
        index = order[rank - 1]
        running_min = min(running_min, p_values[index] * m / rank)
        q_values[index] = running_min
    return q_values


def print_summary(rows):
    """整體 OCR 表現：只算 CLEAR 且有 CER 的圖片。"""
    evaluated = [row for row in rows if row["cer"] is not None]
    total_n = sum(row["n_chars"] for row in evaluated)
    total_errors = sum(row["S"] + row["D"] + row["I"] for row in evaluated)

    # Micro：全部錯字加總 ÷ 全部字數（字多的圖影響大）
    micro_cer = total_errors / total_n * 100
    # Macro：每張圖的 CER 再平均（每張圖一樣重要）
    macro_cer = np.mean([row["cer"] for row in evaluated])
    exact = sum(row["exact_match"] for row in evaluated)

    print(f"\n評估圖片：{len(evaluated)} 張（CLEAR），共 {total_n} 字")
    print(f"S / D / I = {sum(r['S'] for r in evaluated)} / {sum(r['D'] for r in evaluated)} / {sum(r['I'] for r in evaluated)}")
    print(f"Micro CER = {micro_cer:.2f}%   Macro CER = {macro_cer:.2f}%   完全正確 = {exact} 張")


def print_correlations(rows):
    """
    主要分析：CLEAR、有 CER、單一路牌（SINGLE）的圖片。
    多路牌（COMPOSITE）的正確答案是「一塊讀完再讀下一塊」，和程式的排序規則不同，CER 會偏高，所以排除。
    """
    sample = [row for row in rows if row["cer"] is not None and row["roi_type"] == "SINGLE"]

    results = []
    for x in X_METRICS:
        used = [row for row in sample if row[x] is not None]   # 這個指標是 NA 的圖不算
        x_values = [row[x] for row in used]
        cer_values = [row["cer"] for row in used]
        test = stats.spearmanr(x_values, cer_values)
        results.append({"x": x, "n": len(used), "rho": test.statistic, "p": test.pvalue})

    q_values = benjamini_hochberg([r["p"] for r in results])
    print(f"\n相關性（SINGLE，Spearman 對 CER）")
    for result, q in zip(results, q_values):
        print(f"  {result['x']:<22} N={result['n']:<3} rho={result['rho']:+.3f}  P={result['p']:.4f}  Q={q:.4f}")

    # 依文字方向：每組 CER 的中位數
    print("\n依文字方向（SINGLE）")
    for direction in ["H", "V", "MIXED"]:
        values = [row["cer"] for row in sample if row["text_direction"] == direction]
        if values:
            print(f"  {direction:<6} n={len(values):<3} CER 中位數 = {np.median(values):.1f}%")

    # 散佈圖：每個指標一張
    for x in X_METRICS:
        used = [row for row in sample if row[x] is not None]
        plt.figure(figsize=(5, 4))
        plt.scatter([row[x] for row in used], [row["cer"] for row in used])
        plt.xlabel(x)
        plt.ylabel("CER (%)")
        plt.title(f"{x} vs CER (N={len(used)}, SINGLE)")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"{x}_vs_cer.png")
        plt.close()


# ============================================================
# 主程式
# ============================================================

def main():
    labels = read_labels()
    ocr = create_ocr()

    rows = []
    image_paths = sorted(IMAGE_DIR.glob("*.png"))
    for count, image_path in enumerate(image_paths, start=1):
        label = labels[image_path.name]
        row = {"image_id": image_path.name,
               "readability": label["readability"],
               "roi_type": label["roi_type"],
               "text_direction": label["text_direction"]}
        row.update(analyze_one_image(image_path, label["ground_truth"], label["readability"], ocr))
        rows.append(row)
        print(f"[{count}/{len(image_paths)}] {image_path.name}  CER = {row['cer']}")

    write_results(rows)
    print_summary(rows)
    print_correlations(rows)
    print(f"\n結果已存到 {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
