# 量測硬體：NVIDIA GeForce RTX 4090（Ada，sm_89）

所有結果都在實驗室的同一張 RTX 4090 上量測。

## 規格（用於上限估算）

| 項目 | 數值 |
|---|---|
| SM 數 | 128 |
| 每 SM 最多 threads／blocks | 1,536／24 |
| 每 SM register | 65,536 個 32-bit |
| 每 SM shared memory | 約 100 KB |
| 每 SM warp scheduler | 4 |
| boost 時脈 | 約 2.52 GHz |
| L2 cache | 72 MB |
| 記憶體頻寬（規格） | 1,008 GB/s |
| FP32 峰值 | 82.6 TFLOPS |
| ridge point | 約 82 FLOP/B |

規格數值為近似值；DRAM 延遲在分析中假設約 500 ns，尚未實測。

## 實測基準

| 項目 | 數值 | 來源 |
|---|---|---|
| copy kernel 頻寬（N = 25M） | 917–923 GB/s，約規格的 91% | ReLU、Transpose、Reduction 的 harness |
| 開銷底線（memset + 空 kernel + sync） | 5.1–5.2 µs | Reduction 的 harness |
| L2 常駐時的讀取頻寬 | 約 3.57 TB/s | Reduction v3 hot（16.8 MB ÷ 4.7 µs） |
