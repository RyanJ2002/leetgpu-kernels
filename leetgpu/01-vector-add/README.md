# 01 Vector Addition（Easy｜Element-wise）

> C = A + B，N = 25,000,000。純 memory-bound，上限由 DRAM 頻寬決定。**尚未在 repo 流程下量測。**

## 上限估算（RTX 4090）

| 項目 | 算式 | 結果 |
|---|---|---|
| 總流量 Q | 讀 A、B + 寫 C = 25M × 12 B | 300 MB |
| 算術強度 I | 2.5 × 10⁷ FLOP ÷ 3 × 10⁸ B | 0.083 FLOP/B（比 ridge 小約 1,000 倍） |
| t_min（規格頻寬） | 3 × 10⁸ ÷ 1.008 × 10¹² | 297.6 µs |
| 目標時間（85% 實務上限） | 300 MB ÷ (0.85 × 917 GB/s) | 約 385 µs |

## 版本

| 版本 | 改動 | 假設 | 預測 | 實測 |
|---|---|---|---|---|
| v1 | 每 thread 1 個元素 | 正確性基準；coalesced 存取已接近上限 | 330–360 µs | 待量測 |
| v2 | float4 向量化 + scalar 尾巴 | 每個 thread 搬 16 B，記憶體指令減為 1/4 | 比 v1 快 0–10% | 待量測 |
| v3 | v2 + block size 512／1024 | block 越大越能隱藏延遲 | 差異 < 3% | 待量測 |

v3 沒有獨立檔案，用 `v2.cu -DTHREADS=512／1024` 編譯（見 `variants.txt`）。

## 執行

```bash
./scripts/run.sh leetgpu/01-vector-add
```
