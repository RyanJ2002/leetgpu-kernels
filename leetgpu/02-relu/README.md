# 02 ReLU（Easy｜Element-wise）

> **v1 reaches 98.8% of the measured copy ceiling.** float4 gives no gain because v1 already has enough bytes in flight (Little's law); a grid-stride version with few blocks is 2.3% slower due to long-lived blocks amplifying the tail effect.

原始輸出：[`results/rtx-4090_2026-11-16_pre-repo.txt`](results/rtx-4090_2026-11-16_pre-repo.txt)

## 上限估算（RTX 4090，N = 25,000,000）

| 項目 | 算式 | 結果 |
|---|---|---|
| 總流量 Q | 讀 100 MB + 寫 100 MB | 200 MB，與 copy kernel 相同 |
| 算術強度 I | 2.5 × 10⁷ ÷ 2 × 10⁸ | 0.125 op/B（比 ridge 小約 650 倍） |
| t_min（規格頻寬） | 2 × 10⁸ ÷ 1.008 × 10¹² | 198.4 µs |
| 實務上限 | copy kernel 實測 | 917 GB/s → 218.1 µs |
| 目標時間（85%） | 218.1 ÷ 0.85 | 256.6 µs |

流量與 copy 完全相同，所以 copy kernel 就是這題的天花板。

## 版本紀錄

| 版本 | 改動 | 時間 (µs) | 有效頻寬 (GB/s) | 佔上限 | vs 上一版 | 結論 |
|---|---|---|---|---|---|---|
| v1 | 每 thread 1 個元素 | 220.9 | 906 | 98.8% | — | 有效：幾乎等於 copy |
| v2 | float4 向量化 | 221.3 | 904 | 98.5% | −0.18% | 無效（雜訊） |
| v3 | grid-stride，128 SM × 8 blocks | 226.3 | 884 | 96.5% | −2.26% | 無效且變慢 |

三個版本都達標（< 256.6 µs）。

## 差異拆解

**copy → v1（+2.8 µs）**
- `fmaxf` 的指令佔用率約 0.3%，而且和記憶體等待重疊，可以排除。
- 最可能是量測不對稱：solve 的計時多包含 `cudaDeviceSynchronize` 的 host 來回，copy kernel 沒有。這個偏差對三個版本相同，版本之間的比較仍然公平。

**v1 → v2（雜訊）**
- 需要的在途量 ≈ 917 GB/s × 500 ns（假設）≈ 459 KB；v1 提供 196,608 threads × 4 B ≈ 786 KB，已經足夠。
- v1 的記憶體指令只佔約 2.2% 的發射能力；兩版搬的 DRAM sector 數相同（625 萬）。float4 沒有可以改善的地方。

**v2 → v3（+5.0 µs）**
- 先排除駐留率：每 SM 最多 6 個 block，1,024 個 block 分 2 波；第二波仍有約 1.05 MB 在途量，吃得滿頻寬。
- 真正的差別是 block 存活時間：v2 約 7 µs，v3 約 166 µs。收尾時只要約 3% 的完成時間落差，就足以造成 5 µs 的損失。

## 待驗證

| 實驗 | 改動 | 預測 |
|---|---|---|
| A | copy 的計時也加上 `cudaDeviceSynchronize()` | copy ≈ 220–221 µs |
| B | `v3_bps6`（768 blocks，1 波） | 約 223–225 µs，仍比 v2 慢 |
| C | `v3_bps48`（6,144 blocks，8 波） | 約 221–222 µs，接近 v2 |

推翻條件：B 若回到 221 µs，代表波數本身才是主因，尾端效應的解釋不成立。B、C 已列在 `variants.txt`，`run.sh` 會一起跑。
