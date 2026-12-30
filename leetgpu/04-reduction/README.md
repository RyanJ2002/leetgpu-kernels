# 04 Reduction（Medium｜Reduction）

> **The cost of a reduction is per-block overhead, not the additions.** Same-address `atomicAdd` serialization (~1.5 ns each) dominates v1/v2; thread coarsening cuts L2-resident time 2.9×. The cold-cache number is likely inflated by the harness itself (dirty L2 lines from the flush), pending verification.

原始輸出：[`results/rtx-4090_2026-11-19_pre-repo.txt`](results/rtx-4090_2026-11-19_pre-repo.txt)

## 上限估算（RTX 4090，N = 4,194,304）

| 項目 | 算式 | 結果 |
|---|---|---|
| 總流量 Q | 只讀 input（output 只有 4 B） | 16.78 MB |
| 算術強度 I | 4.19 × 10⁶ ÷ 1.678 × 10⁷ | 0.25 FLOP/B → memory-bound |
| t_min（規格頻寬） | 1.678 × 10⁷ ÷ 1.008 × 10¹² | 16.6 µs |
| 實務上限 | copy kernel（N = 25M） | 917 GB/s → 18.3 µs |
| 固定開銷 | memset + 空 kernel + sync | 5.2 µs（t_min 的 31%，不可忽略） |
| 目標（75%） | 1.678 × 10⁷ ÷ (0.75 × 917 GB/s) | kernel 部分 24.4 µs |

資料小於 L2（72 MB），所以分 cold 與 hot 兩種量測，主要指標用「cold 扣掉開銷底線」。

## 版本紀錄

| 版本 | 改動 | cold (µs) | cold − 開銷 (µs) | 佔上限 | hot (µs) | vs 上一版（cold） | 結論 |
|---|---|---|---|---|---|---|---|
| v1 | shared memory 樹狀歸約 + 16,384 次 atomic | 37.9 | 32.8 | 55.8% | 29.7 | — | 基準 |
| v2 | warp shuffle | 38.9 | 33.8 | 54.1% | 28.4 | −2.6% | 無效：atomic 次數沒變 |
| v3 | coarsening + float4 + 768 blocks（一波） | 33.5 | 28.4 | 64.5% | 9.9 | +13.9% | 有效：hot 快 2.9 倍 |

暫定未達標（64.5% < 75%），但 cold 的量測方式可能偏高，要先跑實驗 A 才能判定。

## 差異拆解

**v1 為什麼只有 55.8%**
- 用 hot 分離成本：v1 hot 扣掉開銷 24.5 µs，v3 只要 4.7 µs，所以 v1 至少有約 20 µs 是晶片內部的成本。
- 歸約樹加 sync 估計約 3 µs（每輪 40 cycle 為假設），不足以解釋。
- 16,384 次 atomic 打在同一個位址，只能排隊：v1 反推每次 1.50 ns、v2 每次 1.42 ns，兩版次數相同、單次時間也相同，量級合理（約 3.5–3.8 cycle）。這是從數據反推的假設，不是規格值。

**v1 → v2（shuffle 沒效）**
- shuffle 省掉的是歸約樹，預期約 2 µs；hot 實測省 1.3 µs，量級一致。
- 但它只優化了約 5% 的時間，主要成本（atomic）完全沒變。

**v2 → v3（hot 快 2.9 倍，cold 只快 13.9%）**
- atomic 從 16,384 次降到 768 次，每個 block 處理的元素從 256 個增加到約 5,461 個，固定成本被攤薄 21 倍。
- cold 卡在 DRAM 端的 28.4 µs，而不是 18.3 µs。在途量足夠（最後一輪仍有 1.05 MB），所以嫌疑在 harness：用 `cudaMemset` 寫 128 MB 洗 L2，會留下約 72 MB 的髒資料，solve 每讀一條就要先寫回一條。
- 若差距全部來自寫回，寫回量約 9.3 MB，約為讀取量的 55%。這是量測方法的問題，不是 kernel 的問題，待實驗 A 確認。

**浮點誤差**：主要來自依序相加的鏈長。v1 的 atomic 鏈長 16,384、v3 只有 768，√(16,384 ÷ 768) ≈ 4.6，與實測誤差比約 3.5 倍的量級一致。

## 待驗證

| 實驗 | 改動 | 預測 |
|---|---|---|
| A | 改用「讀取 128 MB 的 kernel」洗 L2，讓 L2 留下乾淨的資料 | v3 cold − 開銷降到約 19–22 µs，達標 |
| B | v2 去掉 atomic，改寫入 `partials[blockIdx.x]` | hot 從 28.4 µs 降到約 8–11 µs |
| C | 開銷底線拿掉 memset | 少約 1–2 µs |
| D | v1、v2 的 cold 各重複 3 次 | 波動若超過 1 µs，v2 的「變慢」改判為雜訊 |
| E | v3 改成 scalar 迴圈（不用 float4、不需要尾巴） | hot 與 v3 差 1–3% 以內 |

推翻條件：A 若 v3 仍約 28 µs，代表寫回不是主因；B 若 hot 仍約 27 µs，代表瓶頸是每個 block 的固定成本而不是 atomic。
