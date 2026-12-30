# 量測與分析方法

每一題都照同一套流程：先估上限，再寫版本，每個版本只改一件事，最後用計算解釋版本之間的差距。

## 1. 先估上限（寫程式之前）

| 項目 | 算式 |
|---|---|
| 總流量 Q | 讀取 bytes + 寫入 bytes |
| 計算量 W | 有效的 FLOP 數 |
| 算術強度 I | W ÷ Q |
| ridge point | FP32 峰值 ÷ 記憶體頻寬（RTX 4090 約 82 FLOP/B） |
| t_min | max(Q ÷ 頻寬, W ÷ FP32 峰值) |

I 小於 ridge point 為 memory-bound，指標用「有效頻寬 = Q ÷ 實測時間」；大於則為 compute-bound，指標用「達成 TFLOPS = W ÷ 實測時間」。

單位一律十進位：1 MB = 10⁶ B、1 GB/s = 10⁹ B/s。

## 2. 實務上限

規格頻寬實際上達不到，所以 memory-bound 題目的分母用同一張卡上量到的 copy kernel 頻寬（N = 25M，200 MB，遠大於 L2）。RTX 4090 上量到 917–923 GB/s，約規格的 91%（見 [hardware.md](hardware.md)）。

## 3. 計時

- 每個版本先暖機 5 次，再計時 50 次取中位數（GQA 為 20 次）。
- 用 CUDA event 計時，範圍包含 `solve` 裡的 `cudaDeviceSynchronize`。
- 資料小於 L2（72 MB）的題目，分成 cold（每次計時前先洗掉 L2）與 hot（資料留在 L2）兩種，並另外量「開銷底線」：與 solve 同結構但 kernel 是空的。
- LeetGPU 官方的計時方式：效能測試跑 15 次取中位數，每次都用新產生的輸入並先清空 L2，範圍是 solve 加上一次 device sync。

## 4. 正確性

- 邊界尺寸必測：1、非 32／256 的倍數、非向量寬度的倍數、題目上限。
- 輸出先填 NaN 或垃圾值，確認每個元素都有被寫到、輸出有被正確初始化。
- 浮點歸約的容許誤差隨 Σ|x| 放大。

## 5. 判讀規則

- 版本之間差異 < 1% 判為雜訊（copy kernel 重複量測的波動約 0.05%）。
- 每個差異都要拆解：列出可能原因 → 用算式逐一排除或確認 → 結論 → 驗證方式。估計用的數值（例如 DRAM 延遲）明確標示為假設。
- 預測與實測差超過 2 倍時，必須寫出原因。
- 結論被後續實驗推翻時，保留原本的推論並註明修正了什麼。

## 6. 常用分析公式

- **Little's law**：需要的在途資料量 = 頻寬 × 延遲；提供的在途量 = 駐留 thread 數 × 每 thread 在途 bytes。
- **駐留率與波數**：每 SM 駐留 block 數 = min(1536 ÷ threads, 24, register 限制, shared memory 限制)；波數 = ⌈總 block 數 ÷ (SM 數 × 每 SM 駐留 block 數)⌉。
- **指令佔用率**：(總 warp 指令數 ÷ SM 數) ÷ (時間 × 時脈 × 每 SM scheduler 數)。
- **bank conflict**：索引對 `threadIdx.x` 的係數為 k（以 4 B 為單位）時，衝突路數 = gcd(k, 32)。
