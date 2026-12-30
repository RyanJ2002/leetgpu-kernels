# 03 Matrix Transpose（Easy｜資料搬移）

> **Shared-memory tiling is 3.0× faster than the naive kernel (91% of the copy ceiling).** Padding removes a real 32-way bank conflict but gives zero speedup: the shared-memory pipeline is only ~33% busy, overlapped with DRAM traffic.

原始輸出：[`results/rtx-4090_2026-11-17_pre-repo.txt`](results/rtx-4090_2026-11-17_pre-repo.txt)

## 上限估算（RTX 4090，rows = 7,000、cols = 6,000）

| 項目 | 算式 | 結果 |
|---|---|---|
| 總流量 Q | 讀 168 MB + 寫 168 MB | 336 MB，與 copy 相同 |
| 算術強度 I | 沒有算術 | 0 → 純 memory-bound |
| t_min（規格頻寬） | 3.36 × 10⁸ ÷ 1.008 × 10¹² | 333.3 µs |
| 實務上限 | copy kernel 實測 | 922 GB/s → 364.4 µs |
| 目標時間（75%） | 364.4 ÷ 0.75 | 485.9 µs |

搬的 bytes 和 copy 一樣多，差距全部來自存取順序。

## 版本紀錄

| 版本 | 改動 | 時間 (µs) | 有效頻寬 (GB/s) | 佔上限 | vs 上一版 | 結論 |
|---|---|---|---|---|---|---|
| v1 | 直接轉置定址 | 1,207.0 | 278 | 30.2% | — | 未達標；預測（60–75%）錯了超過 2 倍 |
| v2 | 32×32 shared memory tile | 400.4 | 839 | 91.0% | 快 3.01 倍 | 有效 |
| v3 | tile 加 padding（32×33） | 400.4 | 839 | 91.0% | 0% | 無效（雜訊） |

三個版本的 block 形狀和每個 thread 的工作量完全相同，相鄰兩版只差一件事。

## 差異拆解

**copy → v1（慢 3.3 倍）**
- 讀取：warp 讀同一列 32 個連續 float = 4 個 sector。
- 寫入：相鄰 thread 相隔 rows × 4 = 28,000 B，每個 thread 各佔一個 sector、使用率 12.5%。
- 交易數 = 525 萬 + 4,200 萬 = 4,725 萬，是 copy 的 4.5 倍；時間慢 3.3 倍，量級吻合，交易數是主因。
- 修正：原本預測「L2 會合併相鄰 warp 的寫入，代價不大」被推翻。就算 L2 有合併，代價也已經發生在合併之前的交易階段。

**v1 → v2（快 3.0 倍）**
- shared memory 讓 global 的讀和寫都 coalesced，交易數降到 1,050 萬，是 v1 的 22%。
- 在途量約 1.5 MB，大於需要的 461 KB，`__syncthreads` 把讀寫分成兩階段並沒有讓頻寬吃不滿。
- v2 和 copy 仍差 36 µs（9.9%）：約 3 µs 是量測不對稱，其餘推測是 DRAM 區域性較差（每 128 B 就跳 24,000 或 28,000 B），待 ncu 確認。

**v2 → v3（無效）**
- v2 讀 `tile[threadIdx.x][...]` 時 bank = (32·tx + c) mod 32 = 常數 → 32-way 衝突；v3 的列寬 33 讓 bank = (tx + c) mod 32，衝突消失。衝突是真的，也真的被消除了。
- 但 v2 的 shared memory 管線總共約 130 µs 的工作量，只佔 kernel 時間的 33%，而且和 DRAM 等待重疊，不在關鍵路徑上。
- 通則：bank conflict 的代價要和 kernel 時間比較。transpose 每個元素只經過 shared memory 一次；matmul 會重複讀數十次，padding 才會關鍵。

## 待驗證（ncu）

```bash
ncu -k matrix_transpose_kernel --launch-skip 12 --launch-count 1 \
    --metrics dram__bytes_write.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    ./build/leetgpu_03-matrix-transpose_v1
```

| 指標 | v1 預測 | v2 預測 | v3 預測 |
|---|---|---|---|
| DRAM 寫入 bytes | ≈ 168 MB | ≈ 168 MB | ≈ 168 MB |
| global store sector 數 | ≈ 4,200 萬 | ≈ 525 萬 | ≈ 525 萬 |
| shared load bank conflict 數 | 0 | ≈ 4,080 萬 | ≈ 0 |

推翻條件：v1 的 DRAM 寫入若遠大於 168 MB，代表 L2 沒有合併，DRAM bytes 才是主因。
