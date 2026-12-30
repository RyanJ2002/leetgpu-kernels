#!/usr/bin/env bash
# 在有 GPU 的機器上，編譯並執行某一題的所有版本，輸出存進該題的 results/。
#
# 用法：
#   ./scripts/run.sh leetgpu/02-relu            # 預設 -arch=sm_89（RTX 4090）
#   ./scripts/run.sh leetgpu/02-relu sm_90      # 換別張卡
#
# 版本清單：
#   題目資料夾裡有 variants.txt 時照它跑，每行「名稱 檔案 [額外 nvcc 參數]」，# 開頭為註解；
#   沒有的話，就跑資料夾裡所有 v*.cu。
#
# 結果檔名：results/<gpu>_<日期時間>_<commit>[-dirty].txt
#   -dirty 代表這題的程式碼有尚未 commit 的修改，數字可能對不上任何一個 commit。

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "用法：$0 <題目資料夾> [arch，預設 sm_89]" >&2
    exit 1
fi

root="$(git rev-parse --show-toplevel)"
cd "$root"
dir="${1%/}"
arch="${2:-sm_89}"

if [ ! -f "$dir/bench.cu" ]; then
    echo "找不到 $dir/bench.cu" >&2
    exit 1
fi

gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 \
       | sed 's/NVIDIA //; s/GeForce //; s/ /-/g' | tr 'A-Z' 'a-z')"
commit="$(git rev-parse --short HEAD 2>/dev/null || echo nocommit)"
dirty=""
if ! git diff --quiet HEAD -- "$dir" 2>/dev/null; then dirty="-dirty"; fi
stamp="$(date +%Y-%m-%d_%H%M)"

mkdir -p "$dir/results" build
out="$dir/results/${gpu}_${stamp}_${commit}${dirty}.txt"

{
    echo "# problem : $dir"
    echo "# date    : $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "# commit  : ${commit}${dirty}"
    echo "# arch    : $arch"
    echo "# nvcc    : $(nvcc --version | tail -n 1)"
    echo "# gpu     : $(nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv,noheader | head -n 1)"
    echo
} > "$out"

# 讀版本清單
variants=()
if [ -f "$dir/variants.txt" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%%#*}"
        [ -z "${line// }" ] && continue
        variants+=("$line")
    done < "$dir/variants.txt"
else
    for f in "$dir"/v*.cu; do
        name="$(basename "$f" .cu)"
        variants+=("$name $name.cu")
    done
fi

tag="$(echo "$dir" | tr '/' '_')"
for v in "${variants[@]}"; do
    read -r name file flags <<< "$v"
    bin="build/${tag}_${name}"
    echo "========== $name ($file ${flags:-}) ==========" | tee -a "$out"
    # shellcheck disable=SC2086
    nvcc -O3 -arch="$arch" -DSOLUTION="\"$file\"" ${flags:-} "$dir/bench.cu" -o "$bin"
    "$bin" 2>&1 | tee -a "$out"
    echo | tee -a "$out"
done

echo "結果已存到 $out"
