#!/usr/bin/env bash
# Usage: [VARIANT=full|graph|images|all] bash run_city.sh CITY [training options].
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$KIT/variant.sh"
variant_dispatch "${BASH_SOURCE[0]}" "$@"   # несколько вариантов: по очереди, затем выход
variant_resolve
CITY="${1:?usage: bash run_city.sh <city> [extra args]}"; shift
DATA_ROOT="${DATA_ROOT:-$KIT/dataset}"
OUT_ROOT="${OUT_ROOT:-$KIT/$VARIANT_DIR}"
WORKERS="${WORKERS:-3}"
PYTHON="${PYTHON:-python}"
BUNDLE="$DATA_ROOT/$CITY"
OUT="$OUT_ROOT/$CITY"

export PYTHONPATH="$KIT/code" PYTHONUTF8=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # детерминированный cuBLAS (deterministic=true в конфиге)
# кэш скомпилированных numba-функций: в OUT_ROOT, чтобы работало и при code/ только на чтение
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$OUT_ROOT/.numba_cache}"

CONFIG="$("$PYTHON" -c 'import json, sys
c = json.load(open(sys.argv[1], encoding="utf-8"))
for o in sys.argv[2:]:
    c.update(json.loads(o))
print(json.dumps(c))' "$KIT/final_config.json" "$VARIANT_OVERRIDE" "$CONFIG_OVERRIDE")"

mkdir -p "$OUT"
"$PYTHON" "$KIT/check_data.py" "$BUNDLE"
echo "[run] $CITY variant=$VARIANT -> $OUT (workers=$WORKERS)"
"$PYTHON" -u -m giftte_lab.train --bundle "$BUNDLE" --out "$OUT" \
    --config "$CONFIG" \
    --workers "$WORKERS" --keep-ckpt "$@" 2>&1 | tee "$OUT/train.log"
