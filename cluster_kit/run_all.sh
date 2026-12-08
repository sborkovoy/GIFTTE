#!/usr/bin/env bash
# Все города подряд: каждая подпапка $DATA_ROOT (или список CITIES через запятую).
# Город с готовым <OUT_ROOT>/<city>/metrics.json пропускается, поэтому скрипт можно перезапускать.
# usage: [VARIANT=full|graph|images|graph,images|all] bash run_all.sh [доп. аргументы giftte_lab.train]
set -uo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$KIT/variant.sh"
variant_dispatch "${BASH_SOURCE[0]}" "$@"   # несколько вариантов: по очереди, затем выход
variant_resolve
DATA_ROOT="${DATA_ROOT:-$KIT/dataset}"
OUT_ROOT="${OUT_ROOT:-$KIT/$VARIANT_DIR}"
PYTHON="${PYTHON:-python}"
export VARIANT CONFIG_OVERRIDE DATA_ROOT OUT_ROOT PYTHON PYTHONUTF8=1

IFS=',' read -r -a cities <<< "${CITIES:-abakan,omsk,harbin,beijing,porto}"

failed=()
for c in "${cities[@]}"; do
    if [ -f "$OUT_ROOT/$c/metrics.json" ]; then
        echo "[all] $c: уже есть metrics.json, пропуск"
        continue
    fi
    bash "$KIT/run_city.sh" "$c" "$@" || failed+=("$c")
done
if [ ${#failed[@]} -gt 0 ]; then
    echo "[all] с ошибкой: ${failed[*]}" >&2
    exit 1
fi
