# Resolve the full model and the two modality ablations.
VARIANTS_KNOWN="full graph images"

variant_dispatch() {
    local script="$1"; shift
    local list="${VARIANT:-full}" v rc=0
    [ "$list" = all ] && list=full,graph,images
    case "$list" in *,*) ;; *) return 0 ;; esac
    local -a vs=()
    IFS=',' read -r -a vs <<< "$list"
    for v in "${vs[@]}"; do   # проверяем все до старта, чтобы не упасть посередине
        v="${v//[[:space:]]/}"
        case " $VARIANTS_KNOWN " in *" $v "*) ;; *)
            echo "VARIANT: неизвестный вариант '$v' (можно: $VARIANTS_KNOWN, all)" >&2; exit 2 ;;
        esac
    done
    for v in "${vs[@]}"; do
        v="${v//[[:space:]]/}"
        echo "[variant] ===== $v ====="
        if [ -n "${OUT_ROOT:-}" ]; then
            VARIANT="$v" OUT_ROOT="$OUT_ROOT/$v" bash "$script" "$@" || rc=1
        else
            VARIANT="$v" bash "$script" "$@" || rc=1
        fi
    done
    exit "$rc"
}

variant_resolve() {
    VARIANT="${VARIANT:-full}"
    case "$VARIANT" in
        full)   VARIANT_OVERRIDE='{}';                   VARIANT_DIR=runs/full ;;
        graph)  VARIANT_OVERRIDE='{"use_map": false}';   VARIANT_DIR=runs/graph ;;
        images) VARIANT_OVERRIDE='{"use_graph": false}'; VARIANT_DIR=runs/images ;;
        *) echo "VARIANT должен быть full, graph, images, список через запятую или all (сейчас: $VARIANT)" >&2
           exit 2 ;;
    esac
    if [ -z "${CONFIG_OVERRIDE:-}" ]; then CONFIG_OVERRIDE='{}'; fi
}
