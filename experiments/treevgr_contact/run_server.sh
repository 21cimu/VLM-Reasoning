#!/usr/bin/env bash
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
method="${1:?Select attention, vrga, vrr, adaptvis, ars, revisit, geometry, or deepscan}"
action="${2:?Select audit, fit, smoke, dev, freeze, test, occlusion, or guardrail}"
python_bin="${PYTHON_BIN:-python}"
study="${TREEVGR_STUDY:?Set TREEVGR_STUDY to the stage-one directory}"
contact="$study/03_datasets/vcoco_contact.jsonl"
occ="$study/03_datasets/instaorder_occ.jsonl"
output="${CONTACT_OUT:-$PWD/outputs/treevgr_modules}/$method"
frozen="$output/frozen.json"
held=("$contact" "$occ")
if [[ -n "${GUARDRAIL_MANIFEST:-}" ]]; then
    held+=("$GUARDRAIL_MANIFEST")
fi

experiment() {
    "$python_bin" "$here/experiment.py" "$1" --method "$method" "${@:2}"
}

run() {
    local method_args=()
    case "$method" in
        ars)
            method_args=(--ars-heads "$output/heads.json") ;;
        vrga)
            method_args=(--vrga-root "${VRGA_ROOT:?Set VRGA_ROOT to the pinned author checkout}") ;;
        geometry)
            method_args=(--moge "${MOGE_SNAPSHOT:?Set MOGE_SNAPSHOT to the MoGe-2 checkpoint file}"
                         --sam "${SAM2_SMALL_CHECKPOINT:?Set SAM2_SMALL_CHECKPOINT}"
                         --geometry-device "${GEOMETRY_DEVICE:-cuda:0}") ;;
        deepscan)
            method_args=(--deepscan-root "${DEEPSCAN_ROOT:?Set DEEPSCAN_ROOT to the pinned checkout}")
            export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1"
            export no_proxy="${no_proxy:+$no_proxy,}localhost,127.0.0.1" ;;
    esac
    experiment run --model-root "${VLM_MODEL_ROOT:?Set VLM_MODEL_ROOT}" --study "$study" "${method_args[@]}" "$@"
}

case "$action" in
    fit)
        if [[ "$method" != ars ]]; then
            echo 'The fit action is for ARS head selection.' >&2
            exit 2
        fi
        experiment ars-fit --dataset "${ARS_FIT_DEV:-${CONTACT_DEV:?Set CONTACT_DEV or ARS_FIT_DEV}}" \
            --model-root "${VLM_MODEL_ROOT:?Set VLM_MODEL_ROOT}" --study "$study" --held-out "${held[@]}" \
            --out "$output/heads.json" ;;
    audit)
        experiment audit --dataset "${CONTACT_DEV:?Set CONTACT_DEV}" --held-out "${held[@]}" ;;
    smoke)
        run --dataset "${CONTACT_DEV:?Set CONTACT_DEV}" --held-out "${held[@]}" --split smoke --limit "${SMOKE_N:-3}" \
            --resume --out "$output/smoke.jsonl" ;;
    dev)
        run --dataset "${CONTACT_DEV:?Set CONTACT_DEV}" --held-out "${held[@]}" --split dev --resume --out "$output/dev.jsonl" ;;
    freeze)
        experiment freeze --dataset "${CONTACT_DEV:?Set CONTACT_DEV}" --held-out "${held[@]}" \
            --predictions "$output/dev.jsonl" --out "$frozen" ;;
    test|occlusion|guardrail)
        dataset="$contact"
        task=contact
        review=()
        case "$action" in
            test)
                if [[ -n "${CONTACT_REVIEW:-}" ]]; then review=(--review "$CONTACT_REVIEW"); fi ;;
            occlusion) dataset="$occ"; task=occlusion ;;
            guardrail) dataset="${GUARDRAIL_MANIFEST:?Set GUARDRAIL_MANIFEST to a frozen labeled hold-out manifest}"; task=guardrail ;;
        esac
        if [[ "$method" == geometry && "$task" != contact ]]; then
            echo 'The geometry veto is only defined for contact.' >&2
            exit 2
        fi
        run --dataset "$dataset" --split test --task "$task" --frozen "$frozen" \
            --resume --out "$output/$action.jsonl"
        experiment report --dataset "$dataset" --task "$task" --frozen "$frozen" \
            --predictions "$output/$action.jsonl" --out "$output/$action.report.json" "${review[@]}" ;;
    *) echo "Unknown server action: $action" >&2; exit 2 ;;
esac
