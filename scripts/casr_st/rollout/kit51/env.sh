# Source this file from a private release built by build.sh, inside a leased Bash.
# This helper acquires no locks and starts no Kit or task.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf '%s\n' 'Source the installed env.sh in the leased process.' >&2
    exit 2
fi
_casr_kit51_enable() {
    local release uuid data implicit
    release=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || return 1
    uuid=${CASR_GPU_UUID:-}
    [[ "$uuid" =~ ^GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$ ]] || return 1
    [[ "${CUDA_VISIBLE_DEVICES:-}" == "$uuid" ]] || return 1
    [[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]] || return 1
    [[ -n "${VK_ICD_FILENAMES:-}" && -r "$VK_ICD_FILENAMES" && "${VK_ICD_FILENAMES##*/}" == nvidia_icd.json ]] || return 1
    [[ -z "${VK_DRIVER_FILES:-}${VK_ADD_DRIVER_FILES:-}${CASR_DISABLE_KIT51_NATIVE_COMPAT:-}" ]] || return 1
    [[ -z "${PROBE_VK:-}${CASR_REPAIR_KIT_51:-}${CASR_KIT51_NATIVE_COMPAT:-}" ]] || return 1
    (cd "$release" && sha256sum --quiet -c files.sha256) || return 1
    data="$release/data"
    implicit="$data/vulkan/implicit_layer.d"
    export XDG_DATA_DIRS="$data:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"
    export VK_ADD_IMPLICIT_LAYER_PATH="$implicit${VK_ADD_IMPLICIT_LAYER_PATH:+:$VK_ADD_IMPLICIT_LAYER_PATH}"
    export CASR_GPU_UUID CUDA_VISIBLE_DEVICES
    export CASR_KIT51_NATIVE_COMPAT=1
}
if ! _casr_kit51_enable; then
    unset -f _casr_kit51_enable
    printf '%s\n' 'Kit 5.1 compatibility activation failed. Check lease, native NVIDIA ICD and release hashes.' >&2
    return 1
fi
unset -f _casr_kit51_enable
