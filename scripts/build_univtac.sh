#!/usr/bin/env bash
# Build UniVTAC's pinned branch for SM89 in a separate prefix. Never modify TacMind's environment.
set -euo pipefail
umask 077
base="$(realpath "${1:?UniVTAC experiment directory}")"
stage="${2:?vcpkg, solver, runtime, bridge, curobo, or check}"
src="$base/UniVTAC"
env="$base/uipc311"
cuda="$env"
[[ "$base" == */runs/univtac_* && "$(git -C "$src" rev-parse HEAD)" == d541e5568227ca3b66104d294f63c80acad7c52c ]]
[[ -x "$env/bin/nvcc" && "$("$env/bin/nvcc" --version)" == *"release 12.6"* ]]
cd "$base"
log="$(mktemp "$base/${stage}.XXXXXXXX.log")"
echo "$log"
exec > "$log" 2>&1
export CONDA_PREFIX="$env" PATH="$env/bin:$PATH" PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$env/lib:${LD_LIBRARY_PATH:-}" CUDA_HOME="$cuda" CUDACXX="$cuda/bin/nvcc"
export CUDA_PATH="$cuda" CMAKE_CUDA_ARCHITECTURES=89 TORCH_CUDA_ARCH_LIST=8.9
export VCPKG_ROOT="$base/vcpkg" VCPKG_DISABLE_METRICS=1 VCPKG_MAX_CONCURRENCY=6
export XDG_CACHE_HOME="$base/.cache" VCPKG_DOWNLOADS="$base/.cache/vcpkg/downloads"
export CMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
export UNIVTAC_GCC12="$env/bin/x86_64-conda-linux-gnu-gcc" UNIVTAC_GXX12="$env/bin/x86_64-conda-linux-gnu-c++"
export CC="$src/scripts/toolchains/gcc12-system-ld" CXX="$src/scripts/toolchains/gxx12-system-ld"
export CUDAHOSTCXX="$CXX" MAX_JOBS=6 CMAKE_BUILD_PARALLEL_LEVEL=6 CMAKE_GENERATOR=Ninja
if [[ "$stage" == bridge || "$stage" == curobo ]]; then
    export CPATH="$cuda/targets/x86_64-linux/include:$cuda/targets/x86_64-linux/include/cccl${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$cuda/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=100
third="$src/third_party"
pkg="$third/TacEx/source"
pip=("$env/bin/python" -m pip install --progress-bar off)
stage_source() {
    local path="$1" rev="$2"
    git -C "$path" cat-file -e "$rev^{commit}"
    if [[ -z "$(git -C "$path" ls-files)" ]]; then git -C "$path" checkout --detach "$rev"; fi
    [[ "$(git -C "$path" rev-parse HEAD)" == "$rev" ]]
}
case "$stage" in
vcpkg)
    stage_source "$VCPKG_ROOT" dd3097e305afa53f7b4312371f62058d2e665320
    mkdir -p "$VCPKG_DOWNLOADS"
    if [[ ! -x "$VCPKG_ROOT/vcpkg" ]]; then "$VCPKG_ROOT/bootstrap-vcpkg.sh" -disableMetrics; fi
    "$VCPKG_ROOT/vcpkg" version
    ;;
solver)
    [[ -x "$VCPKG_ROOT/vcpkg" ]]
    # The GitHub tarball has been repacked. Pin the exact tag and independently
    # verify both files installed by the header-only port. No cached port edits.
    if [[ -d tinygltf296/.git ]]; then
        [[ "$(git -C tinygltf296 rev-parse HEAD)" == 26422192e2908a562b641175dde18489824e609e ]]
        echo "770167ec1f4cd7e74535cfcd5e28ad341c8692120eaf73e6ad2691aab6494364  tinygltf296/tiny_gltf.h" | sha256sum -c -
        echo "2ae461f8c8b78ed77c14e9c3b7e353ba277e44cb3dbfb5a6d380f76f2ae081a2  tinygltf296/LICENSE" | sha256sum -c -
        packed=f736b30a55fcbb3b80bf25240e0ab2f50c57c380e1425efc30ce1b987f9167ea4b56d98f89e34947c3d77f1fb0b895c01e2dbfa10ddf7210c320ec55fd77b700
        dest="$VCPKG_DOWNLOADS/syoyo-tinygltf-v2.9.6.tar.gz"
        if [[ ! -f "$dest" ]]; then
            git -C tinygltf296 archive --prefix=tinygltf-2.9.6/ --format=tar.gz HEAD > "$dest"
        fi
        echo "$packed  $dest" | sha512sum -c -
        export VCPKG_OVERLAY_PORTS="$base/ports"
        port="$VCPKG_OVERLAY_PORTS/tinygltf"
        mkdir -p "$port"
        cp "$VCPKG_ROOT/ports/tinygltf/vcpkg.json" "$port/"
        sed -E "s/SHA512 [a-f0-9]{128}/SHA512 $packed/" "$VCPKG_ROOT/ports/tinygltf/portfile.cmake" > "$port/portfile.cmake"
    fi
    "${pip[@]}" "setuptools==75.8.2" "setuptools-scm==8.1.0" "wheel==0.42.0" toml pybind11 mypy "numpy==1.26.4"
    "${pip[@]}" --no-build-isolation -v -e "$pkg/tacex_uipc"
    "$env/bin/python" -c 'import uipc; print(uipc.__file__)'
    ;;
runtime)
    "${pip[@]}" torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
    "${pip[@]}" --no-build-isolation flatdict==4.0.1
    # Isaac Lab v2.3.0 comes from the pinned checkout, including apps/*.kit.
    "${pip[@]}" --no-build-isolation -e "$pkg/tacex" -e "$pkg/tacex_assets"
    "${pip[@]}" transforms3d tetgen "polyscope>=2.5,<3" omegaconf "numpy==1.26.4" h5py einops \
        "opencv-python-headless<4.12" tqdm scipy imageio av "gymnasium==1.2.1" trimesh open3d prettytable
    ;;
bridge)
    # Install compiled extensions separately so the host can reuse its Isaac
    # interpreter. No changes to the working TacMind or OpenViTac environments.
    stage_source "$third/curobo" ebb71702f3f70e767f40fd8e050674af0288abe8
    mkdir -p bridge
    if [[ ! -d bridge/curobo ]]; then
        "${pip[@]}" --target "$base/bridge" --no-deps --no-build-isolation "$third/curobo"
    fi
    "${pip[@]}" --target "$base/bridge" --no-deps --no-build-isolation \
        "antlr4-python3-runtime==4.9.3" "omegaconf==2.3.0" "transforms3d==0.4.2" "polyscope==2.6.1" "decorator<6" \
        "pydantic==1.10.21" "pyyaml==6.0.3"
    # cuRobo's point cloud goes through trimesh.voxel.ops at task initialization.
    "${pip[@]}" --target "$base/bridge" --no-deps --only-binary=:all: \
        scikit-image==0.25.2 lazy-loader==0.4 imageio==2.37.0 tifffile==2025.3.30 rtree==1.4.1
    PYTHONPATH="$base/bridge" "$env/bin/python" -c 'import torch, torch_scatter, uipc, curobo, omegaconf; assert torch.version.cuda == "12.6"; print(curobo.__file__)'
    touch bridge/.ready
    ;;
curobo)
    stage_source "$third/curobo" ebb71702f3f70e767f40fd8e050674af0288abe8
    if [[ ! -e bridge/.ready ]]; then "${pip[@]}" --no-build-isolation -e "$third/curobo"; fi
    ;;
check)
    PYTHONPATH="$base/bridge" "$env/bin/python" -c 'import torch, torch_scatter, uipc, curobo; assert torch.version.cuda == "12.6"; print(torch.__version__,torch.version.cuda,uipc.__file__)'
    "$env/bin/python" -m pip freeze
    ;;
*) exit 2 ;;
esac
echo "COMPLETE $stage"
