"""List release metadata or inspect the schema of a local episode file."""

import argparse
import json
from pathlib import Path


HF_ROOTS = {
    "FVL-Lab/OpenViTac": (
        "Real_world/Xense/insert_USB", "Real_world/Xense/gear_assembly",
        "Real_world/Xense/insert_block_v1", "Simulation/Xense/insert_USB",
    ),
    "JiaxinShi/TacMind-Bench": (
        "releases/gsmini/hdf5/precision/04", "releases/gsmini/hdf5/dynamic/00", "docs",
    ),
    "SKKU-URP-Tactile/tactile-bench": ("tb_insert_hdmi", "tb_bottle_stand_up", "grasp_fragile_chip"),
}
SMALL_METADATA_LIMIT = 1_000_000


def fetch_metadata(args):
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_download, hf_hub_url

    api = HfApi()
    repo = args.repo
    revision = api.repo_info(repo, repo_type="dataset", revision=args.revision).sha
    print(f"revision {repo} {revision}", flush=True)
    allowed = {"README.md"}
    if repo.startswith("SKKU-URP-Tactile/"):
        allowed.add("episodes.jsonl")
    for root in HF_ROOTS[repo]:
        paths = (root, f"{root}/meta") if repo.startswith("FVL-Lab/") else (root,)
        for path in paths:
            entries = api.list_repo_tree(repo, path_in_repo=path, repo_type="dataset",
                                         revision=revision, recursive=path == "docs")
            for entry in entries:
                print(entry.path, flush=True)
                name = Path(entry.path).name
                if (name in {"README.md", "info.json", "episodes.jsonl", "dataset_metadata.json", "collection.json"}
                        or path == "docs" and entry.path.endswith(".md")):
                    allowed.add(entry.path)
    for filename in sorted(allowed):
        url = hf_hub_url(repo, filename, repo_type="dataset", revision=revision)
        size = get_hf_file_metadata(url).size
        if size is None or size > SMALL_METADATA_LIMIT:
            print(f"skipping {filename}, metadata byte size {size}")
            continue
        local = hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                                local_dir=args.output / repo.split("/", 1)[1])
        print(local)
        if filename.endswith("/meta/info.json"):
            info = json.loads(Path(local).read_text(encoding="utf-8"))
            fields = {key: {k: feature[k] for k in ("dtype", "shape")} for key, feature in info["features"].items()}
            print(json.dumps({"fps": info["fps"], "codebase_version": info["codebase_version"], "features": fields}))


def inspect_parquet(path):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as file:
        names = file.schema_arrow.names
        print(file.schema_arrow.remove_metadata())
        print("rows", file.metadata.num_rows, "row_groups", file.num_row_groups)
        candidates = [name for name in names if any(word in name.lower() for word in ("action", "command", "target"))]
        print("command-like columns", json.dumps(candidates))


def inspect_hdf5(path):
    import h5py

    with h5py.File(path, "r") as file:
        print("root attrs", sorted(file.attrs))

        def describe(name, item):
            if isinstance(item, h5py.Dataset):
                print(name, item.shape, item.dtype, "vlen", h5py.check_vlen_dtype(item.dtype))
            elif item.attrs:
                print(name, "attrs", sorted(item.attrs))

        file.visititems(describe)
        data = file.get("data")
        if data is not None and "env_args" in data.attrs:
            env = json.loads(data.attrs["env_args"])
            keys = ("format", "control_dt", "physics_dt", "joint_action", "gripper_action")
            contract = {key: env[key] if key in env else "not present" for key in keys}
            print(json.dumps(contract, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    metadata = subparsers.add_parser("hf-metadata")
    metadata.add_argument("repo", choices=HF_ROOTS)
    metadata.add_argument("--revision", default="main")
    metadata.add_argument("--output", type=Path, default=Path("work/bench/meta"))
    schema = subparsers.add_parser("schema")
    schema.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "hf-metadata":
        fetch_metadata(args)
    else:
        for path in args.files:
            print(path)
            if path.suffix == ".parquet":
                inspect_parquet(path)
            elif path.suffix in (".h5", ".hdf5"):
                inspect_hdf5(path)
            else:
                parser.error(f"Expected local .parquet, .h5 or .hdf5, got {path}")


if __name__ == "__main__":
    main()
