"""Factory names for local benchmark releases."""

from .base import EpisodeDataset
from .openvitac import OpenViTacDataset
from .tacmind import TacMindDataset
from .tactile_bench import TactileBenchDataset


DATASET_FACTORIES = {
    "openvitac": OpenViTacDataset,
    "tacmind": TacMindDataset,
    "tactile-bench": TactileBenchDataset,
}


def open_dataset(name: str, **kwargs) -> EpisodeDataset:
    try:
        factory = DATASET_FACTORIES[name]
    except KeyError as error:
        raise ValueError(f"Unknown benchmark {name!r}. Choose from {', '.join(DATASET_FACTORIES)}.") from error
    return factory(**kwargs)
