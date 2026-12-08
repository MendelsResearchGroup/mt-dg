"""Read aligned descriptor frames in mutant, temperature, starting-structure order."""
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=768)
def file_array(path):
    return np.load(path, mmap_mode='r')


class FrameBank:
    def __init__(self, names, root, temperatures=None):
        self.root = Path(root)
        self.names = list(names)
        self.temps = np.array(range(340, 521, 20) if temperatures is None else temperatures)
        self.keys = [f'{mutant}__{temp}K__{start}' for mutant in names
                     for temp in self.temps for start in ('folded', 'unfolded')]
        self.nf = len(self.row(0))
        self.nt = len(self.temps)

    def row(self, index: int) -> np.ndarray:
        path = self.root / 'short_dense' / f'{self.keys[index]}.npy'
        return file_array(str(path))[::10, :70]

    def sample(self, indices, count: int, rng=None) -> np.ndarray:
        samples = []
        for index in indices:
            size = min(count, self.nf)
            ids = (rng.choice(self.nf, size, replace=False) if rng is not None
                   else np.linspace(0, self.nf - 1, size, dtype=int))
            samples.append(self.row(index)[ids])
        return np.concatenate(samples)
