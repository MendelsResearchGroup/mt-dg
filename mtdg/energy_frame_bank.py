"""Aligned structural descriptors plus whole-system potential energy per frame."""
import numpy as np
from .frame_bank import FrameBank


class EnergyFrameBank:
    def __init__(self, names, frame_root, energy_path, temperatures=None):
        self.structural = FrameBank(names, frame_root, temperatures)
        self.names, self.keys = self.structural.names, self.structural.keys
        self.nt, self.nf, self.temps = self.structural.nt, self.structural.nf, self.structural.temps
        with np.load(energy_path) as source:
            indices = [list(source['mutants']).index(name) for name in names]
            ti = [list(source['temperatures']).index(t) for t in self.temps]
            self.energy = source['energies'][indices][:, ti].reshape(len(self.keys), self.nf)
        if not np.isfinite(self.energy).all():
            raise ValueError('Nonfinite frame energy')

    def row(self, index):
        return np.column_stack((self.structural.row(index), self.energy[index])).astype('float32')

    sample = FrameBank.sample
