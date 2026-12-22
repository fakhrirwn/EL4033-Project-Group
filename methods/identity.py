"""Lower bound: predicts no motion. Template for new methods."""
import numpy as np
from arena.interface import Registrator


class Method(Registrator):
    name = "identity"

    def register(self, source, target):
        return np.eye(4)
