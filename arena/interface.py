"""The contract every method (classical or DL) must follow."""
from abc import ABC, abstractmethod
import numpy as np


class Registrator(ABC):
    name = "unnamed"

    @abstractmethod
    def register(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        """source (N,3), target (M,3) in metres, each in its own sensor frame.

        Return a 4x4 T in SE(3) with  target ~= R @ source + t.
        Initial guess is identity. No access to ground truth.
        Load weights and set up in __init__ (not timed).
        """
