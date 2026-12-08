"""Uncertainty quantification: distribution of a model output under random inputs.

* :class:`DDI`: direct domain integration over a tensor grid (port of DDI.m),
* :class:`SROM`: stochastic reduced order model (port of SROM.m),
* :class:`PCE`: polynomial chaos expansion (spectral projection or regression),
* :func:`makedist`: MATLAB ``makedist`` names -> frozen ``scipy.stats`` distributions.

Each method takes frozen ``scipy.stats`` distributions of independent inputs, gives the points
(``samples``) at which to evaluate the model, and turns the model outputs there into a distribution.
"""

from .ddi import DDI
from .distributions import makedist
from .pce import PCE, multi_indices
from .srom import SROM

__all__ = ["DDI", "PCE", "SROM", "makedist", "multi_indices"]
