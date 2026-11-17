"""Helpers shared by the element classes."""

import numpy as np


def tabulate(f, l):
    """Evaluate a lambdified nested-list function at the points ``l`` (Nq, dim).

    ``f`` returns a list of rows; entries that are constants come back as
    Python scalars, so every entry is broadcast to length Nq.  Returns an
    array of shape (Nq, rows, cols).
    """
    l = np.atleast_2d(np.asarray(l, dtype=float))
    nq = l.shape[0]
    rows = f(*l.T)
    out = np.array([[np.broadcast_to(np.asarray(e, dtype=float), (nq,)) for e in row] for row in rows])
    return np.moveaxis(out, -1, 0)
