"""Writer for VTK XML unstructured grids (``.vtu``, ParaView).

Binary, zlib compressed data arrays in the layout of VTK's
``vtkZLibDataCompressor`` (the format meshio writes as well).  Compression
level 1 instead of zlib's default 6: the files of FE fields are as small
(ratio about 2 either way) and writing is about 3x faster, which dominates
the run time of examples that export every time step.
"""

from __future__ import annotations

import base64
import zlib
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

__all__ = ["VTK_CELL_TYPES", "write_vtu"]

VTK_CELL_TYPES = {"vertex": 1, "line": 3, "triangle": 5, "tetra": 10}
_VTK_DTYPES = {"f8": "Float64", "f4": "Float32", "i8": "Int64", "i4": "Int32", "u1": "UInt8"}
_BLOCK = 32768  # uncompressed bytes per compressed block, as in VTK


def _as_vtk_array(a):
    a = np.asarray(a)
    if a.dtype == bool:
        a = a.astype(np.uint8)
    elif np.issubdtype(a.dtype, np.integer) and a.dtype.str[1:] not in _VTK_DTYPES:
        a = a.astype(np.int64)
    elif np.issubdtype(a.dtype, np.floating) and a.dtype.str[1:] not in _VTK_DTYPES:
        a = a.astype(np.float64)
    if np.iscomplexobj(a):
        raise TypeError("complex arrays have no VTK type; write the real and imaginary part")
    return np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))


def _encode(a, level):
    """Base64 of the block header and of the zlib compressed blocks (UInt64 header)."""
    data = a.tobytes()
    blocks = [zlib.compress(data[i:i + _BLOCK], level) for i in range(0, len(data), _BLOCK)]
    last = len(data) - (len(blocks) - 1) * _BLOCK if blocks else 0
    header = np.array([len(blocks), _BLOCK, last] + [len(b) for b in blocks], dtype="<u8")
    return base64.b64encode(header.tobytes()).decode() + base64.b64encode(b"".join(blocks)).decode()


def _data_array(name, a, level):
    a = _as_vtk_array(a)
    ncomp = f' NumberOfComponents="{a.shape[1]}"' if a.ndim == 2 else ""  # scalars: no attribute
    name = f" Name={quoteattr(name)}" if name else ""
    return (f'<DataArray type="{_VTK_DTYPES[a.dtype.str[1:]]}"{name}{ncomp} '
            f'format="binary">{_encode(a, level)}</DataArray>')


def write_vtu(path, points, cells, cell_type, point_data=None, cell_data=None, level=1):
    """Write one cell block (``cells`` (M, k) node indices of ``cell_type``) to ``path``.

    ``points`` (N, 3); ``point_data`` {name: (N,) or (N, c)}, ``cell_data``
    {name: (M,) or (M, c)}, real arrays.  ``level`` is the zlib level.
    """
    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells)
    m, k = cells.shape
    out = ['<?xml version="1.0"?>',
           '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64" '
           'compressor="vtkZLibDataCompressor">',
           "<UnstructuredGrid>", f'<Piece NumberOfPoints="{points.shape[0]}" NumberOfCells="{m}">']
    for tag, data in (("PointData", point_data), ("CellData", cell_data)):
        if data:
            out += [f"<{tag}>"] + [_data_array(name, a, level) for name, a in data.items()] + [f"</{tag}>"]
    idx = np.int32 if max(points.shape[0], m * k) < 2**31 else np.int64  # int32: half the bytes to compress
    out += ["<Points>", _data_array("", points, level), "</Points>", "<Cells>",
            _data_array("connectivity", cells.astype(idx).ravel(), level),
            _data_array("offsets", np.arange(1, m + 1, dtype=idx) * k, level),
            _data_array("types", np.full(m, VTK_CELL_TYPES[cell_type], dtype=np.uint8), level),
            "</Cells>", "</Piece>", "</UnstructuredGrid>", "</VTKFile>"]
    path = Path(path)
    path.write_text("\n".join(out) + "\n", encoding="ascii")
    return path
