"""Simplicial meshes, port of ofem_v2.Geometry.

Meshes are read directly from the gmsh Python API (``Geometry.from_gmsh``)
so a model can be built, meshed and handed to ofempy without writing a
``.msh`` file.  Existing ``.msh`` files are opened through gmsh as well
(``Geometry.from_msh``).

Physical group naming follows oFEM:

* ``M:<name>``    material part (top dimension elements)
* ``BD:<name>``   boundary (elements of dimension dim-1)
* ``ROI:<name>``, ``ROI1:<name>``, ``ROI2:<name>``  regions of interest
  (elements of the group's own dimension)

Groups without one of these prefixes are ignored.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["Boundary", "Geometry", "Part"]

# gmsh element type ids of the linear simplices per dimension
_GMSH_SIMPLEX = {1: 1, 2: 2, 3: 4}
_TYPE_NAME = {2: "tri", 3: "tet"}
_IDX = np.int32  # connectivity dtype (MATLAB stores doubles; int32 halves the memory)


@dataclass
class Part:
    """Material part: MATLAB ``parts{1..4,i}``."""

    name: str
    elements: np.ndarray  # indices into Geometry.el
    material: Any = None
    force: Any = None


@dataclass
class Boundary:
    """Boundary: MATLAB ``bd{1..3,i}``."""

    name: str
    cells: np.ndarray  # (Nb, dim) node indices of the boundary elements
    condition: Any = None


@dataclass
class Region:
    """Region of interest: MATLAB ``roi{1..2,i}``."""

    name: str
    cells: np.ndarray  # node indices of the group's elements


@contextmanager
def _gmsh_session():
    """Initialise gmsh if it is not running, finalise it afterwards."""
    import gmsh

    started = not gmsh.isInitialized()
    if started:
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
    try:
        yield gmsh
    finally:
        if started:
            gmsh.finalize()


@dataclass
class Geometry:
    """Simplicial mesh with topology and Jacobian data.

    Shapes (0-based indices, element index first):

    ``co`` (Nco, dim), ``el`` (Nint, dim+1), ``ed`` (Ned, 2),
    ``el2ed`` (Nint, 3|6), ``fa`` (Nfa, 3), ``el2fa`` (Nint, 4),
    ``fa2ed`` (Nfa, 3), ``refTet`` (Nint,) in {0, 1},
    ``Dk``/``DinvT`` (Nint, dim, dim), ``detD`` (Nint,) signed.
    """

    dim: int = 0
    type: str = ""
    co: np.ndarray | None = None
    el: np.ndarray | None = None
    parts: list[Part] = field(default_factory=list)
    bd: list[Boundary] = field(default_factory=list)
    roi: list[Region] = field(default_factory=list)
    ed: np.ndarray | None = None
    el2ed: np.ndarray | None = None
    fa: np.ndarray | None = None
    el2fa: np.ndarray | None = None
    fa2ed: np.ndarray | None = None
    refTet: np.ndarray | None = None
    Dk: np.ndarray | None = None
    DinvT: np.ndarray | None = None
    detD: np.ndarray | None = None

    # ------------------------------------------------------------------ sizes
    @property
    def Nco(self) -> int:
        return 0 if self.co is None else self.co.shape[0]

    @property
    def Nint(self) -> int:
        return 0 if self.el is None else self.el.shape[0]

    @property
    def Ned(self) -> int:
        return 0 if self.ed is None else self.ed.shape[0]

    @property
    def Nfa(self) -> int:
        return 0 if self.fa is None else self.fa.shape[0]

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_gmsh(cls, dim: int | None = None) -> "Geometry":
        """Build the mesh from the current gmsh model.

        gmsh must be initialised and the model meshed (linear simplices).
        ``dim`` defaults to the model dimension.  If the model has ``M:``
        groups, only their elements form the mesh (like a ``.msh`` file
        that stores physical groups only); otherwise all elements of
        dimension ``dim`` are used.  Nodes not used by any element are
        dropped; the remaining ones keep the order of their gmsh tags.
        """
        import gmsh

        if not gmsh.isInitialized():
            raise RuntimeError("gmsh is not initialised")
        model = gmsh.model
        dim = model.getDimension() if dim is None else dim
        if dim not in _TYPE_NAME:
            raise NotImplementedError(f"only 2D and 3D meshes are supported, got dim={dim}")

        groups = []
        for gdim, gtag in model.getPhysicalGroups():
            name = model.getPhysicalName(gdim, gtag)
            ents = [int(e) for e in model.getEntitiesForPhysicalGroup(gdim, gtag)]
            groups.append((name, gdim, ents))

        def has(prefix, gdim=None):
            return [(n[len(prefix):], d, e) for n, d, e in groups
                    if n.startswith(prefix) and (gdim is None or d == gdim)]

        material_groups = has("M:", dim)

        # top dimension elements, entity by entity
        if material_groups:
            entities = sorted({e for _, _, ents in material_groups for e in ents})
        else:
            entities = sorted(t for _, t in model.getEntities(dim))
        etype = _GMSH_SIMPLEX[dim]
        blocks, ranges, start = [], {}, 0
        for ent in entities:
            types = model.mesh.getElementTypes(dim, ent)
            if any(t != etype for t in types):
                raise NotImplementedError(
                    f"entity ({dim},{ent}) contains non-linear or non-simplex elements {list(types)}"
                )
            _, ntags = model.mesh.getElementsByType(etype, ent)
            nodes = np.asarray(ntags, dtype=np.int64).reshape(-1, dim + 1)
            blocks.append(nodes)
            ranges[ent] = np.arange(start, start + nodes.shape[0])
            start += nodes.shape[0]
        if start == 0:
            raise ValueError(f"the gmsh model has no {dim}D elements; was it meshed?")
        el_tags = np.vstack(blocks)

        # nodes: keep the used ones, ordered by tag
        tags, coords, _ = model.mesh.getNodes()
        tags = np.asarray(tags, dtype=np.int64)
        coords = np.asarray(coords).reshape(-1, 3)
        order = np.argsort(tags)
        tags, coords = tags[order], coords[order]
        used = np.zeros(tags.max() + 1, dtype=bool)
        used[el_tags.ravel()] = True
        keep = used[tags]
        tags, coords = tags[keep], coords[keep]
        tag2idx = np.full(used.size, -1, dtype=np.int64)
        tag2idx[tags] = np.arange(tags.size)

        def to_idx(ntags):
            idx = tag2idx[ntags]
            if np.any(idx < 0):
                raise ValueError("group refers to nodes that are not part of the mesh")
            return idx.astype(_IDX)

        def group_cells(gdim, ents):
            t = _GMSH_SIMPLEX.get(gdim)
            cells = []
            for ent in ents:
                if gdim == 0:
                    _, nt, _ = model.mesh.getNodes(0, ent)
                    cells.append(np.asarray(nt, dtype=np.int64).reshape(-1, 1))
                    continue
                _, nt = model.mesh.getElementsByType(t, ent)
                cells.append(np.asarray(nt, dtype=np.int64).reshape(-1, gdim + 1))
            if not cells:
                return np.zeros((0, gdim + 1), dtype=_IDX)
            return to_idx(np.vstack(cells))

        geo = cls(dim=dim, type=_TYPE_NAME[dim])
        geo.co = np.ascontiguousarray(coords[:, :dim])
        geo.el = to_idx(el_tags)
        geo.parts = [
            Part(name, np.concatenate([ranges[e] for e in ents]).astype(_IDX))
            for name, _, ents in material_groups
        ]
        geo.bd = [Boundary(name, group_cells(dim - 1, ents)) for name, _, ents in has("BD:", dim - 1)]
        for prefix in ("ROI:", "ROI1:", "ROI2:"):
            geo.roi += [Region(name, group_cells(d, ents)) for name, d, ents in has(prefix)]
        geo.prepare_mesh()
        return geo

    @classmethod
    def from_msh(cls, path: str | Path) -> "Geometry":
        """Load a ``.msh`` file through gmsh (the extension may be omitted)."""
        path = Path(path)
        if path.suffix == "":
            path = path.with_suffix(".msh")
        if not path.is_file():
            raise FileNotFoundError(f'msh-file "{path}" not found')
        with _gmsh_session() as gmsh:
            gmsh.open(str(path))
            try:
                return cls.from_gmsh()
            finally:
                gmsh.model.remove()

    # ---------------------------------------------------------- parts lookup
    def _part_index(self, part):
        if isinstance(part, (int, np.integer)):
            return int(part)
        for i, p in enumerate(self.parts):
            if p.name == part:
                return i
        raise KeyError(f"no part named {part!r}")

    def set_material(self, part, material):
        self.parts[self._part_index(part)].material = material

    def set_force(self, part, force):
        self.parts[self._part_index(part)].force = force

    def boundary(self, name) -> Boundary:
        for b in self.bd:
            if b.name == name:
                return b
        raise KeyError(f"no boundary named {name!r}")

    # -------------------------------------------------------- mesh topology
    def prepare_mesh(self):
        self.reorder_ac()
        self.create_edges()
        if self.dim == 3:
            self.create_faces()
            self.connect_fa2ed()
        self.jacobian_data()

    def reorder_ac(self):
        """Reorder the element vertices like Geometry.reorderAC.

        Afterwards the smallest global vertex index is local vertex 0 and
        the largest is the last local vertex.  In 3D only cyclic
        permutations of three vertices are used (orientation preserving);
        in 2D the second step swaps vertices 1 and 2 where needed.
        ``refTet[e]`` is 1 if ``el[e,1] > el[e,2]`` (second basis variant
        in 3D), else 0.
        """
        el = self.el
        n = el.shape[1]
        rows = np.arange(el.shape[0])

        # step 1: minimum to position 0 by rotating three fixed positions
        if self.dim == 3:
            amin = np.argmin(el, axis=1)
            sel = np.where((amin == 3)[:, None], np.array([0, 1, 3]), np.array([0, 1, 2]))
        else:
            sel = np.broadcast_to(np.array([0, 1, 2]), (el.shape[0], 3))
        while True:
            todo = np.argmin(el, axis=1) != 0
            if not todo.any():
                break
            r, s = rows[todo, None], sel[todo]
            el[r, s] = el[r, s][:, [2, 0, 1]]

        # step 2: maximum to the last position by rotating positions 1..n-1
        tail = np.arange(1, n)
        while True:
            todo = np.argmax(el, axis=1) != n - 1
            if not todo.any():
                break
            r = rows[todo, None]
            el[r, tail] = np.roll(el[r, tail], 1, axis=1)

        self.refTet = (el[:, 1] > el[:, 2]).astype(np.int8)

    def create_edges(self):
        if self.type == "tri":
            loc = [[0, 1], [0, 2], [1, 2]]
        elif self.type == "tet":
            loc = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
        else:
            raise NotImplementedError(self.type)
        ed = np.sort(self.el[:, loc].reshape(-1, 2), axis=1)
        # unique rows via int64 keys (same lexicographic order as unique(...,'rows'))
        keys, ic = np.unique(self._edge_codes(ed), return_inverse=True)
        self.ed = np.column_stack(np.divmod(keys, self.Nco)).astype(_IDX)
        self.el2ed = ic.reshape(self.Nint, len(loc)).astype(_IDX)

    def create_faces(self):
        if self.type == "tri":
            self.fa = self.el.copy()
            self.el2fa = np.arange(self.Nint, dtype=_IDX)[:, None]
            return
        # S1: 1,2,3  S2: 1,2,4  S3: 1,3,4  S4: 2,3,4 (MATLAB numbering)
        loc = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
        fa = np.sort(self.el[:, loc].reshape(-1, 3), axis=1)
        if self.ed is None:
            self.create_edges()
        # key = (edge of the two smallest vertices) * Nco + largest vertex:
        # lexicographic like the rows, and free of int64 overflow
        keys = self.edge_index(fa[:, :2]).astype(np.int64) * self.Nco + fa[:, 2]
        _, first, ic = np.unique(keys, return_index=True, return_inverse=True)
        self.fa = fa[first].astype(_IDX)
        self.el2fa = ic.reshape(self.Nint, 4).astype(_IDX)

    def connect_fa2ed(self):
        """``fa2ed[f]`` = edges (v0,v1), (v1,v2), (v0,v2) of face f."""
        fa = self.fa
        pairs = [(0, 1), (1, 2), (0, 2)]
        self.fa2ed = np.stack([self.edge_index(fa[:, [a, b]]) for a, b in pairs], axis=1).astype(_IDX)

    # ------------------------------------------------------------- lookups
    @staticmethod
    def _lookup(table_codes, codes):
        """Positions of ``codes`` in the sorted array ``table_codes``, -1 if absent."""
        pos = np.searchsorted(table_codes, codes)
        pos = np.minimum(pos, table_codes.size - 1)
        found = table_codes[pos] == codes
        return np.where(found, pos, -1)

    def _edge_codes(self, pairs):
        return pairs[:, 0].astype(np.int64) * self.Nco + pairs[:, 1]

    def edge_index(self, pairs):
        """Edge numbers of node pairs (N, 2) (any vertex order), -1 if not an edge.

        Like ``[~,idx] = ismember(sort(pairs,2), ed, 'rows')`` minus one.
        """
        pairs = np.sort(np.asarray(pairs).reshape(-1, 2), axis=1)
        # ed is sorted lexicographically, hence its codes are increasing
        return self._lookup(self._edge_codes(self.ed), self._edge_codes(pairs))

    def face_index(self, triples):
        """Face numbers of node triples (N, 3) (any vertex order), -1 if not a face."""
        tri = np.sort(np.asarray(triples).reshape(-1, 3), axis=1)
        # code = (edge of the two smallest vertices) * Nco + largest vertex;
        # monotone in the lexicographic order of fa and free of int64 overflow
        def codes(f):
            e = self.edge_index(f[:, :2])
            return np.where(e < 0, -1, e.astype(np.int64) * self.Nco + f[:, 2])

        res = self._lookup(codes(self.fa), codes(tri))
        return np.where(codes(tri) < 0, -1, res)

    # -------------------------------------------------------------- export
    def export_vtu(self, path, point_data=None, cell_data=None):
        """Write the mesh and fields to a VTK ``.vtu`` file (ParaView).

        ``point_data``: {name: array (Nco,) or (Nco, k)} at the vertices,
        ``cell_data``: {name: array (Nint,) or (Nint, k)} per element.
        The cell field ``part`` holds the part number (1-based, as in the
        material ids of export_UCD; 0 for elements in no part).
        Vector fields with 2 components are padded to 3 for ParaView.
        """
        import meshio

        path = Path(path)
        if path.suffix == "":
            path = path.with_suffix(".vtu")
        path.parent.mkdir(parents=True, exist_ok=True)

        def pad(a):
            a = np.asarray(a, dtype=float)
            if a.ndim == 2 and a.shape[1] == 2:
                a = np.column_stack([a, np.zeros(a.shape[0])])
            return a

        pdata = {}
        for name, val in (point_data or {}).items():
            val = np.asarray(val)
            if val.shape[0] < self.Nco:
                raise ValueError(f"point field {name!r} has {val.shape[0]} values, need {self.Nco}")
            pdata[name] = pad(val[: self.Nco])
        part = np.zeros(self.Nint, dtype=np.int32)
        for i, p in enumerate(self.parts):
            part[p.elements] = i + 1
        cdata = {"part": [part]}
        for name, val in (cell_data or {}).items():
            val = np.asarray(val)
            if val.shape[0] != self.Nint:
                raise ValueError(f"cell field {name!r} has {val.shape[0]} values, need {self.Nint}")
            cdata[name] = [pad(val)]
        pts = np.zeros((self.Nco, 3))
        pts[:, : self.dim] = self.co
        cell_type = {"tri": "triangle", "tet": "tetra"}[self.type]
        meshio.Mesh(pts, [(cell_type, self.el)], point_data=pdata, cell_data=cdata).write(path)
        return path

    def jacobian_data(self):
        """Dk = [x1-x0, x2-x0(, x3-x0)], detD = det(Dk), DinvT = Dk^{-T}."""
        x0 = self.co[self.el[:, 0]]
        e = [self.co[self.el[:, k]] - x0 for k in range(1, self.dim + 1)]
        self.Dk = np.stack(e, axis=2)
        if self.dim == 2:
            self.detD = e[0][:, 0] * e[1][:, 1] - e[0][:, 1] * e[1][:, 0]
        else:
            self.detD = np.einsum("ij,ij->i", e[0], np.cross(e[1], e[2]))
        self.DinvT = np.linalg.inv(self.Dk).swapaxes(1, 2)

    def barycentric_coordinates(self, x, idx):
        """Barycentric coordinates (N, dim+1) of points x (N, dim) in elements idx."""
        idx = np.asarray(idx)
        y = np.einsum("nji,nj->ni", self.DinvT[idx], x - self.co[self.el[idx, 0]])
        return np.column_stack([1 - y.sum(axis=1), y])
