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


def vtk_fields(name, a):
    """{name: a} for ParaView: 2-vectors padded to 3, complex as ``name_re`` / ``name_im``."""
    a = np.asarray(a)
    if np.iscomplexobj(a):
        return {**vtk_fields(f"{name}_re", a.real), **vtk_fields(f"{name}_im", a.imag)}
    a = a.astype(float, copy=False)
    if a.ndim == 2 and a.shape[1] == 2:
        a = np.column_stack([a, np.zeros(a.shape[0])])
    return {name: a}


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

    @classmethod
    def from_geo(cls, path: str | Path, dim: int | None = None, **numbers) -> "Geometry":
        """Mesh a gmsh ``.geo`` file through the API (no ``.msh`` file is written).

        ``numbers`` set parser variables before the file is read, like
        ``gmsh -setnumber name value`` (they override ``DefineConstant``
        defaults).  ``dim`` defaults to the dimension of the model.  Merged
        files (e.g. ``Merge "part.brep"``) are found relative to the
        ``.geo`` file.

        After a parse error (e.g. a missing variable), gmsh 4.15 cannot parse
        any ``.geo`` file again in the same process ("syntax error"), even
        after ``gmsh.finalize()``; restart Python.
        """
        path = Path(path)
        if path.suffix == "":
            path = path.with_suffix(".geo")
        if not path.is_file():
            raise FileNotFoundError(f'geo-file "{path}" not found')
        with _gmsh_session() as gmsh:
            # gmsh.open resets the whole project, including parser variables set beforehand
            # ("Unknown variable"). Reset explicitly, then set the variables, then merge.
            gmsh.clear()
            for name, value in numbers.items():
                gmsh.parser.setNumber(name, [float(value)])
            gmsh.merge(str(path))
            try:
                d = gmsh.model.getDimension() if dim is None else dim
                gmsh.model.mesh.generate(d)
                return cls.from_gmsh(d)
            finally:
                gmsh.model.remove()

    @classmethod
    def from_inp(cls, path: str | Path) -> "Geometry":
        """Load an Abaqus ``.inp`` file written by Cubit / Trelis (MATLAB ``load_from_inp``).

        Element sets of the ``*ELEMENT`` blocks become parts, ``*SURFACE``
        side sets become boundaries (Abaqus face numbering on the element
        node order of the file).  If a part has a section, its material
        properties are attached as a :class:`~ofempy.materials.Material`
        with the Abaqus keyword names (``ELASTIC``, ``DENSITY``,
        ``CONDUCTIVITY``, ``SPECIFIC_HEAT``, ...) and ``name``.
        """
        from .io.inp import inp_to_arrays, load
        from .materials import Material

        data = load(path)
        co, el, parts, bd = inp_to_arrays(data)
        dim = co.shape[1]
        if (dim, el.shape[1]) not in ((2, 3), (3, 4)):
            raise NotImplementedError(f"{el.shape[1]}-node elements in {dim}D are not supported")
        geo = cls(dim=dim, type=_TYPE_NAME[dim])
        geo.co = np.ascontiguousarray(co)
        geo.el = el.astype(_IDX)
        for name, idx in parts:
            mat = None
            mname = data.sections.get(name)
            if mname is not None and mname in data.materials:
                mat = Material(name=mname, **data.materials[mname])
            geo.parts.append(Part(name, np.sort(idx).astype(_IDX), material=mat))
        geo.bd = [Boundary(name, cells.astype(_IDX)) for name, cells in bd]
        geo.prepare_mesh()
        return geo

    @classmethod
    def hypercube(cls, x0, extent=1.0, symmetric=False) -> "Geometry":
        """Unit square / cube ``[x0, x0 + extent]`` split into 2 (4 if ``symmetric``) triangles or 6 tetrahedra.

        Port of ``Geometry.hypercube`` (2D and 3D).  The part is called
        ``hypercube``, the whole boundary ``boundary``.  Refine with
        :meth:`uniform_refine`.
        """
        x0 = np.asarray(x0, dtype=float).ravel()
        dim = x0.size
        ext = np.broadcast_to(np.asarray(extent, dtype=float), (dim,))
        if np.any(ext <= 0):
            raise ValueError("the extent must be positive")
        LL, UR = x0, x0 + ext
        if dim == 2:
            if not symmetric:
                co = [[LL[0], LL[1]], [UR[0], LL[1]], [UR[0], UR[1]], [LL[0], UR[1]]]
                el = [[0, 1, 3], [1, 2, 3]]
            else:
                M = (LL + UR) / 2
                co = [[LL[0], LL[1]], [UR[0], LL[1]], [UR[0], UR[1]], [LL[0], UR[1]], [M[0], M[1]]]
                el = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
        elif dim == 3:
            co = [[LL[0], LL[1], LL[2]], [UR[0], LL[1], LL[2]], [UR[0], UR[1], LL[2]], [LL[0], UR[1], LL[2]],
                  [LL[0], LL[1], UR[2]], [UR[0], LL[1], UR[2]], [UR[0], UR[1], UR[2]], [LL[0], UR[1], UR[2]]]
            el = [[0, 1, 2, 6], [0, 2, 3, 6], [0, 1, 6, 5], [4, 0, 7, 6], [0, 3, 7, 6], [4, 0, 6, 5]]
        else:
            raise NotImplementedError("hypercube is implemented for dim = 2 and 3")
        geo = cls(dim=dim, type=_TYPE_NAME[dim])
        geo.co = np.array(co, dtype=float)
        geo.el = np.array(el, dtype=_IDX)
        geo.parts = [Part("hypercube", np.arange(len(el), dtype=_IDX))]
        geo.prepare_mesh()
        geo.bd = [Boundary("boundary", geo.boundary_cells())]
        return geo

    def face_elements(self):
        """The two elements of every face (3D) / edge (2D): (Nfa|Ned, 2), -1 on the boundary."""
        el2x = self.el2ed if self.dim == 2 else self.el2fa
        n = self.Ned if self.dim == 2 else self.Nfa
        flat = el2x.ravel()
        owner = np.repeat(np.arange(self.Nint), el2x.shape[1])
        order = np.argsort(flat, kind="stable")
        f, e = flat[order], owner[order]
        first = np.searchsorted(f, np.arange(n))
        second = np.minimum(first + 1, f.size - 1)
        out = np.column_stack([e[first], np.where(f[second] == np.arange(n), e[second], -1)])
        out[first + 1 >= f.size, 1] = -1
        return out

    def boundary_cells(self):
        """Edges (2D) / faces (3D) that belong to exactly one element, as node tuples."""
        el2x = self.el2ed if self.dim == 2 else self.el2fa
        cnt = np.bincount(el2x.ravel(), minlength=self.Ned if self.dim == 2 else self.Nfa)
        table = self.ed if self.dim == 2 else self.fa
        return table[cnt == 1].copy()

    def uniform_refine(self):
        """Red refinement: every triangle into 4, every tetrahedron into 8 (MATLAB ``uniform_refine``).

        New nodes are the edge midpoints (node ``Nco + e`` for edge e).
        Parts, boundaries and regions of interest are refined along (child
        k of element e is element ``e + k*Ne``, as in MATLAB; regions of
        tetrahedra get the children of their elements, MATLAB did not refine
        regions of interest).
        """
        nco, ne = self.Nco, self.Nint
        mid = lambda a, b: nco + self.edge_index(np.column_stack([a, b])).astype(np.int64)
        el = self.el.astype(np.int64)
        if self.dim == 2:
            v = [el[:, 0], el[:, 1], el[:, 2], mid(el[:, 0], el[:, 1]), mid(el[:, 1], el[:, 2]),
                 mid(el[:, 2], el[:, 0])]
            children = [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)]
        else:
            pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            v = [el[:, 0], el[:, 1], el[:, 2], el[:, 3]] + [mid(el[:, a], el[:, b]) for a, b in pairs]
            # 4 corner tetrahedra and the inner octahedron split along the
            # diagonal m02-m13 (columns 5 and 8).  uniform_refine.m used
            # (m01, m12, m02, m23) as the 6th child, which does not contain
            # the diagonal and overlaps its neighbours (non-conforming mesh).
            children = [(0, 4, 5, 6), (4, 1, 7, 8), (5, 7, 2, 9), (6, 8, 9, 3),
                        (6, 4, 5, 8), (4, 7, 5, 8), (5, 7, 9, 8), (6, 8, 5, 9)]
        V = np.column_stack(v)

        def refine_cells(cells):
            cells = np.asarray(cells, dtype=np.int64)
            if cells.shape[1] == 2:
                m = mid(cells[:, 0], cells[:, 1])
                return np.vstack([np.column_stack([cells[:, 0], m]), np.column_stack([m, cells[:, 1]])])
            if cells.shape[1] == 3:
                a, b, c = cells.T
                ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
                return np.vstack([np.column_stack(t) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
            return cells  # points

        bd = [(b, refine_cells(b.cells)) for b in self.bd]
        # tetrahedra: the children of their elements, refined below
        roi_tets = {i: self.element_index(r.cells) for i, r in enumerate(self.roi)
                    if self.dim == 3 and r.cells.shape[1] == 4}
        if any((e < 0).any() for e in roi_tets.values()):
            raise ValueError("a region of interest has tetrahedra that are not mesh elements")
        roi = [(r, None if i in roi_tets else refine_cells(r.cells)) for i, r in enumerate(self.roi)]
        self.co = np.vstack([self.co, (self.co[self.ed[:, 0]] + self.co[self.ed[:, 1]]) / 2])
        self.el = np.vstack([V[:, list(c)] for c in children]).astype(_IDX)
        for p in self.parts:
            p.elements = np.concatenate([p.elements + k * ne for k in range(len(children))]).astype(_IDX)
        for b, cells in bd:
            b.cells = cells.astype(_IDX)
        for r, cells in roi:
            if cells is not None:
                r.cells = cells.astype(_IDX)
        self.ed = self.fa = None
        self.prepare_mesh()
        for i, e in roi_tets.items():
            kids = e[None, :] + ne * np.arange(len(children))[:, None]
            self.roi[i].cells = self.el[kids.ravel()].copy()
        return self

    def show(self, ax=None, **kw):
        """Plot the mesh with matplotlib (2D: triangles, 3D: edges)."""
        import matplotlib.pyplot as plt

        if self.dim == 2:
            ax = ax or plt.gca()
            return ax.triplot(self.co[:, 0], self.co[:, 1], self.el, **kw)
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        if ax is None:
            ax = plt.figure().add_subplot(projection="3d")
        ax.add_collection3d(Line3DCollection(self.co[self.ed], linewidths=0.3, **kw))
        ax.auto_scale_xyz(*[(self.co[:, i].min(), self.co[:, i].max()) for i in range(3)])
        return ax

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

    def element_index(self, quads):
        """Element numbers of node quadruples (N, 4) (any vertex order, 3D), -1 if not an element."""
        def codes(q):
            q = np.sort(np.asarray(q).reshape(-1, 4), axis=1)
            f = self.face_index(q[:, :3])
            return np.where(f < 0, -1, f.astype(np.int64) * self.Nco + q[:, 3])

        ce = codes(self.el)
        order = np.argsort(ce)
        pos = self._lookup(ce[order], codes(quads))
        return np.where(pos < 0, -1, order[np.maximum(pos, 0)])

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
        Vector fields with 2 components are padded to 3 for ParaView;
        complex fields are written as ``<name>_re`` and ``<name>_im``.
        """
        from .io.vtu import write_vtu

        path = Path(path)
        if path.suffix == "":
            path = path.with_suffix(".vtu")
        path.parent.mkdir(parents=True, exist_ok=True)

        pdata = {}
        for name, val in (point_data or {}).items():
            val = np.asarray(val)
            if val.shape[0] < self.Nco:
                raise ValueError(f"point field {name!r} has {val.shape[0]} values, need {self.Nco}")
            pdata.update(vtk_fields(name, val[: self.Nco]))
        part = np.zeros(self.Nint, dtype=np.int32)
        for i, p in enumerate(self.parts):
            part[p.elements] = i + 1
        cdata = {"part": part}
        for name, val in (cell_data or {}).items():
            val = np.asarray(val)
            if val.shape[0] != self.Nint:
                raise ValueError(f"cell field {name!r} has {val.shape[0]} values, need {self.Nint}")
            cdata.update(vtk_fields(name, val))
        pts = np.zeros((self.Nco, 3))
        pts[:, : self.dim] = self.co
        cell_type = {"tri": "triangle", "tet": "tetra"}[self.type]
        return write_vtu(path, pts, self.el, cell_type, pdata, cdata)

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
