"""Reader for Abaqus ``.inp`` files as written by Cubit / Trelis.

Replaces the ``inp_read_file`` MEX reader of oFEM.  Supported keywords:
``*NODE``, ``*ELEMENT`` (one element set per part), ``*ELSET`` (incl.
``GENERATE``), ``*SURFACE`` (side sets: element set or element id plus a
face label E1..E3 / S1..S4), ``*SOLID SECTION`` / ``*SHELL SECTION``
(part -> material) and ``*MATERIAL`` with its property keywords.
Everything else is ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# local node indices of the faces in Abaqus numbering
SIDES = {
    3: {"E1": (0, 1), "E2": (1, 2), "E3": (2, 0),
        "S1": (0, 1), "S2": (1, 2), "S3": (2, 0)},  # 2D: edges
    4: {"S1": (0, 1, 2), "S2": (0, 3, 1), "S3": (1, 3, 2), "S4": (2, 3, 0)},
}


@dataclass
class InpData:
    nodes: dict = field(default_factory=dict)          # id -> coordinates
    elements: dict = field(default_factory=dict)       # elset (part) -> list of (id, nodes)
    elsets: dict = field(default_factory=dict)         # name -> list of element ids
    surfaces: dict = field(default_factory=dict)       # name -> list of (elset or id, label)
    sections: dict = field(default_factory=dict)       # elset -> material name
    materials: dict = field(default_factory=dict)      # name -> {property: values}


def _keyword(line):
    """``*ELEMENT, TYPE=C3D4, ELSET=A`` -> ("ELEMENT", {"TYPE": "C3D4", "ELSET": "A"})."""
    parts = [p.strip() for p in line[1:].split(",")]
    params = {}
    for p in parts[1:]:
        if not p:
            continue
        if "=" in p:
            k, v = p.split("=", 1)
            params[k.strip().upper()] = v.strip()
        else:
            params[p.upper()] = True
    return parts[0].upper(), params


def read_inp(path) -> InpData:
    data = InpData()
    current, params, material = None, {}, None
    pending = []  # element line continuation
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("**"):
                continue
            if line.startswith("*"):
                current, params = _keyword(line)
                if current == "MATERIAL":
                    material = params.get("NAME")
                    data.materials[material] = {}
                elif current == "ELEMENT":
                    data.elements.setdefault(params.get("ELSET", "ELEMENTS"), [])
                elif current == "ELSET":
                    data.elsets.setdefault(params["ELSET"], [])
                elif current == "SURFACE":
                    data.surfaces[params["NAME"]] = []
                elif current in ("SOLID SECTION", "SHELL SECTION"):
                    data.sections[params["ELSET"]] = params.get("MATERIAL")
                elif current == "STEP" or current.startswith(("PART", "ASSEMBLY", "END", "INSTANCE")):
                    material = None  # a material block ends at the next structural keyword
                continue
            fields = [f.strip() for f in line.split(",")]
            if current == "NODE":
                data.nodes[int(fields[0])] = [float(f) for f in fields[1:] if f]
            elif current == "ELEMENT":
                pending += [f for f in fields if f]
                if line.endswith(","):
                    continue  # continuation line
                ids = [int(f) for f in pending]
                pending = []
                data.elements[params.get("ELSET", "ELEMENTS")].append((ids[0], ids[1:]))
            elif current == "ELSET":
                vals = [int(f) for f in fields if f]
                if params.get("GENERATE"):
                    a, b = vals[0], vals[1]
                    step = vals[2] if len(vals) > 2 else 1
                    vals = list(range(a, b + 1, step))
                data.elsets[params["ELSET"]].extend(vals)
            elif current == "SURFACE":
                data.surfaces[params["NAME"]].append((fields[0], fields[1].upper() if len(fields) > 1 else ""))
            elif material is not None and current not in (None, "MATERIAL"):
                key = current.replace(" ", "_")
                vals = [float(f) for f in fields if f]
                data.materials[material][key] = vals if len(vals) > 1 else vals[0]
    return data


def inp_to_arrays(data: InpData, dim=None):
    """Coordinates (Nco, dim), elements (Ne, nloc) in file order of the parts,
    the part element lists and the side set node cells."""
    node_ids = np.array(sorted(data.nodes))
    co = np.array([data.nodes[i] for i in node_ids], dtype=float)
    if dim is None:
        dim = co.shape[1]
    co = co[:, :dim]
    nid = {int(n): k for k, n in enumerate(node_ids)}

    blocks = [(name, rows) for name, rows in data.elements.items() if rows]
    all_ids = np.array([r[0] for _, rows in blocks for r in rows])
    order = np.argsort(all_ids, kind="stable")
    eid = {int(all_ids[k]): pos for pos, k in enumerate(order)}  # element id -> row
    nloc = {len(r[1]) for _, rows in blocks for r in rows}
    if len(nloc) != 1:
        raise ValueError(f"mixed element types: {sorted(nloc)} nodes per element")
    nloc = nloc.pop()
    el = np.empty((all_ids.size, nloc), dtype=np.int64)
    parts = []
    for name, rows in blocks:
        idx = np.array([eid[r[0]] for r in rows])
        el[idx] = [[nid[n] for n in r[1]] for r in rows]
        parts.append((name, idx))

    sides = SIDES.get(nloc)
    bd = []
    for name, entries in data.surfaces.items():
        cells = []
        for ref, label in entries:
            ids = data.elsets.get(ref)
            if ids is None:
                ids = [int(ref)]
            if sides is None or label not in sides:
                raise ValueError(f"surface {name!r}: unsupported face label {label!r} for {nloc}-node elements")
            loc = list(sides[label])
            rows = np.array([eid[i] for i in ids])
            cells.append(el[rows][:, loc])
        bd.append((name, np.vstack(cells) if cells else np.zeros((0, dim), dtype=np.int64)))
    return co, el, parts, bd


def load(path):
    path = Path(path)
    if path.suffix == "":
        path = path.with_suffix(".inp")
    if not path.is_file():
        raise FileNotFoundError(f'inp-file "{path}" not found')
    return read_inp(path)
