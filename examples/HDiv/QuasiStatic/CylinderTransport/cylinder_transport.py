"""Pulsating flow past an off-center cylinder with tracer transport (port of cylinderTransport.m).

1) Velocity: potential (Darcy) flow as in ../../Static/CylinderFlow driven by
   f(t) = G(t) (1, 0), G(t) = G0 (1 + 0.5 sin(2 pi t / Tp)).  Darcy flow has
   no inertia, so u(t) = G(t)/G0 u0: the H(div) problem is solved once.
2) Tracer: dc/dt + div(u c) = 0, c = c_in(y, t) at the inlet, with a
   piecewise constant upwind finite volume scheme on the triangles and
   SSP-RK2 in time.  The face fluxes are the exact edge fluxes of the
   H(div) velocity; as div u_h = 0 on every element the scheme conserves
   mass exactly and keeps a constant concentration constant.  Dye stripes
   are injected at the inlet for t < Tin.
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Static" / "CylinderFlow"))
from channel import H as Hc, channel  # noqa: E402
from cylinder_flow import solve_flow  # noqa: E402
from ofempy.quadrature import gauss_simplex  # noqa: E402

ORDER = 2       # H(div) order of the velocity
H = 2           # mesh refinement
YC = 0.13       # cylinder center height (channel center: 0.205)
G0 = 1.0        # mean driving force
TP = 0.5        # period of the pulsation
TIN = 0.6       # dye is injected for t < TIN
T = 3.0         # final time
CFL = 0.4
EXPORT_EVERY = 50   # write every n-th time step to export/


def edge_fluxes(fe, phys, u):
    """Outward fluxes int_e u.n through the 3 local edges of every element (Ne, 3).

    The Piola map preserves fluxes up to the orientation:
    flux = sign(detD) * reference flux.
    """
    g = phys.geometry
    wq, tq = gauss_simplex(1, fe.degree + 1)
    tq = tq[:, 0]
    # reference edges (0,1), (0,2), (1,2): points and length * outward normal
    pts = [np.column_stack([tq, 0 * tq]), np.column_stack([0 * tq, tq]), np.column_stack([1 - tq, tq])]
    nrm = [np.array([0.0, -1.0]), np.array([-1.0, 0.0]), np.array([1.0, 1.0])]
    Phi = np.stack([np.einsum("q,vqds,d->vs", wq, fe.N(p), n) for p, n in zip(pts, nrm)], axis=2)  # (2, Ns, 3)
    ue = u[phys.DOFs.el2DOF]
    return np.einsum("esk,es->ek", Phi[g.refTet], ue) * np.sign(g.detD)[:, None]


def export_step(mesh, n, c, u):
    mesh.export_vtu(HERE / "export" / f"cylinderTransport_{n:05d}", cell_data={"concentration": c, "velocity": u})


def main():
    mesh = channel(H, yc=YC)
    u0, _, phys, _ = solve_flow(mesh, ORDER, G0)
    fe = phys.element
    wq, lq = gauss_simplex(2, 2 * ORDER)
    Ue0 = 2 * np.einsum("q,eqd->ed", wq, fe.evaluate(phys, u0, lq)[1])   # element mean velocity for G0

    Fl = edge_fluxes(fe, phys, u0)                 # (Ne, 3)
    ne = mesh.Nint
    area = np.abs(mesh.detD) / 2
    net_flux = np.abs(Fl.sum(axis=1)) / np.abs(Fl).max(axis=1)
    pair = mesh.face_elements()[mesh.el2ed]        # (Ne, 3, 2): elements at the local edges
    K = np.arange(ne)[:, None]
    nb = np.where(pair[..., 0] == K, pair[..., 1], pair[..., 0])   # neighbour, -1 on the boundary

    # upwind operator dc/dt = A c + b(t) for u0
    out = Fl > 0
    KK, kk = np.nonzero(out)
    f, NB = Fl[out], nb[out]
    inner = NB >= 0
    A = (sps.csr_array((-f / area[KK], (KK, KK)), shape=(ne, ne))
         + sps.csr_array((f[inner] / area[NB[inner]], (NB[inner], KK[inner])), shape=(ne, ne)))
    # inflow edges: flux and midpoint height
    inflow = (Fl < 0) & (nb < 0)
    Kin, kin = np.nonzero(inflow)
    fin = Fl[inflow]
    lv = np.array([[0, 1], [0, 2], [1, 2]])
    yin = mesh.co[mesh.el[Kin[:, None], lv[kin]], 1].mean(axis=1)
    b_in = lambda cin: np.bincount(Kin, weights=-fin * cin / area[Kin], minlength=ne)
    c_in = lambda y, t: ((t < TIN) & (np.floor(y / (Hc / 7)) % 2 == 1)).astype(float)
    s = lambda t: 1 + 0.5 * np.sin(2 * np.pi * t / TP)          # G(t)/G0

    print(f"H(div) order {ORDER}, {ne} triangles")
    print(f"  max |sum of edge fluxes| / max edge flux per triangle : {net_flux.max():.1e}")
    print(f"  constant concentration preserved, max |dc/dt|        : "
          f"{np.abs(A @ np.ones(ne) + b_in(np.ones(Kin.size))).max():.1e}")

    # time stepping (SSP-RK2)
    dt = CFL * np.min(area / np.maximum(Fl, 0).sum(axis=1)) / s(np.arange(0, TP + 1e-9, 0.01)).max()
    nt = int(np.ceil(T / dt))
    dt = T / nt
    c = np.zeros(ne)
    mass = np.zeros(nt + 1)
    balance = np.zeros(nt + 1)       # inflow - outflow
    snaps = [0.4, 1.0, 1.6, 2.4]
    C = np.zeros((ne, len(snaps)))
    isnap = 0
    outflow = (Fl > 0) & (nb < 0)
    Kout = np.nonzero(outflow)[0]
    fout = Fl[outflow]
    L = lambda c, t: s(t) * (A @ c + b_in(c_in(yin, t)))
    net = lambda c, t: s(t) * (np.sum(-fin * c_in(yin, t)) - np.sum(fout * c[Kout]))

    for old in (HERE / "export").glob("cylinderTransport_*.vtu"):
        old.unlink()
    export_step(mesh, 0, c, s(0) * Ue0)
    exported = [0]
    for n in range(1, nt + 1):
        t = (n - 1) * dt
        c1 = c + dt * L(c, t)
        balance[n] = balance[n - 1] + dt / 2 * (net(c, t) + net(c1, t + dt))
        c = (c + c1 + dt * L(c1, t + dt)) / 2
        mass[n] = area @ c
        if n % EXPORT_EVERY == 0:
            export_step(mesh, n, c, s(n * dt) * Ue0)
            exported.append(n)
        while isnap < len(snaps) and n * dt >= snaps[isnap] - dt / 2:
            C[:, isnap] = c
            isnap += 1
    with open(HERE / "export" / "cylinderTransport_times.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([(n, n * dt) for n in exported])

    print(f"  time steps                                            : {nt} (dt = {dt:.2e})")
    print(f"  exported files                                        : {len(exported)} in {HERE / 'export'}")
    print(f"  mass balance error max |mass - (inflow - outflow)|    : {np.abs(mass - balance).max():.1e} "
          f"(max mass {mass.max():.3f})")
    print(f"  concentration range                                   : [{C.min():.3f}, {C.max():.3f}]")

    fig, ax = plt.subplots(len(snaps) + 1, 1, figsize=(10, 9))
    for i, ts in enumerate(snaps):
        tpc = ax[i].tripcolor(mesh.co[:, 0], mesh.co[:, 1], mesh.el, facecolors=C[:, i], vmin=0, vmax=1)
        ax[i].set_aspect("equal")
        fig.colorbar(tpc, ax=ax[i])
        ax[i].set_title(f"tracer concentration, t = {ts:.1f}")
    tt = np.arange(nt + 1) * dt
    ax[-1].plot(tt, mass, label="tracer mass")
    ax2 = ax[-1].twinx()
    ax2.plot(tt, s(tt), "C1", label="G(t)/G0")
    ax[-1].set_xlabel("t")
    ax[-1].set_ylabel("tracer mass")
    ax2.set_ylabel("$G(t)/G_0$")
    fig.tight_layout()
    fig.savefig(HERE / "cylinder_transport.png")
    plt.show()
    return C, mass


if __name__ == "__main__":
    main()
