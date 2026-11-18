# %% [markdown]
# # Rectangular resonator
#
# Port of oFEM's `rect.mlx`.  We look at the eigenvalues of a cavity
# resonator: the cube $[-\pi/2, \pi/2]^3$ with perfectly conducting walls.
# The mesh is very coarse: mesh size $\pi/2$, 100 tetrahedra and a single
# interior node (as the mesh of the MATLAB live script).
# We solve
#
# $$S \vec x = \lambda M \vec x$$
#
# for the eigenvalues $\lambda$ and eigenvectors $\vec x$.

# %%
import gmsh
import numpy as np
import scipy.sparse as sps

from ofempy import DirichletEdge, DOFHandler, Geometry, HCurlElement, Material, PhysicalProblem
from ofempy.solvers import lobpcg_mod_proj

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
cube = gmsh.model.occ.addBox(-np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi, np.pi, np.pi)
gmsh.model.occ.synchronize()
gmsh.model.addPhysicalGroup(3, [cube], name="M:Domain")
gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], name="BD:PEC")
gmsh.model.mesh.setSize(gmsh.model.getEntities(0), np.pi / 2)
gmsh.model.mesh.generate(3)
mesh = Geometry.from_gmsh()
gmsh.finalize()

fe = HCurlElement(3, 2).compute_basis()
dofs = DOFHandler(mesh)
dofs.attach(fe)
print(mesh.Nint, "tetrahedra")

# %% [markdown]
# The material parameters of stiffness and mass are one: we are interested
# in $\lambda = k^2 = m^2 + n^2 + p^2$, so $\varepsilon$, $\mu$ and the
# frequency are all in $\lambda$.  PEC on all boundaries (a metallic
# resonator).

# %%
mesh.set_material("Domain", Material(stiff=1.0, mass=1.0))
resonator = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=True)
resonator.set_para_s("stiff")
resonator.set_para_m("mass")
resonator.set_boundary_condition(DirichletEdge(0, "PEC", mesh))
resonator.attach_dof_handler(dofs)
dofs.generate_dofs()
resonator.assemble()

# %% [markdown]
# ## The null space of the curl
#
# All gradients are eigenvectors with eigenvalue 0.  To avoid them, every
# iterate is made M-orthogonal to the discrete gradients $Y_g$,
#
# $$\vec x \leftarrow \vec x - Y_g \left(Y_g^T M Y_g\right)^{-1} (M Y_g)^T \vec x .$$
#
# $Y_g$ comes from `HCurlElement.ams`; the gradients of H1 functions that
# vanish on the PEC boundary are selected with `DOFHandler.ams_dofs`.

# %%
Y = sps.csc_array(fe.ams(resonator))[:, dofs.ams_dofs(resonator)]
S, M = resonator.S, resonator.M
YMY = Y.T @ M @ Y

# %% [markdown]
# LOBPCG is a block method: we start from 20 random vectors (fewer than the
# free DOFs) and ask for the first 10 eigenpairs to converge.
#
# `lobpcg_mod_proj(X, S, M, n, maxit, tol, Y, dofs, YMY)` returns the Ritz
# vectors on the free DOFs, the Ritz values, the backward errors and the
# Ritz values of every iteration.

# %%
X = np.random.default_rng(0).standard_normal((dofs.Nd, 20))
x, l, Wn, lh = lobpcg_mod_proj(X, S, M, 10, 50, 1e-9, Y, dofs.freeDOFs, YMY)
exact = np.array([2, 2, 2, 3, 3, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 8, 8, 8], dtype=float)
print("eigenvalues:", np.round(l, 4))
print("errors:     ", np.round(l - exact, 4))

# %% [markdown]
# The lower order elements do not have enough DOFs on this mesh: use at
# least degree 2, better 3.  The exact values: TE modes have $p \neq 0$ and
# $m$ or $n$ may be 0, TM modes $m, n \neq 0$ and $p$ may be 0, which gives
# 2, 2, 2, 3, 3, 5 (6 times), 6 (6 times), 8, ...  The error of about 1 %
# is what this mesh allows; degree 3 gets below 1e-3.
