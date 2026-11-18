# %% [markdown]
# # Tutorial for ofempy
#
# Port of oFEM's `tutorial.mlx`: a 2D capacitor with two dielectrics, step
# by step.  Run it cell by cell (`# %%` cells in VS Code or Jupyter) or as
# a script.
#
# The geometry consists of two rectangles.  Physical groups label what the
# simulation needs: `BD:` marks boundaries and `M:` the material regions.

# %%
import gmsh
import matplotlib.pyplot as plt
import numpy as np

from ofempy import Dirichlet, DOFHandler, Geometry, H1Element, Material, PhysicalProblem, tools

# %% [markdown]
# ## The mesh
#
# The mesh is built directly with the gmsh Python API; `Geometry.from_gmsh`
# reads the current gmsh model, so no file is written.  (Existing files can
# be read with `Geometry.from_msh`, Cubit / Trelis meshes with
# `Geometry.from_inp`.)

# %%
width, height = 0.04, 0.04
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
occ = gmsh.model.occ
paper_tag = occ.addRectangle(0, 0, 0, width / 2, height)
glas_tag = occ.addRectangle(width / 2, 0, 0, width / 2, height)
occ.fragment([(2, paper_tag)], [(2, glas_tag)])
occ.synchronize()
e = 1e-6  # OpenCASCADE bounding boxes are enlarged by ~1e-7
left = gmsh.model.getEntitiesInBoundingBox(-e, -e, -e, e, height + e, e, 1)
right = gmsh.model.getEntitiesInBoundingBox(width - e, -e, -e, width + e, height + e, e, 1)
gmsh.model.addPhysicalGroup(1, [t for _, t in left], name="BD:left")
gmsh.model.addPhysicalGroup(1, [t for _, t in right], name="BD:right")
gmsh.model.addPhysicalGroup(2, [paper_tag], name="M:Paper")
gmsh.model.addPhysicalGroup(2, [glas_tag], name="M:Glas")
gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.001)
gmsh.model.mesh.generate(2)

mesh = Geometry.from_gmsh()  # also creates edges, faces and the Jacobians
gmsh.finalize()
print(mesh.Nco, "nodes,", mesh.Nint, "triangles, parts:", [p.name for p in mesh.parts])

# %% [markdown]
# ## The element
#
# We solve the Laplace equation of electrostatics,
# $-\nabla\cdot(\varepsilon \nabla \varphi) = 0$, for the scalar potential
# $\varphi$.  As the potential is continuous we use H1 elements, here of
# dimension 2 and degree 1.  The basis is computed with sympy in a fraction
# of a second, so there are no precomputed element files.

# %%
fe = H1Element(2, 1).compute_basis()

# %% [markdown]
# The DOF handler tells the assembly which DOFs belong to which element and
# which DOFs lie on a Dirichlet boundary.  This matters for higher order
# elements and other element types, whose DOFs belong to nodes, edges, faces
# or element interiors.

# %%
dh = DOFHandler(mesh)
dh.attach(fe)

# %% [markdown]
# ## The problem
#
# `PhysicalProblem(element, mesh, has_stiffness, has_mass)`: here only the
# stiffness matrix is needed.

# %%
capacitor = PhysicalProblem(fe, mesh, has_stiffness=True, has_mass=False)
capacitor.attach_dof_handler(dh)

# %% [markdown]
# Two materials for the two regions.  The permittivity of vacuum is a
# constant of the `Material` class.

# %%
glas = Material(epsilon=Material.eps0 * 4.7)    # Pyrex
paper = Material(epsilon=Material.eps0 * 1.4)   # printing paper
mesh.set_material("Glas", glas)                 # region names as in gmsh (case sensitive)
mesh.set_material("Paper", paper)

# %% [markdown]
# The stiffness matrix depends on $\varepsilon$: we give the name of the
# material parameter.  The same works for the mass matrix (`set_para_m`).

# %%
capacitor.set_para_s("epsilon")

# %% [markdown]
# ## Boundary conditions
#
# 1 V on the left and 0 V on the right plate, using the boundary names from
# gmsh.

# %%
capacitor.set_boundary_condition(Dirichlet(1.0, "left", mesh))
capacitor.set_boundary_condition(Dirichlet(0.0, "right", mesh))

# %% [markdown]
# Now all information is there and the DOFs can be generated, the system
# assembled and solved.

# %%
dh.generate_dofs()
capacitor.assemble()
capacitor.solve()

# %% [markdown]
# ## Results
#
# The field is $E = -\nabla\varphi$; `grad_cell` gives the gradient per
# element.  In the paper the field is larger, as $\varepsilon E_x$ is the
# same in both layers.

# %%
u = capacitor.u
E = -capacitor.grad_cell()
for p in mesh.parts:
    print(f"{p.name}: mean E_x = {E[p.elements, 0].mean():.2f} V/m")

tools.plot(mesh, u, "V")
plt.title("potential")
plt.show()
