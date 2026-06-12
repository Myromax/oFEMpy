import meshio
import numpy as np

class Geometry:
    def __init__(self):
        pass

    def load_from_msh(self,msh_file):
        mesh = meshio.read(msh_file)
        if 'tetra' in mesh.cells_dict:
            self.dim = 3
            self.type = 'tetra'
        else:
            self.dim = 2
            self.type = 'triangle'
        
        self.Nco = mesh.points.shape[0]
        self.co = mesh.points[:,0:self.dim]
        self.co = self.co.T
        self.co = self.co.reshape(self.dim,1,-1,order='F')

        self.el = mesh.cells_dict[self.type]
        self.Nint = self.el.shape[0]

        




        pass

if __name__=='__main__':
    mesh = Geometry()
    #mesh.load_from_msh("C:/Users/Hagel/Documents/GitHub/oFEM/examples/Gmsh/geometry/CapacitorExample2d.msh")
    mesh.load_from_msh("C:/Users/Hagel/Documents/GitHub/oFEM/examples/Gmsh/geometry/planarCapacitor3D.msh")
    