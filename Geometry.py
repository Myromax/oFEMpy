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
        
        self.el = mesh.cells_dict[self.type]
        self.Nint = self.el.shape[0]

        self.Nco = mesh.points.shape[0]
        self.co = mesh.points[:,0:self.dim]
        # self.co = self.co.T
        self.co = self.co.reshape(self.Nco,self.dim,1,order='F')

        self.bd = []
        self.parts = []

        for i in mesh.field_data:
            if i.startswith('BD:'):
                idx = mesh.field_data[i][0]
                idx = np.where(mesh.cell_data['gmsh:physical'][0] == idx)
                self.bd.append([i.removeprefix('BD:'),idx])
            elif i.startswith('M:'):
                idx = mesh.field_data[i][0]
                idx = np.where(mesh.cell_data['gmsh:physical'][0] == idx)
                self.parts.append([i.removeprefix('M:'),idx])
    
    def jacobiandata(self):
        match self.type:
            case 'triangle':
                e12 = self.co[self.el[:,1],:,0] - self.co[self.el[:,0],:,0]
                e13 = self.co[self.el[:,2],:,0] - self.co[self.el[:,0],:,0]

                self.Dk = np.stack([e12,e13],axis=2)
                self.detD = np.linalg.det(self.Dk)

                self.DinvT = np.transpose(np.linalg.inv(self.Dk),axes=(0,2,1))

            case 'tetra':
                e12 = self.co[self.el[:,1],:,0] - self.co[self.el[:,0],:,0]
                e13 = self.co[self.el[:,2],:,0] - self.co[self.el[:,0],:,0]
                e14 = self.co[self.el[:,3],:,0] - self.co[self.el[:,0],:,0]

                self.Dk = np.stack([e12,e13,e14],axis=2)
                self.detD = np.linalg.det(self.Dk)

                self.DinvT = np.transpose(np.linalg.inv(self.Dk),axes=(0,2,1))


if __name__=='__main__':
    mesh = Geometry()
    # mesh.load_from_msh("C:/Users/Hagel/Documents/GitHub/oFEM/examples/Gmsh/geometry/CapacitorExample2d.msh")
    mesh.load_from_msh("C:/Users/Hagel/Documents/GitHub/oFEM/examples/Gmsh/geometry/planarCapacitor3D.msh")
    
    mesh.jacobiandata()