from sympy.vector import CoordSys3D, Del
import LegPoly
import numpy as np
from sympy import symbols, lambdify, Matrix

class H1Element:
    def __init__(self,dim,deg):
        self.dim = dim
        self.degree = deg
        self.degreeMass = deg
        self.degreeStiff = deg
        self.shapeFunction = 'H1'

    def computeBasis(self):

        match self.dim:

            case 1:
                x,t,c = symbols('x t c')
                R = CoordSys3D('R')
                l1 = 1-R.x
                l2 = R.x

                N = [l1,l2]
                E = []

                leg = LegPoly.LegPoly()
                leg.computePolynomials(self.degree+2)

                for i in range(self.degree-1):
                    E.append(leg.legIntS[i+2].subs({x:N[1]-N[0], t:N[0]+N[1]}))

                phi = N
                phi.extend(E)

                delop = Del()
                dPhi = Matrix()
                for i in phi:
                    tmp = delop.gradient(i).doit()
                    dPhi = dPhi.row_join(tmp.to_matrix(R))

                self.phi = lambdify(R.x,phi)
                self.dphi = []
                self.dphi = lambdify(Matrix([R.x,R.y,R.z]),dPhi)
            case 2:
                x,t,c = symbols('x t c')
                R = CoordSys3D('R')
                l1 = 1-R.x-R.y
                l2 = R.x
                l3 = R.y

                N = [l1,l2,l3]
                E = []
                I = []

                ke = [[0,1],[0,2],[1,2]]

                leg = LegPoly.LegPoly()
                leg.computePolynomials(self.degree+2)

                for i in range(self.degree-1):
                    for k in range(3):
                        E.append(leg.legIntS[i+1].subs({x:N[ke[k][1]]-N[ke[k][0]], t:N[ke[k][0]]+N[ke[k][1]]}))

                for i in range(self.degree-2):
                    for j in range(self.degree-2):
                        p = leg.legIntS[i+1].subs({x:N[1]-N[0],t:N[0]+N[1]})
                        q = N[2]*leg.leg[j].subs({x:2*N[2]-1})
                        I.append(p*q)
                phi = N
                phi.extend(E)

                delop = Del()
                dPhi = Matrix()
                for i in phi:
                    tmp = delop.gradient(i).doit()
                    dPhi = dPhi.row_join(tmp.to_matrix(R))

                self.phi = lambdify(Matrix([R.x,R.y,R.z]),Matrix(phi))
                self.dphi = []
                self.dphi = lambdify(Matrix([R.x,R.y,R.z]),dPhi)
                
    def assembleStiffness(self,phys,pIdx,mat):
        pass

    def assembleMass(self,phys,pIdx,mat):
        pass

if __name__=='__main__':
    base = H1Element(2,2)
    base.computeBasis()

