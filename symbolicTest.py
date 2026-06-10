# import sympy as sym
from sympy.vector import CoordSys3D, Del
import LegPoly

# u = sym.Symbol('u')
# x = sym.Symbol('x')
# t = sym.Symbol('t')
# c = sym.Symbol('c')

# x,t,c = sym.symbols('x t c')

R = CoordSys3D('R')

dr = R.x
l1 = 1-R.x-R.y-R.z
l2 = R.x
l3 = R.y
l4 = R.z

N = [l1,l2,l3,l4]
E = []

leg = LegPoly.LegPoly()
leg.computePolynomials(3)

phi = N;
dphi = []
delop = Del()
for i in phi:
    dphi.append(delop.gradient(i).doit())

print(dphi)