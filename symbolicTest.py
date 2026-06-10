import sympy as sym
import LegPoly

# u = sym.Symbol('u')
# x = sym.Symbol('x')
# t = sym.Symbol('t')
# c = sym.Symbol('c')

u,x,t,c = sym.symbols('u x t c')

dr = u
l1 = 1-u
l2 = u

N = [l1,l2]
E = []

leg = LegPoly.LegPoly()
leg.computePolynomials(3)

phi = N;
dphi = []
for i in phi:
    dphi.append(sym.diff(i,dr))

print(dphi)