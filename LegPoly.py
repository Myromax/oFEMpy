import sympy as sym

class LegPoly:
    def __init__(self):
        pass

    def computePolynomials(self,order):
        x,t,c = sym.symbols('x t c')
        self.leg = [1,x]
        self.legS = [1,x]
        self.legInt = [x,(x**2-1)/2]
        self.legIntS = [x,(x**2-t**2)/2]
        self.legIntNB = [-0.5*c,-0.5*x*c];
        for n in range(order):
            self.leg.append(((2*(n+1)+1)*self.leg[n+1]*x-(n+1)*self.leg[n])/(n+2))
            self.legS.append(((2*(n+1)+1)*self.legS[n+1]*x-(n+1)*t**2*self.legS[n])/(n+2))
        for n in range(order-1):
            self.legInt.append(((2*(n+2)-1)*x*self.legInt[n+1]-((n+2)-2)*self.legInt[n])/((n+2)+1))
            self.legIntS.append(((2*(n+2)-1)*x*self.legIntS[n+1]-((n+2)-2)*t**2*self.legIntS[n])/((n+2)+1))

if __name__=='__main__':
    test = LegPoly()
    test.computePolynomials(4)
    for i in range(4):
        print(test.legInt[i])