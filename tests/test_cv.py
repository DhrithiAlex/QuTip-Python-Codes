import unittest
import numpy as np
from cvqkd_sensitivity_analysis import mutual_information,transmittance
from non_gaussian_wigner import convolve_wigner
class TestCV(unittest.TestCase):
    def test_limit(self):
        self.assertAlmostEqual(mutual_information(0,0),1.)
        self.assertAlmostEqual(transmittance(10),10**(-.2))
        self.assertLess(mutual_information(100,0),mutual_information(0,0))
        self.assertLess(mutual_information(5,.01,.08),mutual_information(5,.01,0))
        self.assertAlmostEqual(mutual_information(1,0,V_A=0),0)
    def test_convolution(self):
        x=np.linspace(-6,6,401);dx=x[1]-x[0];X,P=np.meshgrid(x,x)
        W=np.exp(-X*X-P*P)/np.pi
        np.testing.assert_allclose(convolve_wigner(W,x,0),W)
        w=convolve_wigner(W,x,.1)
        self.assertAlmostEqual(w.sum()*dx**2,1,places=7)
        self.assertAlmostEqual((X*w).sum()*dx**2,0,places=10)
        self.assertAlmostEqual((X**2*w).sum()*dx**2,.6,places=3)
