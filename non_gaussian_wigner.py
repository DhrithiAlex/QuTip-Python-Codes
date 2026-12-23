'''Illustrative squeezed vacuum / even-cat mixture and additive displacement noise.
Gaussian convolution is a forward noise model; multiplying by a scalar and
renormalizing cannot invert the convolution.
'''
import numpy as np
from scipy.ndimage import gaussian_filter

def convolve_wigner(W,grid,C0):
    grid=np.asarray(grid);W=np.asarray(W)
    if C0<0 or len(grid)<2 or W.shape!=(len(grid),len(grid)):raise ValueError("invalid variance or grid")
    dx=grid[1]-grid[0]
    if dx<=0 or not np.allclose(np.diff(grid),dx):raise ValueError("uniform increasing grid required")
    return gaussian_filter(W,np.sqrt(C0)/dx,mode="constant",cval=0.)

def main():
    import qutip as qt
    import matplotlib.pyplot as plt
    r=.5;alpha=1.5;cat_weight=.1;N=40;C0=.05
    vac=qt.basis(N,0);s=qt.squeeze(N,r)*vac
    cat=(qt.coherent(N,alpha)+qt.coherent(N,-alpha)).unit()
    rho=(1-cat_weight)*s.proj()+cat_weight*cat.proj()
    grid=np.linspace(-6,6,201);W=qt.wigner(rho,grid,grid)
    noisy=convolve_wigner(W,grid,C0)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    mx=max(abs(W).max(),abs(noisy).max())
    for ax,w,label in zip(axes,[W,noisy],["Ideal mixture","After additive noise"]):
        im=ax.contourf(grid,grid,w,levels=np.linspace(-mx,mx,41),cmap="RdBu_r")
        ax.set(xlabel="x",ylabel="p",title=label);fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig("non_gaussian_wigner_verified.png",dpi=150);plt.close(fig)
if __name__=="__main__":main()
