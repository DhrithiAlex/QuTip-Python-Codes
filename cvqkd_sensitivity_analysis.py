'''Illustrative classical Gaussian-channel information sensitivity.
Not a CV-QKD security proof, secret-key rate, or secure distance calculation.
'''
import numpy as np
ALPHA=.2
VA=3.0 # modulation variance above the vacuum in shot-noise units

def transmittance(L,alpha=ALPHA):
    L=np.asarray(L,dtype=float)
    if np.any(L<0) or alpha<0:raise ValueError("nonnegative distance and attenuation required")
    return 10**(-alpha*L/10)

def mutual_information(L,eps_input,eps_detector=0.,V_A=VA):
    '''Y=sqrt(T) X+Z, X~N(0,V_A), Var(Z)=1+T eps_input+eps_detector.
    All noise is stipulated in the named reference plane; no Eve model.
    I(X;Y)=1/2 log2(1+T V_A / Var(Z)).
    '''
    if min(eps_input,eps_detector,V_A)<0:raise ValueError("variances must be nonnegative")
    T=transmittance(L)
    return .5*np.log2(1+T*V_A/(1+T*eps_input+eps_detector))

def main():
    import matplotlib.pyplot as plt
    L=np.linspace(0,150,301)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(L,mutual_information(L,.01,.08),"r--",label="Additional detector noise 0.08")
    ax.plot(L,mutual_information(L,.01,0),"b-",label="No additional detector noise (idealized)")
    ax.set(xlabel="Distance (km)",ylabel="Classical mutual information (bits/sample)",title="Gaussian observation model — not secret-key rate")
    ax.legend();ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig("gaussian_information_sensitivity.png",dpi=150);plt.close(fig)

if __name__=="__main__":main()
