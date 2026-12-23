# Classical Gaussian observation model
Y=√T X+Z, X~N(0,VA), Z independent Gaussian with variance 1+T εin+εdet. For power attenuation α=0.2 dB/km, T=10^(−αL/10). Subtracting conditional entropy from marginal entropy gives I(X;Y)=½ log₂(1+T VA/(1+T εin+εdet)). Units: variance in one consistent shot-noise convention, distance km, I in bits/sample.

At L=0, VA=3 and no excess noise, I=1; T(50 km)=0.1. Tests also check monotonic decrease with distance and detector noise. A complete CV-QKD proof needs explicitly modeled quantum states, adversaries, trusted/untrusted noise and finite-size accounting. The separate Wigner scripts are not invoked by this laboratory.
Reference: T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd ed., Gaussian channels (Wiley, 2006).
