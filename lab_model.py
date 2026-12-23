import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
def number(label,default,lo,hi,step=None,integer=False):
    return dict(label=label,default=default,min=lo,max=hi,step=step,integer=integer)
def choice(label,default,choices):return dict(label=label,default=default,choices=choices)
def series(name,x,y):return dict(name=name,x=np.asarray(x,float).tolist(),y=np.asarray(y,float).tolist())
def result(metrics,xlabel,ylabel,curves,note):return dict(metrics=metrics,plot=dict(xlabel=xlabel,ylabel=ylabel,series=curves),note=note)

from cvqkd_sensitivity_analysis import mutual_information,transmittance
TITLE="Gaussian observation information"
DESCRIPTION="Compare distance-dependent Gaussian mutual information with and without additive detector noise."
PARAMS={"distance":number("Distance (km)",80,0,150,1),"input_noise":number("Input excess variance",.01,0,1,.01),"detector_noise":number("Detector excess variance",.08,0,1,.01),"modulation":number("Modulation variance",3,.1,10,.1)}
def run(distance,input_noise,detector_noise,modulation):
    L=np.linspace(0,150,301);y=mutual_information(L,input_noise,detector_noise,modulation)
    return result({"Transmittance":float(transmittance(distance)),"Information (bits/sample)":float(mutual_information(distance,input_noise,detector_noise,modulation)),"Ideal detector (bits/sample)":float(mutual_information(distance,input_noise,0,modulation))},"Distance (km)","Mutual information (bits/sample)",[series("With detector noise",L,y),series("No extra detector noise",L,mutual_information(L,input_noise,0,modulation))],"Classical Gaussian observation only, fixed 0.2 dB/km loss. Not a CV-QKD security or key-rate calculation; no adversary modeled.")
def verify():
    assert abs(mutual_information(0,0,0,3)-1)<1e-12
    assert abs(transmittance(50)-.1)<1e-12
    l=np.arange(151);assert np.all(np.diff(mutual_information(l,.01,.08))<0)
    assert np.all(mutual_information(l,.01,.08)<mutual_information(l,.01,0))
