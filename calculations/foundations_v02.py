"""Worked foundations examples for edition 02.

These are exact calculations and explicitly labelled simulations, not measurements.
All quantities used in stochastic plots are dimensionless unless a unit is stated.
Run from any directory; output is written relative to this file.
"""
from pathlib import Path
import json
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
DATA = ROOT / "calculations"
NAVY, ORANGE, GRAY = "#244d66", "#c97836", "#7b8791"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#243440", "text.color": "#243440",
    "axes.edgecolor": "#93a2ae", "xtick.color": "#40515d",
    "ytick.color": "#40515d", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "mathtext.fontset": "dejavusans",
})

def save(fig, name):
    fig.savefig(OUT / name, dpi=240, bbox_inches="tight")
    plt.close(fig)

I = np.eye(2, dtype=complex)
X = np.array([[0,1],[1,0]], dtype=complex)
Z = np.diag([1,-1]).astype(complex)
plus = np.ones(2, dtype=complex) / np.sqrt(2)
rho_plus = np.outer(plus, plus.conj())
rho_mix = I/2
P0, P1 = np.diag([1,0]), np.diag([0,1])
Pplus, Pminus = (I+X)/2, (I-X)/2
prob = lambda rho,E: float(np.trace(rho@E).real)
basis_results = {
    "coherent": [prob(rho_plus,E) for E in (P0,P1,Pplus,Pminus)],
    "mixture": [prob(rho_mix,E) for E in (P0,P1,Pplus,Pminus)],
}
assert np.allclose(basis_results["coherent"], [.5,.5,1,0], rtol=0, atol=1e-14)
assert np.allclose(basis_results["mixture"], [.5,.5,.5,.5], rtol=0, atol=1e-14)
mu = .6
Kp = np.diag(np.sqrt([(1+mu)/2,(1-mu)/2]))
Km = np.diag(np.sqrt([(1-mu)/2,(1+mu)/2]))
p_first = prob(rho_plus,Kp.conj().T@Kp)
conditional = Kp@rho_plus@Kp.conj().T/p_first
feedback = X@conditional@X
unconditional = Kp@rho_plus@Kp.conj().T + Km@rho_plus@Km.conj().T
assert np.allclose(Kp.conj().T@Kp+Km.conj().T@Km,I,rtol=0,atol=1e-14)
assert np.allclose((X@Kp).conj().T@(X@Kp),Kp.conj().T@Kp,rtol=0,atol=1e-14)
assert np.isclose(prob(conditional,P0),.8,rtol=0,atol=1e-14)
assert np.isclose(prob(feedback,P0),.2,rtol=0,atol=1e-14)

fig, axs = plt.subplots(1,2,figsize=(7.2,3.25),layout="constrained")
for ax, indices, title, labels in [
    (axs[0],[0,1],"Измерение пути",["0","1"]),
    (axs[1],[2,3],"После сведения путей",["+","−"])]:
    positions=np.arange(2)
    ax.bar(positions-.17,np.array(basis_results["coherent"])[indices],.32,color=NAVY,label="Суперпозиция")
    ax.bar(positions+.17,np.array(basis_results["mixture"])[indices],.32,color=ORANGE,label="Смесь")
    ax.set_xticks(positions,labels);ax.set_ylim(0,1.12);ax.set_ylabel("Вероятность")
    ax.set_title(title,fontsize=11);ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
axs[1].legend(frameon=False,fontsize=9,loc="upper right")
save(fig,"fig_v02_two_bases.png")

phi=np.linspace(0,2*np.pi,400)
fig,ax=plt.subplots(figsize=(7.2,3.35),layout="constrained")
ax.plot(phi/np.pi,(1+np.cos(phi))/2,color=NAVY,label="При записи маркера +")
ax.plot(phi/np.pi,(1-np.cos(phi))/2,color=ORANGE,ls="--",label="При записи маркера −")
ax.axhline(.5,color=GRAY,ls=":",lw=2,label="Все события без сортировки")
ax.set(xlabel="Фаза / π",ylabel="Вероятность выхода +",ylim=(-.04,1.04))
ax.set_xticks([0,.5,1,1.5,2]);ax.grid(alpha=.15)
ax.legend(frameon=False,fontsize=9,loc="lower center",bbox_to_anchor=(.5,1.02),ncol=2)
save(fig,"fig_v02_marker.png")

# General Itô identity for two different normalized stochastic evolutions.
kappa=sp.symbols("kappa",positive=True)
z,p,x,y=sp.symbols("z p x y",real=True)
As=sp.diag(1,-1);Is=sp.eye(2)
rs=sp.Matrix([[p,x+sp.I*y],[x-sp.I*y,1-p]])
target=kappa*(As*rs*As-(As*As*rs+rs*As*As)/2)
def density_drift(M,N):
    return sp.simplify(M*rs+rs*M.conjugate().T+N*rs*N.conjugate().T)
Mu,Nu=-kappa*As*As/2,-sp.I*sp.sqrt(kappa)*As
B=As-z*Is
Mc,Nc=-kappa*B*B/2,sp.sqrt(kappa)*B
assert sp.simplify(density_drift(Mu,Nu)-target)==sp.zeros(2)
assert sp.simplify(density_drift(Mc,Nc)-target)==sp.zeros(2)

# Exact simulation of the nondemolition measurement record for initial |+>.
# tau = kappa*t, Y=2*h*tau+B_tau, h=+/-1 with equal probabilities.
# z=tanh(2Y). This samples the observation law; h is a sampling device.
rng=np.random.default_rng(20261113)
tau=np.linspace(0,2,501);dt=tau[1]-tau[0]
signs=np.array([1,-1,1,-1,1,-1])
brown=np.column_stack([np.zeros(6),np.cumsum(rng.normal(0,np.sqrt(dt),(6,len(tau)-1)),axis=1)])
records=2*signs[:,None]*tau + brown
localized_p0=(1+np.tanh(2*records))/2
fig=plt.figure(figsize=(7.2,5.0),layout="constrained")
gs=fig.add_gridspec(2,2,height_ratios=[1,1])
axu=fig.add_subplot(gs[0,0]);axc=fig.add_subplot(gs[0,1]);axa=fig.add_subplot(gs[1,:])
axu.plot(tau,np.full_like(tau,.5),color=NAVY,lw=2)
axu.set(title="Случайная унитарная фаза",ylabel="Населённость пути 0",ylim=(-.03,1.03))
for row in localized_p0:axc.plot(tau,row,lw=1,alpha=.8)
axc.set(title="Условное непрерывное измерение",ylim=(-.03,1.03))
for ax in [axu,axc]:ax.set_xlabel("κt");ax.grid(alpha=.15);ax.title.set_fontsize(10)
sample_times=[.2,.5,1,2]
ensemble=[]
for t in sample_times:
    n=160000
    w=rng.normal(0,np.sqrt(t),n)
    xu=np.cos(2*w)
    hidden=rng.choice([-1,1],n)
    obs=2*hidden*t+rng.normal(0,np.sqrt(t),n)
    xc=1/np.cosh(2*obs)
    expected=float(np.exp(-2*t))
    for arr in [xu,xc]:
        assert abs(arr.mean()-expected)<6*arr.std(ddof=1)/np.sqrt(n)
    ensemble.append({"kappa_t":t,"exact_visibility":expected,
                     "unitary_mean":float(xu.mean()),"measurement_mean":float(xc.mean()),
                     "unitary_se":float(xu.std(ddof=1)/np.sqrt(n)),
                     "measurement_se":float(xc.std(ddof=1)/np.sqrt(n))})
axa.plot(tau,np.exp(-2*tau),color=NAVY,lw=2,label="Общая ансамблевая видимость")
axa.scatter(sample_times,[x["unitary_mean"] for x in ensemble],color=ORANGE,marker="o",label="Унитарные истории",s=28)
axa.scatter(sample_times,[x["measurement_mean"] for x in ensemble],color=GRAY,marker="x",label="Условные истории",s=32)
axa.set(xlabel="κt",ylabel="Средняя видимость",ylim=(-.02,1.03));axa.grid(alpha=.15)
axa.legend(frameon=False,fontsize=8.5)
save(fig,"fig_v02_unravellings.png")

kernel=lambda u:np.exp(-u)*(-np.expm1(-u))**2
triangle=lambda a:quad(lambda f:kernel(a*a*f*f/4),0,1,epsabs=1e-13,epsrel=1e-13)[0]
J=lambda a,k: np.sqrt(np.pi)/(a*np.sqrt(k))*erf(a*np.sqrt(k)/2)
for a in [0.1,1,2,3,8]:
    assert abs(triangle(a)-(J(a,1)-2*J(a,2)+J(a,3)))<1e-13
trajectory_results=[]
for hold in [0,.5,1]:
    f=lambda a:hold*kernel(a*a/4)+(1-hold)*triangle(a)
    opt=minimize_scalar(lambda a:-f(a),bounds=(.01,15),method="bounded",options={"xatol":1e-12})
    trajectory_results.append({"hold_fraction":hold,"optimal_d0_over_rC":float(opt.x),
                              "max_abs_Q_over_A":float(-opt.fun)})
alpha=trajectory_results[0]["optimal_d0_over_rC"]
scale_error=.01;b2=.1
cal_sigma=2*b2*scale_error*alpha**2*np.sqrt(26)/3
settings=np.sqrt(np.arange(1,4))*alpha
wgt=np.array([1,-2,1])
errs=rng.normal(0,scale_error,(180000,3))
leakage=b2/3*(((1+errs)*settings)**2)@wgt
assert abs(leakage.std(ddof=1)/cal_sigma-1)<.015
common_errors=b2/3*((1.01*settings)**2)@wgt
assert abs(common_errors)<1e-14
fig,axs=plt.subplots(1,2,figsize=(7.2,3.45),layout="constrained")
u=np.linspace(0,1,400)
axs[0].plot(u,np.ones_like(u),color=NAVY,label="Постоянное разделение")
axs[0].plot(u,1-abs(2*u-1),color=ORANGE,label="Разведение и сведение")
axs[0].set(xlabel="t / T",ylabel="d(t) / dₘₐₓ",ylim=(-.03,1.13));axs[0].grid(alpha=.15)
axs[0].legend(frameon=False,fontsize=8.5,loc="lower center")
a=np.linspace(.01,8,300)
axs[1].plot(a,kernel(a*a/4),color=NAVY,label="Постоянное")
axs[1].plot(a,[triangle(x) for x in a],color=ORANGE,label="Треугольное")
for q,c in [(trajectory_results[2],NAVY),(trajectory_results[0],ORANGE)]:
    axs[1].scatter([q["optimal_d0_over_rC"]],[q["max_abs_Q_over_A"]],color=c,s=24)
axs[1].set(xlabel="d₀ / rC",ylabel="|Q̄| / A",ylim=(0,.17));axs[1].grid(alpha=.15)
axs[1].legend(frameon=False,fontsize=8.5)
save(fig,"fig_v02_trajectory_contrast.png")

# Joint expected-data diagnostic, independent Gaussian error approximation.
# Rates and H have units s^-1. H=4*m*L^2/hbar^2 * d<E_x>/dt.
A=.5;r_over_L=1.
d_over_L=np.array([1.,2.])
rates=A*(-np.expm1(-d_over_L**2/(4*r_over_L**2)))
H=A/r_over_L**2
observations=np.r_[rates,H]
sigma=np.array([.005,.005,.02])
response=np.r_[d_over_L**2/4,1]
Bfit=np.sum(observations*response/sigma**2)/np.sum(response**2/sigma**2)
residual=(observations-Bfit*response)/sigma
chi2=float(residual@residual)
joint={"A_per_s":A,"rC_over_L":r_over_L,"d_over_L":d_over_L.tolist(),
       "rates_per_s":rates.tolist(),"H_per_s":H,"assumed_standard_errors_per_s":sigma.tolist(),
       "diffusion_best_B_per_s":float(Bfit),"diffusion_standardized_residuals":residual.tolist(),
       "diffusion_expected_data_chi2":chi2,
       "status":"Expected-data separation diagnostic, not random experimental data or a calibrated discovery p-value",
       "Gaussian_kicks_identical_predictions":True}
fig,axs=plt.subplots(1,2,figsize=(7.2,3.35),layout="constrained")
grid=np.linspace(0,3,350)
axs[0].plot(grid,A*(-np.expm1(-grid**2/4)),color=NAVY,label="Насыщаемое ядро")
axs[0].plot(grid,Bfit*grid**2/4,color=ORANGE,ls="--",label="Совместный подбор диффузии")
axs[0].errorbar(d_over_L,rates,yerr=sigma[:2],fmt="o",color=NAVY,capsize=3)
axs[0].set(xlabel="Разделение d / L",ylabel="Скорость Γ, с⁻¹",ylim=(0,.8));axs[0].grid(alpha=.15)
axs[0].legend(frameon=False,fontsize=8.2)
axs[1].errorbar([0],[H],yerr=[sigma[-1]],fmt="o",color=NAVY,capsize=4,label="Заданный средний H")
axs[1].scatter([1],[Bfit],color=ORANGE,marker="s",label="Прогноз диффузии")
axs[1].set_xticks([0,1],["H","B подбор"]);axs[1].set(xlim=(-.7,1.7),ylim=(.2,.57),ylabel=r"$4mL^2\dot E_x/\hbar^2$, с⁻¹")
axs[1].grid(axis="y",alpha=.15);axs[1].legend(frameon=False,fontsize=8.2,loc="lower left")
save(fig,"fig_v02_joint_heating.png")

detector={}
V,eta,epsilon=.8,.6,.02
for phase in [0,np.pi/2,np.pi]:
    p_ideal=(1+V*np.cos(phase))/2
    qplus=eta*(epsilon+(1-2*epsilon)*p_ideal)
    qminus=eta-qplus
    qs=np.array([qplus,qminus,1-eta])
    assert np.all(qs>=0) and np.isclose(qs.sum(),1,rtol=0,atol=1e-14)
    detector[str(round(phase/np.pi,2))]={"probabilities":qs.tolist(),
                                      "expected_counts_for_1000":(1000*qs).tolist()}

result={
    "data_status":"Exact calculations and labelled simulations; no experimental observations",
    "basis_probabilities":basis_results,
    "weak_instrument":{"strength_mu":mu,"first_plus_probability":p_first,
        "conditional_matrix":conditional.real.tolist(),"conditional_P0":prob(conditional,P0),
        "feedback_P0":prob(feedback,P0),"unconditional_Pplus":prob(unconditional,Pplus)},
    "unravellings":{"symbolic_equal_drift":True,"simulation_seed":20261113,
        "samples_per_time":160000,"ensemble_checks":ensemble},
    "trajectory":{"profiles":trajectory_results,"triangular_at_constant_optimum":triangle(2*np.sqrt(np.log(3))),
        "calibration_assumptions":"b2*rC^2=0.1 s^-1; independent fractional distance uncertainty 0.01; triangular profile",
        "first_order_calibration_sigma_Q_per_s":float(cal_sigma),
        "Monte_Carlo_calibration_sigma_Q_per_s":float(leakage.std(ddof=1)),
        "common_multiplicative_error_background_leak":float(common_errors)},
    "joint_heating":joint,"detector":detector,
}
(DATA/"foundations_v02_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(result,ensure_ascii=False,indent=2))
