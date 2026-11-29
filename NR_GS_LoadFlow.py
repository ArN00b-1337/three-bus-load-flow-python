import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

np.set_printoptions(precision=6, suppress=True, linewidth=120)

#given data in the question
S_BASE, V_BASE = 100.0, 10.0                      
LINES = [(1, 2, 0.02 + 0.04j),                   
         (1, 3, 0.01 + 0.03j),
         (2, 3, 0.0125 + 0.025j)]
V1_MAG, V3_MAG = 1.05, 1.04                      
P2_SCH, Q2_SCH = -400 / S_BASE, -250 / S_BASE    
P3_SCH = 200 / S_BASE                             
TOL, MAX_IT = 1e-6, 2000                          

#y bus matrix
Y = np.zeros((3, 3), dtype=complex)
LINE_Y = []
for i, j, z in LINES:
    y = 1 / z                                    
    LINE_Y.append(y)
    Y[i-1, i-1] += y                             
    Y[j-1, j-1] += y
    Y[i-1, j-1] -= y                             
    Y[j-1, i-1] -= y
Ymag, Yang = np.abs(Y), np.angle(Y)

print("Y-BUS MATRIX (pu)")
for (i, j, z), y in zip(LINES, LINE_Y):
    print(f"  line {i}-{j}: z = {z:.4f}, y = {y:.4f}")
print(np.round(Y, 4))
print("Magnitudes:\n", np.round(Ymag, 5))
print("Angles (rad):\n", np.round(Yang, 5))


#newton-raphson
def bus_powers(x):
    """P and Q at every bus. x = [delta2, delta3, |V2|]."""
    d2, d3, v2 = x
    V = np.array([V1_MAG, v2, V3_MAG])
    d = np.array([0.0, d2, d3])
    P, Q = np.zeros(3), np.zeros(3)
    for i in range(3):
        for j in range(3):
            a = Yang[i, j] - d[i] + d[j]
            t = V[i] * V[j] * Ymag[i, j]
            P[i] += t * np.cos(a)
            Q[i] -= t * np.sin(a)
    return P, Q, V, d


def jacobian(x):
    """Jacobian: rows P2, P3, Q2 and columns delta2, delta3, |V2|."""
    d2, d3, V2 = x
    V1, V3 = V1_MAG, V3_MAG
    m, t = Ymag, Yang
    a21, a23 = t[1, 0] - d2, t[1, 2] - d2 + d3
    a31, a32 = t[2, 0] - d3, t[2, 1] - d3 + d2
    J = np.zeros((3, 3))
    J[0, 0] = V2*V1*m[1, 0]*np.sin(a21) + V2*V3*m[1, 2]*np.sin(a23)
    J[0, 1] = -V2*V3*m[1, 2]*np.sin(a23)
    J[0, 2] = V1*m[1, 0]*np.cos(a21) + 2*V2*m[1, 1]*np.cos(t[1, 1]) + V3*m[1, 2]*np.cos(a23)
    J[1, 0] = -V3*V2*m[2, 1]*np.sin(a32)
    J[1, 1] = V3*V1*m[2, 0]*np.sin(a31) + V3*V2*m[2, 1]*np.sin(a32)
    J[1, 2] = V3*m[2, 1]*np.cos(a32)
    J[2, 0] = V2*V1*m[1, 0]*np.cos(a21) + V2*V3*m[1, 2]*np.cos(a23)
    J[2, 1] = -V2*V3*m[1, 2]*np.cos(a23)
    J[2, 2] = -V1*m[1, 0]*np.sin(a21) - 2*V2*m[1, 1]*np.sin(t[1, 1]) - V3*m[1, 2]*np.sin(a23)
    return J


x = np.array([0.0, 0.0, 1.0])                     # flat start: delta2, delta3, |V2|
its, converged = [], False
for k in range(MAX_IT + 1):
    P, Q, V, d = bus_powers(x)
    mis = np.array([P2_SCH - P[1], P3_SCH - P[2], Q2_SCH - Q[1]])    # dP2, dP3, dQ2
    rec = dict(k=k, x=x.copy(), P=P, Q=Q, V=V, d=d, mis=mis,
               maxmis=np.max(np.abs(mis)), J=None, dx=None)
    its.append(rec)
    if rec["maxmis"] < TOL:                       # converged
        converged = True
        break
    rec["J"] = jacobian(x)
    rec["dx"] = np.linalg.solve(rec["J"], mis)    # corrections
    x = x + rec["dx"]
if not converged:
    raise RuntimeError("Newton-Raphson did not converge")
N = len(its) - 1                                  # number of NR iterations

print("\nNEWTON-RAPHSON ITERATIONS")
for r in its:
    print(f"\n--- Iteration {r['k']} ---")
    print("Bus   |V| (pu)    delta (rad)")
    for b in range(3):
        print(f"  {b+1}   {r['V'][b]:9.6f}   {r['d'][b]:11.6f}")
    print("Bus    P calc      P sched      dP        Q calc      Q sched      dQ   (pu)")
    print(f"  1  {r['P'][0]:10.6f}       -           -     {r['Q'][0]:10.6f}       -           -")
    print(f"  2  {r['P'][1]:10.6f}  {P2_SCH:10.6f}  {r['mis'][0]:10.6f}  {r['Q'][1]:10.6f}  {Q2_SCH:10.6f}  {r['mis'][2]:10.6f}")
    print(f"  3  {r['P'][2]:10.6f}  {P3_SCH:10.6f}  {r['mis'][1]:10.6f}  {r['Q'][2]:10.6f}       -           -")
    print(f"max mismatch = {r['maxmis']:.3e}")
    if r["J"] is not None:
        print("Jacobian:\n", r["J"])
        print("Corrections (d_delta2, d_delta3, d_V2) =", r["dx"])
print(f"\nNR converged in {N} iterations")

# data for the plots
it_idx = np.arange(N + 1)
it1 = np.arange(1, N + 1)
d2_h = np.array([r["x"][0] for r in its])
d3_h = np.array([r["x"][1] for r in its])
v2_h = np.array([r["x"][2] for r in its])
dx_h = np.array([its[k-1]["dx"] for k in range(1, N + 1)])
P2c = np.array([r["P"][1] for r in its]) * S_BASE
P3c = np.array([r["P"][2] for r in its]) * S_BASE
Q2c = np.array([r["Q"][1] for r in its]) * S_BASE

#final results
fin = its[-1]
Vmag, dlt = fin["V"], fin["d"]
Vc = Vmag * np.exp(1j * dlt)                      # bus voltages as complex numbers


def line_analysis(Vc):
    """Line flows, losses, line efficiency and system totals."""
    flows = []
    for (i, j, z) in LINES:
        I = (Vc[i-1] - Vc[j-1]) / z
        Sij = Vc[i-1] * np.conj(I) * S_BASE       # power leaving bus i
        Sji = Vc[j-1] * np.conj(-I) * S_BASE      # power leaving bus j
        loss = Sij + Sji
        if Sij.real >= 0:                         # real power flows i -> j
            send, recv, direction = Sij, -Sji, f"{i}->{j}"
        else:
            send, recv, direction = Sji, -Sij, f"{j}->{i}"
        flows.append(dict(i=i, j=j, Sij=Sij, Sji=Sji, loss=loss, dir=direction,
                          send=send, recv=recv, eff=100 * recv.real / send.real))
    Sb = Vc * np.conj(Y @ Vc) * S_BASE
    tot = dict(P_bus=Sb.real, Q_bus=Sb.imag,
               P_gen=Sb.real[0] + Sb.real[2], Q_gen=Sb.imag[0] + Sb.imag[2],
               P_load=-Sb.real[1], Q_load=-Sb.imag[1],
               P_loss=sum(f["loss"].real for f in flows),
               Q_loss=sum(f["loss"].imag for f in flows))
    tot["eff"] = 100 * tot["P_load"] / tot["P_gen"]
    return flows, tot


flows, tot = line_analysis(Vc)
P_bus, Q_bus = tot["P_bus"], tot["Q_bus"]
P_gen, Q_gen, P_load, Q_load = tot["P_gen"], tot["Q_gen"], tot["P_load"], tot["Q_load"]
P_loss, Q_loss, sys_eff = tot["P_loss"], tot["Q_loss"], tot["eff"]


def print_results(title, V, flows, tot):
    print(f"\n{title}")
    print("Bus   |V| (pu)   delta (rad)   delta (deg)   P inj (MW)   Q inj (Mvar)")
    for b in range(3):
        print(f"  {b+1}  {abs(V[b]):9.6f}  {np.angle(V[b]):11.6f}  {np.degrees(np.angle(V[b])):11.4f}"
              f"  {tot['P_bus'][b]:11.4f}  {tot['Q_bus'][b]:12.4f}")
    print("Line  direction  P sent   Q sent   P recv   Q recv   P loss   Q loss   Eff(%)")
    for f in flows:
        print(f" {f['i']}-{f['j']}   {f['dir']:>6}  {f['send'].real:8.4f} {f['send'].imag:8.4f} "
              f"{f['recv'].real:8.4f} {f['recv'].imag:8.4f} {f['loss'].real:8.4f} {f['loss'].imag:8.4f} {f['eff']:8.3f}")
    print(f"Total generation = {tot['P_gen']:.4f} MW, {tot['Q_gen']:.4f} Mvar")
    print(f"Total load       = {tot['P_load']:.4f} MW, {tot['Q_load']:.4f} Mvar")
    print(f"Total loss       = {tot['P_loss']:.4f} MW, {tot['Q_loss']:.4f} Mvar")
    print(f"System efficiency = {tot['eff']:.3f} %")


print_results("NR FINAL RESULTS", Vc, flows, tot)
print(f"Number of NR iterations = {N}")

#calculating GS

S2_sch = P2_SCH + 1j * Q2_SCH


def gs_mismatch(V):
    S = V * np.conj(Y @ V)
    return np.array([P2_SCH - S[1].real, P3_SCH - S[2].real, Q2_SCH - S[1].imag]), S


Vg = np.array([V1_MAG, 1.0, V3_MAG], dtype=complex)        
m0, S0 = gs_mismatch(Vg)
gs = [dict(k=0, V=Vg.copy(), Q3=S0[2].imag, mis=m0, maxmis=np.max(np.abs(m0)), dVmax=np.nan)]
gs_converged = False
for k in range(1, MAX_IT + 1):
    Vold = Vg.copy()
  
    Vg[1] = (np.conj(S2_sch) / np.conj(Vg[1]) - Y[1, 0]*Vg[0] - Y[1, 2]*Vg[2]) / Y[1, 1]
   
    Q3 = -np.imag(np.conj(Vg[2]) * (Y[2] @ Vg))
    v3 = ((P3_SCH - 1j*Q3) / np.conj(Vg[2]) - Y[2, 0]*Vg[0] - Y[2, 1]*Vg[1]) / Y[2, 2]
    Vg[2] = V3_MAG * v3 / abs(v3)
    mis, S = gs_mismatch(Vg)
    gs.append(dict(k=k, V=Vg.copy(), Q3=S[2].imag, mis=mis,
                   maxmis=np.max(np.abs(mis)), dVmax=np.max(np.abs(Vg - Vold))))
    if gs[-1]["maxmis"] < TOL:
        gs_converged = True
        break
if not gs_converged:
    raise RuntimeError("Gauss-Seidel did not converge")
GN = len(gs) - 1                                           # number of GS iterations

print("\nGAUSS-SEIDEL ITERATIONS")
print("Iter   |V2|       d2(rad)     |V3|       d3(rad)     Q3(pu)    max mismatch")
for r in gs:
    print(f"{r['k']:3d}   {abs(r['V'][1]):8.6f}  {np.angle(r['V'][1]):10.6f}  {abs(r['V'][2]):8.6f}  "
          f"{np.angle(r['V'][2]):10.6f}  {r['Q3']:8.5f}   {r['maxmis']:.3e}")
gs_fin = gs[-1]
gs_V = gs_fin["V"]
gs_Vmag, gs_dlt = np.abs(gs_V), np.angle(gs_V)
gs_flows, gs_tot = line_analysis(gs_V)
print_results("GS FINAL RESULTS", gs_V, gs_flows, gs_tot)
print(f"Number of GS iterations = {GN}")

#comparison of NR and GS
cmp_rows = [
    ("Iterations to converge", f"{N}", f"{GN}"),
    ("Final max mismatch (pu)", f"{fin['maxmis']:.2e}", f"{gs_fin['maxmis']:.2e}"),
    ("|V2| (pu)", f"{Vmag[1]:.6f}", f"{gs_Vmag[1]:.6f}"),
    ("delta2 (deg)", f"{np.degrees(dlt[1]):.4f}", f"{np.degrees(gs_dlt[1]):.4f}"),
    ("delta3 (deg)", f"{np.degrees(dlt[2]):.4f}", f"{np.degrees(gs_dlt[2]):.4f}"),
    ("Total generation (MW)", f"{P_gen:.4f}", f"{gs_tot['P_gen']:.4f}"),
    ("Total loss (MW)", f"{P_loss:.4f}", f"{gs_tot['P_loss']:.4f}"),
    ("System efficiency (%)", f"{sys_eff:.3f}", f"{gs_tot['eff']:.3f}"),
]
max_dV = np.max(np.abs(Vc - gs_V))
print("\nCOMPARISON")
print(f"{'':<28}{'NR':>14}{'GS':>14}")
for name, a_, b_ in cmp_rows:
    print(f"{name:<28}{a_:>14}{b_:>14}")
print(f"Largest voltage difference between NR and GS = {max_dV:.2e} pu")

#graphs

PURPLE, DEEP, BLUE = "#7B3FBF", "#3E1F78", "#3FA0E0"
LILAC, PALE, PAGE = "#C9B6EA", "#EAF4FD", "#F5F0FC"


def tidy(ax, title, ylabel, xlabel="Iteration"):
    ax.set_facecolor(PALE)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=DEEP)
    ax.set_xlabel(xlabel, color=DEEP, fontsize=8)
    ax.set_ylabel(ylabel, color=DEEP, fontsize=8)
    ax.grid(True, color="white", linewidth=1.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PURPLE)
    ax.spines["bottom"].set_color(PURPLE)
    ax.tick_params(colors=DEEP, labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def tag(ax, x, y, above=True):
    ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                xytext=(0, 9 if above else -15), ha="center", fontsize=7, color=DEEP,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=LILAC))


def draw_lines(ax, xs, series, title, ylabel, labels=True):
    """series = list of (y, legend text, colour, dashed?)"""
    for y, name, col, dashed in series:
        if dashed:
            ax.plot(xs, y, "--", color=col, lw=1.8, label=name)
        else:
            ax.plot(xs, y, "-D", color=col, lw=2.2, ms=6, mfc="white", mec=col, mew=1.8, label=name)
            if labels:
                for xv, yv in zip(xs, y):
                    tag(ax, xv, yv)
        tidy(ax, title, ylabel)
    if len(series) == 1:                           
        y = series[0][0]
        rng = (max(y) - min(y)) or 1e-9
        lo = min(y) - 0.35 * rng
        ax.set_ylim(lo, max(y) + 0.35 * rng)
        ax.fill_between(xs, y, lo, color=BLUE, alpha=0.25)
    else:
        ax.margins(y=0.25)
        ax.legend(fontsize=7, frameon=False)


def draw_bars(ax, xs, vals, title, ylabel):
    ax.bar(xs, vals, width=0.5, color=BLUE, edgecolor=PURPLE, linewidth=2)
    for xv, yv in zip(xs, vals):
        tag(ax, xv, yv, above=yv >= 0)
    tidy(ax, title, ylabel)
    ax.margins(y=0.35)
    ax.axhline(0, color=PURPLE, lw=1)


def draw_voltage_bars(ax, a, b):
    xb, w = np.arange(3), 0.36
    ax.bar(xb - w/2, a, w, color=PURPLE, label="NR")
    ax.bar(xb + w/2, b, w, color=BLUE, label="GS")
    for k in range(3):
        ax.text(k - w/2, a[k] + 0.002, f"{a[k]:.4f}", ha="center", fontsize=7, color=DEEP)
        ax.text(k + w/2, b[k] + 0.002, f"{b[k]:.4f}", ha="center", fontsize=7, color=DEEP)
    tidy(ax, "Final |V|: NR and GS", "|V| (pu)", xlabel="")
    ax.xaxis.set_major_locator(plt.FixedLocator(xb))
    ax.set_xticklabels(["Bus 1", "Bus 2", "Bus 3"])
    ax.set_ylim(0.9, 1.08)
    ax.legend(fontsize=7, frameon=False)


def draw_convergence(ax):
    ax.semilogy(it_idx, [r["maxmis"] for r in its], "-D", color=PURPLE, lw=2.2, ms=6,
                mfc="white", mec=PURPLE, mew=1.8, label=f"NR ({N} iterations)")
    ax.semilogy(range(GN + 1), [r["maxmis"] for r in gs], "-o", color=BLUE, lw=2.2, ms=5,
                mfc="white", mec=BLUE, mew=1.8, label=f"GS ({GN} iterations)")
    ax.axhline(TOL, color=DEEP, ls=":", lw=1.5, label="tolerance")
    tidy(ax, "Convergence: NR and GS", "Max mismatch (pu)")
    ax.legend(fontsize=7, frameon=False)


def draw_all(axs):
    """The 12 graphs of the main window."""
    draw_lines(axs[0, 0], it_idx, [(d2_h, "", PURPLE, False)], "δ2 vs iteration", "δ2 (rad)")
    draw_lines(axs[0, 1], it_idx, [(d3_h, "", PURPLE, False)], "δ3 vs iteration", "δ3 (rad)")
    draw_lines(axs[0, 2], it_idx, [(v2_h, "", PURPLE, False)], "|V2| vs iteration", "|V2| (pu)")
    draw_bars(axs[1, 0], it1, dx_h[:, 0], "Δδ2 vs iteration", "Δδ2 (rad)")
    draw_bars(axs[1, 1], it1, dx_h[:, 1], "Δδ3 vs iteration", "Δδ3 (rad)")
    draw_bars(axs[1, 2], it1, dx_h[:, 2], "Δ|V2| vs iteration", "Δ|V2| (pu)")
    draw_pq_p(axs[2, 0])
    draw_pq_q(axs[2, 1])
    draw_voltage_bars(axs[2, 2], Vmag, gs_Vmag)
    gs_it = np.arange(GN + 1)
    draw_lines(axs[3, 0], gs_it, [([abs(r["V"][1]) for r in gs], "GS |V2|", BLUE, False),
                                  (np.full(GN + 1, Vmag[1]), "NR final", PURPLE, True)],
               "GS: |V2| vs iteration", "|V2| (pu)", labels=False)
    draw_lines(axs[3, 1], gs_it, [([np.angle(r["V"][1]) for r in gs], "GS δ2", BLUE, False),
                                  ([np.angle(r["V"][2]) for r in gs], "GS δ3", PURPLE, False),
                                  (np.full(GN + 1, dlt[1]), "NR δ2", BLUE, True),
                                  (np.full(GN + 1, dlt[2]), "NR δ3", PURPLE, True)],
               "GS: δ2 and δ3 vs iteration", "angle (rad)", labels=False)
    draw_convergence(axs[3, 2])


def draw_pq_p(ax):
    draw_lines(ax, it_idx, [(P2c, "P2 calculated", PURPLE, False),
                            (np.full(N + 1, P2_SCH * S_BASE), "P2 scheduled", PURPLE, True),
                            (P3c, "P3 calculated", BLUE, False),
                            (np.full(N + 1, P3_SCH * S_BASE), "P3 scheduled", BLUE, True)],
               "Calculated and scheduled P", "P (MW)", labels=False)


def draw_pq_q(ax):
    draw_lines(ax, it_idx, [(Q2c, "Q2 calculated", PURPLE, False),
                            (np.full(N + 1, Q2_SCH * S_BASE), "Q2 scheduled", PURPLE, True)],
               "Calculated and scheduled Q", "Q (Mvar)", labels=False)


fig, axs = plt.subplots(4, 3, figsize=(15, 13), facecolor=PAGE)
fig.suptitle("Three-bus load flow: Newton-Raphson, Gauss-Seidel and comparison",
             fontsize=14, fontweight="bold", color=DEEP)
draw_all(axs)
fig.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
