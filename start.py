import networkx as nx 
import matplotlib.pyplot as plt
import numpy as np 
from scipy.optimize import brentq

## Parameters 

mean_k = 5
N = 200
Time = 2000

r = 0.05
g_star = 0.02
D = 1.0
F_star = D / (r - g_star)

mu = 0.05
sigma = 0.35

gamma = 0.85 * mu / mean_k

g_scale = 0.03
g_cap = 0.9 * r

beta = 6.0
q_max = 1.0

def graph_maker():
    k = mean_k
    graphs = {}
    graphs["ring (k-reg)"] = nx.watts_strogatz_graph(N, k, 0.0, seed=1)
    graphs["small-world (WS p=0.1)"] = nx.watts_strogatz_graph(N, k, 0.1, seed=1)
    graphs["Erdos Reyni"] = nx.gnm_random_graph(N, N * k // 2, seed=1)
    graphs["Barabasi-Albert"] = nx.barabasi_albert_graph(N, k // 2, seed=1)    
    graphs["complete"] = nx.complete_graph(N)    
    return graphs

def lambda_max(A):
    return np.max(np.linalg.eigvalsh(A))

def run(A, gamma_val, seed):
    rng_local = np.random.default_rng(seed)
    h = np.zeros(N)
    price_path = np.zeros(Time)
    gbar_path = np.zeros(Time)
    
    for t in range(Time):
        ell = rng_local.normal(0, sigma, N)
        h = (1-mu) * h + ell + gamma_val * (A @ h)
        h = np.clip(h, -60, 60)

        g_i = g_star + g_scale * np.tanh(h)
        g_i = np.clip(g_i, -g_cap + g_star, g_cap)        
        F_i = D / (r - g_i)

        def excess(p):
            return np.sum(q_max * np.tanh(beta * (F_i - p)/ p)) 
    lo, hi = 0.01 * F_star, 50 * F_star
    p_t = brentq(excess, lo, hi, xtol=1e-6)

    price_path[t] = p_t
    gbar_path[t] = g_i.mean()

    return price_path, gbar_path


graphs = graph_maker()
results = {}

for name, G in graphs.items():
    A = nx.to_numpy_array(G)
    lmax = lambda_max(A)
    mean_degree = 2 * G.number_of_edges() / N
    critical_ratio = gamma * lmax / mu

    price_path, gbar_path = run(A, gamma, seed = 42
                                )
    
    results[name] = (price_path, gbar_path, lmax, critical_ratio)

fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for name, (price_path, gbar_path, lmax, cr) in results.items():
    axes[0].plot(price_path / F_star, label=f"{name} (λmax={lmax:.1f}, ratio={cr:.2f})", lw=1.2)
    axes[1].plot(gbar_path, lw=1.2)
 
axes[0].axhline(1.0, color="k", ls="--", lw=0.8)
axes[0].set_ylabel("p(t) / F*")
axes[0].set_title("Price relative to fundamental, by network topology (same N, same mean degree)")
axes[0].legend(fontsize=8, loc="upper left")
 
axes[1].axhline(g_star, color="k", ls="--", lw=0.8)
axes[1].set_ylabel("mean belief ĝ(t)")
axes[1].set_xlabel("time")
axes[1].set_title("Mean growth-rate belief across agents")
 
plt.tight_layout()






