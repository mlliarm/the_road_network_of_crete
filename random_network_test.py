"""Is the road network of Crete like an Erdos-Renyi random network?

Compares Crete with
  (a) G(n, m) random networks with the same number of nodes and edges, and
  (b) degree-preserving rewirings of Crete itself: every town keeps its degree, but the
      links are rewired at random (keeping the network connected).
For each measure it prints the mean and standard deviation over the random networks, and
P(>=Crete), the fraction of them whose value is at least Crete's (1/(samples+1) means
none of them reached it).

Usage (from the repository root; about a minute and a half with 1000 samples):
    python3 random_network_test.py [edge_file] [samples]
Defaults: data/crt_edges_wo_weights.txt, 1000 samples.  Needs networkx, numpy, scipy.

@author: Michail Liarmakopoulos
"""
import sys
import random
import numpy as np
import networkx as nx
from scipy import stats

SAMPLES = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
SEED = 2006

EDGES = sys.argv[1] if len(sys.argv) > 1 else "data/crt_edges_wo_weights.txt"
edges = [tuple(l.split()) for l in open(EDGES) if l.strip()]
G = nx.Graph(edges)
n, m = G.number_of_nodes(), G.number_of_edges()
deg = np.array([d for _, d in G.degree()])


def measures(H):
    out = {
        "clustering (avg)": nx.average_clustering(H),
        "transitivity": nx.transitivity(H),
        "connected": float(nx.is_connected(H)),
        "max degree": max(d for _, d in H.degree()),
        "degree var/mean": np.var([d for _, d in H.degree()]) / np.mean([d for _, d in H.degree()]),
        "assortativity": nx.degree_assortativity_coefficient(H),
    }
    C = H.subgraph(max(nx.connected_components(H), key=len))
    out["avg shortest path"] = nx.average_shortest_path_length(C)
    out["diameter"] = nx.diameter(C)
    return out


crete = measures(G)
rng = random.Random(SEED)

er = [measures(nx.gnm_random_graph(n, m, seed=rng.randrange(2**31))) for _ in range(SAMPLES)]

rew = []
for _ in range(SAMPLES):
    H = G.copy()
    nx.connected_double_edge_swap(H, nswap=10 * m, seed=rng.randrange(2**31))
    rew.append(measures(H))

print(f"Crete: {n} nodes, {m} edges, mean degree {2*m/n:.2f}, density {nx.density(G):.4f}")
print(f"Crete degrees: mean {deg.mean():.2f}, variance {deg.var():.2f}")
# Poisson goodness of fit for the degrees (bins with expected >= 5 merged at the ends)
lam = deg.mean()
ks = np.arange(deg.max() + 1)
obs = np.bincount(deg, minlength=len(ks)).astype(float)
exp = stats.poisson.pmf(ks, lam) * n
exp[-1] += n - exp.sum()                       # tail mass into last bin
lo, hi = 0, len(ks) - 1
while exp[:lo + 1].sum() < 5: lo += 1
while exp[hi:].sum() < 5: hi -= 1
o = np.concatenate(([obs[:lo + 1].sum()], obs[lo + 1:hi], [obs[hi:].sum()]))
e = np.concatenate(([exp[:lo + 1].sum()], exp[lo + 1:hi], [exp[hi:].sum()]))
chi2 = ((o - e) ** 2 / e).sum()
dof = len(o) - 2
print(f"Poisson fit of the degrees: chi2 = {chi2:.2f}, dof = {dof}, p = {stats.chi2.sf(chi2, dof):.3f}")
print()
print(f"{'measure':20s} {'Crete':>8s} | {'G(n,m) mean ± sd':>18s} {'P(>=Crete)':>10s} | "
      f"{'rewired mean ± sd':>18s} {'P(>=Crete)':>10s}")
for k in crete:
    a = np.array([s[k] for s in er]); b = np.array([s[k] for s in rew])
    pa = (np.sum(a >= crete[k]) + 1) / (len(a) + 1)
    pb = (np.sum(b >= crete[k]) + 1) / (len(b) + 1)
    print(f"{k:20s} {crete[k]:8.3f} | {a.mean():8.3f} ± {a.std():6.3f}   {pa:10.4f} | "
          f"{b.mean():8.3f} ± {b.std():6.3f}   {pb:10.4f}")
