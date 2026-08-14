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


