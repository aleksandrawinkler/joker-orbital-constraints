#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import astropy.units as u
import astropy.constants as const
from astropy.time import Time
from scipy.stats import norm
import thejoker as tj


def load_data():
    dates = [
        "2026-10-02 15:40:58", "2026-10-03 15:10:06", "2026-10-07 15:36:12", "2026-10-09 15:09:12",
        "2026-10-10 14:52:19", "2026-10-12 11:19:57", "2026-10-12 11:25:17", "2026-10-12 11:30:13",
        "2026-10-12 11:35:15", "2026-10-12 11:46:38", "2026-10-12 11:51:37", "2026-10-13 11:09:47",
        "2026-10-14 15:20:17", "2026-10-16 15:17:44"
    ]
    rv_values = [
        16.616, 11.8, 31.889, 11.0429, 31.498, 8.891, 8.767, 
        8.992, 9.038, 9.118, 9.143, 29.092, 19.343, 31.164
    ]
    rv_errors = [
        0.597, 0.559, 0.497, 0.31, 0.357, 0.23, 0.24, 
        0.23, 0.23, 0.23, 0.23, 0.26, 0.69, 0.488
    ]
    t = Time(dates, scale="utc").tdb.jd
    rv = np.array(rv_values) * (u.km / u.s)
    rv_err = np.array(rv_errors) * (u.km / u.s)
    return tj.RVData(t=t, rv=rv, rv_err=rv_err)


def solve_companion_mass(f_M, m_b, sin_i):
    """f(M) = (M_c * sin_i)^3 / (M_b + M_c)^2 for M_c."""
    m_c = (f_M ** (1.0 / 3.0) * m_b ** (2.0 / 3.0)) / sin_i
    for _ in range(25):
        m_c = ((f_M * (m_b + m_c) ** 2) ** (1.0 / 3.0)) / sin_i
    return m_c


def fmt(arr, decimals=3):
    q16, q50, q84 = np.percentile(arr, [16, 50, 84])
    return f"{q50:.{decimals}f} (+{q84 - q50:.{decimals}f} / -{q50 - q16:.{decimals}f})"


# faster rejection sampling (no MCMC)
rv_data = load_data()
prior = tj.JokerPrior.default(
    P_min=1.0 * u.day,
    P_max=15.0 * u.day,
    sigma_K0=20 * (u.km / u.s),
    sigma_v=100 * (u.km / u.s),
)
joker = tj.TheJoker(prior)
prior_samples = prior.sample(size=2_000_000)
samples = joker.rejection_sample(rv_data, prior_samples=prior_samples, max_posterior_samples=2000)
samples = samples.wrap_K()
print(f"{len(samples)} posterior samples\n")

# orbital parameters from TheJoker
P_day = samples["P"].to(u.day).value
e = samples["e"].value
K_kms = np.abs(samples["K"].to(u.km / u.s).value)
gamma_kms = samples["v0"].to(u.km / u.s).value
n_draws = len(P_day)

# a_B*sin(i) in AU
a_b_sini_au = ((K_kms * (u.km / u.s) * P_day * u.day * np.sqrt(1 - e**2)) / (2 * np.pi)).to(u.AU).value

# binary mass function f(M) in M_sun
f_M = 1.0361e-7 * ((1.0 - e**2) ** 1.5) * P_day * (K_kms**3)

# here you can add your own regimes of mass/radius
regimes = [
    {"label": "1.11 / 1.30 (StarHorse)", "M_B": 1.11, "M_B_err": 0.0, "R_B": 1.30, "R_B_err": 0.0},
    {"label": "1.37 / 1.59 (Kepler)", "M_B": 1.37, "M_B_err": 0.0, "R_B": 1.59, "R_B_err": 0.0},]

vsini_obs, vsini_err = 7.481, 0.308
prot_val, prot_err = 4.07, 0.05
conv_factor = (2 * np.pi * const.R_sun / u.day).to(u.km / u.s).value

for reg in regimes:
    # bayesian posterior sampling
    n_prior = 200_000
    cos_i_pool = np.random.uniform(0.0, 1.0, size=n_prior)
    sin_i_pool = np.sqrt(1.0 - cos_i_pool**2)
    r_pool = np.abs(np.random.normal(reg["R_B"], reg["R_B_err"], size=n_prior))
    p_pool = np.abs(np.random.normal(prot_val, prot_err, size=n_prior))

    vsini_model = conv_factor * (r_pool / p_pool) * sin_i_pool
    weights = norm.pdf(vsini_obs, loc=vsini_model, scale=vsini_err)
    weights /= np.sum(weights)
    sin_i_bayes = sin_i_pool[np.random.choice(n_prior, size=n_draws, replace=True, p=weights)]

    # monte carlo calculation sin(i)=(P_rotv_Bsini)/(2piR_B)
    r_draws = np.abs(np.random.normal(reg["R_B"], reg["R_B_err"], size=n_draws))
    p_draws = np.abs(np.random.normal(prot_val, prot_err, size=n_draws))
    vsini_draws = np.abs(np.random.normal(vsini_obs, vsini_err, size=n_draws))
    
    sin_i_direct_raw = (p_draws * vsini_draws) / (conv_factor * r_draws)
    
    # only physically possible sini's
    valid = sin_i_direct_raw <= 1.0
    sin_i_direct = sin_i_direct_raw[valid]

    m_b_draws = np.random.normal(reg["M_B"], reg["M_B_err"], size=n_draws)

    # smallest mass the companion could be (happens when sini=1)
    mc_sini = solve_companion_mass(f_M, m_b_draws, sin_i=1.0)

    # M_C and a*sin(i) using bayesian sini
    mc_true = solve_companion_mass(f_M, m_b_draws, sin_i=sin_i_bayes)
    a_tot_sini_au = a_b_sini_au * (1.0 + m_b_draws / mc_true)

    # M_C using direct formula sin(i)
    mc_direct = solve_companion_mass(f_M[valid], m_b_draws[valid], sin_i=sin_i_direct)

    print(f"{reg['label']}")
    print(f"Period: {fmt(P_day, 3)}")
    print(f"Eccentricity: {fmt(e, 3)}")
    print(f"M_C sin i: {fmt(mc_sini, 3)}")
    print(f"gamma: {fmt(gamma_kms, 1)}")
    print(f"a sin i: {fmt(a_tot_sini_au, 3)}")
    print(f"sin i (bayesian): {fmt(sin_i_bayes, 2)}")
    print(f"M_C (bayesian) [M_sun]: {fmt(mc_true, 2)}")
    print(f"sin i (direct raw): {fmt(sin_i_direct_raw, 2)}") 
    print(f"sin i (direct <=1): {fmt(sin_i_direct, 2)}")
    print(f"M_C (direct): {fmt(mc_direct, 2)}\n")

