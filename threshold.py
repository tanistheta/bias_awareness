"""
threshold.py -- Dynamic threshold mechanism
"""
import numpy as np
from config import DEFAULT_ALPHA, RAWNESS_TAU_CEILING, ALPHA_OPTIONS

def compute_threshold(rawness_score, alpha=DEFAULT_ALPHA):
    tau = np.exp(-alpha * rawness_score)
    tau = min(tau, RAWNESS_TAU_CEILING)
    return round(tau, 4)

def get_sensitivity_label(alpha):
    return {0.5: 'Low', 1.0: 'Medium', 2.0: 'High', 3.0: 'Very High'}.get(alpha, f'Custom ({alpha})')
