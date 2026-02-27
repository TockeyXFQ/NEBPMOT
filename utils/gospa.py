# ------------------------------------------------------------------------
# Neural Enhanced Belief Propagation for Multiobject Tracking
# Copyright (c) 2025 MIngchao Liang. All Rights Reserved.
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------


import os
import sys
sys.path.append(os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn.functional as func

from scipy.optimize import linear_sum_assignment

def solve_dense(cost_matrix):
    """Drop-in replacement for lapsolver.solve_dense that handles NaN entries."""
    finite_mask = np.isfinite(cost_matrix)
    if not finite_mask.any():
        return np.array([], dtype=int), np.array([], dtype=int)
    big = np.nanmax(np.abs(cost_matrix[finite_mask])) * 1e6 + 1e9
    clean = np.where(finite_mask, cost_matrix, big)
    row_inds, col_inds = linear_sum_assignment(clean)
    valid = finite_mask[row_inds, col_inds]
    return row_inds[valid], col_inds[valid]

def gospa(X, Y, order = 1, cutoff = 2):
    '''
    Calculate euclidean distances based GOSPA

    Parameters
    ----------
    X, Y: torch.Tensor
    - Sets of tracks and truths, respectively

    order: float
    - Order of GOSPA

    cutoff: float
    - Cutoff distance
    '''

    assert isinstance(X, torch.Tensor)
    assert isinstance(Y, torch.Tensor)
    assert isinstance(order, (int, float))
    assert isinstance(cutoff, (int, float))

    m, _ = X.shape
    n, _ = Y.shape

    cost = (torch.sum((X[:, :, None, :] - Y[:, None, :, :]) ** 2) ** 0.5)
    cost[cost > cutoff] = float('nan')
    cost = cost ** order

    row_inds, col_inds = solve_dense(cost.detach().cpu().numpy())
    num_matches = np.size(row_inds)

    loc_comp = torch.sum(cost(row_inds, row_inds))
    false_comp = (cutoff ** order) / 2 * (m - num_matches)
    miss_comp = (cutoff ** order) / 2 * (n - num_matches)

    all_comp = (loc_comp + false_comp + miss_comp) ** (1 / order)
    loc_comp = loc_comp ** (1 / order)
    false_comp = false_comp ** (1 / order)
    miss_comp = miss_comp ** (1 / order)

    return all_comp, loc_comp, false_comp, miss_comp
