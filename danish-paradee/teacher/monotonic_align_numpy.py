"""Numpy monotonic alignment used when the Cython extension is unavailable."""

from __future__ import annotations

import numpy as np


def maximum_path_c(paths, values, t_xs, t_ys, max_neg_val=-1e9):
    batch = values.shape[0]
    for i in range(batch):
        _maximum_path_each(paths[i], values[i], int(t_xs[i]), int(t_ys[i]), float(max_neg_val))


def _maximum_path_each(path, value, t_x, t_y, max_neg_val):
    index = t_x - 1
    for y in range(t_y):
        x_start = max(0, t_x + y - t_y)
        x_end = min(t_x, y + 1)
        for x in range(x_start, x_end):
            v_cur = max_neg_val if x == y else value[x, y - 1]
            if x == 0:
                v_prev = 0.0 if y == 0 else max_neg_val
            else:
                v_prev = value[x - 1, y - 1]
            value[x, y] = max(v_cur, v_prev) + value[x, y]
    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index -= 1
