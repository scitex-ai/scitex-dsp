#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# File: ./scitex_repo/src/scitex/dsp/_misc.py

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from scitex_decorators import torch_fn


@torch_fn
def ensure_3d(x):
    if x.ndim == 1:  # assumes (seq_len,)
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 2:  # assumes (batch_siize, seq_len)
        x = x.unsqueeze(1)
    return x


# @torch_fn
# def unbias(x, dim=-1, fn="mean"):
#     if fn == "mean":
#         return x - x.mean(dim=dim, keepdims=True)
#     if fn == "min":
#         return x - x.min(dim=dim, keepdims=True)[0]


# EOF
