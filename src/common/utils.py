#!/usr/bin/env python
# -*- coding: utf-8 -*-

from statistics import mean, median

import random
import numpy as np
import torch

def gen_stats(data):
    return min(data), max(data), mean(data), median(data)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
