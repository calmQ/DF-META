# Copyright (c) 2026 Xiaomi Corporation and Shandong University
#
# This source code is licensed under the MIT License.
# See the LICENSE file in the project root for license information.

from model.main_model import *
from model.main_model_master import *
from common_utils import eval_actions
import torch.nn as nn
import torch
from copy import deepcopy
from params import configs
import numpy as np

class META:
    def __init__(self, config):
        self.lr = config.lr
        self.gamma = config.gamma
        self.gae_lambda = config.gae_lambda
        self.eps_clip = config.eps_clip
        self.k_epochs = config.k_epochs
        self.tau = config.tau

        self.ploss_coef = config.ploss_coef
        self.vloss_coef = config.vloss_coef
        self.entloss_coef = config.entloss_coef
        self.minibatch_size = config.minibatch_size

        self.policy = DANIEL(config)
        self.policy_master = DANIEL_master(config)
        self.policy_master_in = DANIEL_master(config)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr)
        self.V_loss_2 = nn.MSELoss()
        self.device = torch.device(config.device)


def META_initialize():
    meta = META(config=configs)
    return meta
