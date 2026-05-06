# Copyright (c) 2026 Xiaomi Corporation and Shandong University
#
# This source code is licensed under the MIT License.
# See the LICENSE file in the project root for license information.

from common_utils import nonzero_averaging
from model.attention_layer import *
from model.sub_layers import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.utils.convert_parameters import _check_param_device


class DualAttentionNetwork(nn.Module):
    def __init__(self, config):
        super(DualAttentionNetwork, self).__init__()

        self.pop_size = config.pop_size
        self.fea_j_input_dim = config.fea_j_input_dim
        self.fea_m_input_dim = config.fea_m_input_dim
        self.output_dim_per_layer = config.layer_fea_output_dim
        self.num_heads_OAB = config.num_heads_OAB
        self.num_heads_MAB = config.num_heads_MAB
        self.last_layer_activate = nn.ELU()

        self.num_dan_layers = len(self.num_heads_OAB)
        assert len(config.num_heads_MAB) == self.num_dan_layers
        assert len(self.output_dim_per_layer) == self.num_dan_layers
        self.alpha = 0.2
        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.dropout_prob = config.dropout_prob

        num_heads_OAB_per_layer = [1] + self.num_heads_OAB
        num_heads_MAB_per_layer = [1] + self.num_heads_MAB

        mid_dim = self.output_dim_per_layer[:-1]

        j_input_dim_per_layer = [self.fea_j_input_dim] + mid_dim
        m_input_dim_per_layer = [self.fea_m_input_dim] + mid_dim

        self.op_attention_blocks = torch.nn.ModuleList()
        self.mch_attention_blocks = torch.nn.ModuleList()

        for i in range(self.num_dan_layers):
            self.op_attention_blocks.append(
                MultiHeadOpAttnBlock(
                    input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                    num_heads=self.num_heads_OAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob,
                    pop_size=self.pop_size
                )
            )

        for i in range(self.num_dan_layers):
            self.mch_attention_blocks.append(
                MultiHeadMchAttnBlock(
                    node_input_dim=num_heads_MAB_per_layer[i] * m_input_dim_per_layer[i],
                    edge_input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                    num_heads=self.num_heads_MAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob,
                    pop_size=self.pop_size
                )
            )

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx):
        _, sz_b, M, _, J = comp_idx.size()

        comp_idx_for_mul = comp_idx.reshape(self.pop_size, sz_b, -1, J)

        for layer in range(self.num_dan_layers):
            candidate_idx = candidate.unsqueeze(-1).repeat(1, 1, 1, fea_j.shape[-1]).type(torch.int64)

            fea_j_jc = torch.gather(fea_j, 2, candidate_idx).type(torch.float32)
            comp_val_layer = torch.matmul(comp_idx_for_mul, fea_j_jc).reshape(self.pop_size, sz_b, M, M, -1)
            fea_j = self.op_attention_blocks[layer](fea_j, op_mask)
            fea_m = self.mch_attention_blocks[layer](fea_m, mch_mask, comp_val_layer)

        fea_j_global = nonzero_averaging(fea_j)
        fea_m_global = nonzero_averaging(fea_m)

        return fea_j, fea_m, fea_j_global, fea_m_global


class DANIEL(nn.Module):
    def __init__(self, config):
        super(DANIEL, self).__init__()
        device = torch.device(config.device)

        self.pop_size = config.pop_size
        self.pair_input_dim = 8
        self.embedding_output_dim = config.layer_fea_output_dim[-1]

        self.feature_exact = DualAttentionNetwork(config).to(device)
        self.actor = Actor(
            config.num_mlp_layers_actor,
            4 * self.embedding_output_dim + self.pair_input_dim,
            config.hidden_dim_actor,
            1,
            self.pop_size
        ).to(device)

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx, dynamic_pair_mask, fea_pairs):
        fea_j, fea_m, fea_j_global, fea_m_global = self.feature_exact(
            fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx
        )

        _, sz_b, M, _, J = comp_idx.size()
        d = fea_j.size(-1)

        candidate_idx = candidate.unsqueeze(-1).repeat(1, 1, 1, d)
        candidate_idx = candidate_idx.type(torch.int64)

        Fea_j_JC = torch.gather(fea_j, 2, candidate_idx)

        Fea_j_JC_serialized = Fea_j_JC.unsqueeze(3).repeat(1, 1, 1, M, 1).reshape(
            self.pop_size, sz_b, M * J, d
        )
        Fea_m_serialized = fea_m.unsqueeze(2).repeat(1, 1, J, 1, 1).reshape(
            self.pop_size, sz_b, M * J, d
        )

        Fea_Gj_input = fea_j_global.unsqueeze(2).expand_as(Fea_j_JC_serialized)
        Fea_Gm_input = fea_m_global.unsqueeze(2).expand_as(Fea_j_JC_serialized)

        fea_pairs = fea_pairs.reshape(
            self.pop_size, sz_b, -1, self.pair_input_dim
        )

        candidate_feature = torch.cat(
            (Fea_j_JC_serialized, Fea_m_serialized, Fea_Gj_input, Fea_Gm_input, fea_pairs),
            dim=-1
        )

        candidate_scores = self.actor(candidate_feature)
        candidate_scores = candidate_scores.squeeze(-1)

        candidate_scores[dynamic_pair_mask.reshape(self.pop_size, sz_b, -1)] = float('-inf')
        pi = F.softmax(candidate_scores, dim=2)

        return pi

    def get_weights(self):
        return self.parameters_to_vector()

    def set_weights(self, vector):
        torch.clamp(vector, -10.0, 10.0, out=vector)
        self.vector_to_parameters(vector)

    def parameters_to_vector(self) -> torch.Tensor:
        param_device = None
        vec = []
        for param in self.parameters():
            if param.requires_grad:
                param_device = _check_param_device(param, param_device)
                vec.append(param.view(-1))
        return torch.cat(vec)

    def vector_to_parameters(self, vec: torch.Tensor) -> None:
        if not isinstance(vec, torch.Tensor):
            raise TypeError(
                "expected torch.Tensor, but got: {}".format(torch.typename(vec))
            )

        param_device = None
        pointer = 0
        for param in self.parameters():
            if param.requires_grad:
                param_device = _check_param_device(param, param_device)
                num_param = param.numel() // self.pop_size
                param.data = vec[:, pointer: pointer + num_param].view_as(param).data
                pointer += num_param
