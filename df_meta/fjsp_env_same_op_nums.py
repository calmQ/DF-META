# Copyright (c) 2026 Xiaomi Corporation and Shandong University
#
# This source code is licensed under the MIT License.
# See the LICENSE file in the project root for license information.

from dataclasses import dataclass
import numpy as np
import numpy.ma as ma
import copy
from params import configs
import sys
import torch


@dataclass
class EnvState:
    """
        state definition
    """
    fea_j_tensor: torch.Tensor = None
    op_mask_tensor: torch.Tensor = None
    fea_m_tensor: torch.Tensor = None
    mch_mask_tensor: torch.Tensor = None
    dynamic_pair_mask_tensor: torch.Tensor = None
    comp_idx_tensor: torch.Tensor = None
    candidate_tensor: torch.Tensor = None
    fea_pairs_tensor: torch.Tensor = None

    device = torch.device(configs.device)

    def update(self, fea_j, op_mask, fea_m, mch_mask, dynamic_pair_mask,
               comp_idx, candidate, fea_pairs):
        device = self.device
        self.fea_j_tensor = fea_j.clone()
        self.fea_m_tensor = fea_m.clone()
        self.fea_pairs_tensor = fea_pairs.clone()

        self.op_mask_tensor = op_mask.clone()
        self.candidate_tensor = candidate.clone()
        self.mch_mask_tensor = mch_mask.clone()
        self.comp_idx_tensor = comp_idx.clone()
        self.dynamic_pair_mask_tensor = dynamic_pair_mask.clone()

    def print_shape(self):
        print(self.fea_j_tensor.shape)
        print(self.op_mask_tensor.shape)
        print(self.candidate_tensor.shape)
        print(self.fea_m_tensor.shape)
        print(self.mch_mask_tensor.shape)
        print(self.comp_idx_tensor.shape)
        print(self.dynamic_pair_mask_tensor.shape)
        print(self.fea_pairs_tensor.shape)


class FJSPEnvForSameOpNums:
    def __init__(self, n_j, n_m, pop_size):
        """
        :param n_j: the number of jobs
        :param n_m: the number of machines
        """
        self.number_of_jobs = n_j
        self.number_of_machines = n_m
        self.pop_size = pop_size
        self.old_state = EnvState()

        # the dimension of operation raw features
        self.op_fea_dim = 10
        # the dimension of machine raw features
        self.mch_fea_dim = 8

    def set_static_properties(self):
        self.multi_env_mch_diag = np.tile(
            np.eye(self.number_of_machines, dtype=bool)[np.newaxis, np.newaxis, :],
            (self.pop_size, self.number_of_envs, 1, 1)
        )

        self.env_idxs = np.repeat(
            np.expand_dims(np.arange(self.number_of_envs), axis=0),
            repeats=self.pop_size,
            axis=0
        )

        self.env_job_idx = self.env_idxs.repeat(self.number_of_jobs).reshape(
            self.pop_size,
            self.number_of_envs,
            self.number_of_jobs
        )

        self.op_idx = np.repeat(
            np.arange(self.number_of_ops)[np.newaxis, np.newaxis, :],
            repeats=self.pop_size,
            axis=0
        )

        self.pop_idxs = np.arange(self.pop_size).repeat(
            self.number_of_jobs * self.number_of_envs
        ).reshape(
            self.pop_size,
            self.number_of_envs,
            self.number_of_jobs
        )

        self.pop_idxs_step = np.arange(self.pop_size).repeat(
            self.number_of_envs
        ).reshape(
            self.pop_size,
            self.number_of_envs
        )

    def set_initial_data(self, job_length_list, op_pt_list):
        device = torch.device(configs.device)
        self.number_of_envs = len(job_length_list)

        self.job_length = np.repeat(
            np.expand_dims(np.array(job_length_list), axis=0),
            repeats=self.pop_size,
            axis=0
        )

        self.op_pt = np.repeat(
            np.expand_dims(np.array(op_pt_list), axis=0),
            repeats=self.pop_size,
            axis=0
        )

        self.number_of_ops = self.op_pt.shape[2]
        self.number_of_machines = op_pt_list[0].shape[1]
        self.number_of_jobs = job_length_list[0].shape[0]

        self.set_static_properties()

        self.pt_lower_bound = np.min(self.op_pt)
        self.pt_upper_bound = np.max(self.op_pt)
        self.true_op_pt = np.copy(self.op_pt)

        self.op_pt = (self.op_pt - self.pt_lower_bound) / (
                self.pt_upper_bound - self.pt_lower_bound + 1e-8
        )

        self.process_relation = (self.op_pt != 0)
        self.reverse_process_relation = ~self.process_relation

        self.compatible_op = np.sum(self.process_relation, 3)
        self.compatible_mch = np.sum(self.process_relation, 2)

        self.unmasked_op_pt = np.copy(self.op_pt)

        head_op_id = np.zeros((self.pop_size, self.number_of_envs, 1))

        self.job_first_op_id = np.concatenate(
            [
                head_op_id,
                np.cumsum(self.job_length, axis=2)[:, :, :-1]
            ],
            axis=2
        ).astype('int')

        self.job_last_op_id = self.job_first_op_id + self.job_length - 1

        self.initial_vars_init()
        self.init_op_mask()

        self.op_pt = ma.array(
            self.op_pt,
            mask=self.reverse_process_relation
        )

        self.op_mean_pt = np.mean(self.op_pt, axis=-1).data
        self.op_min_pt = np.min(self.op_pt, axis=-1).data
        self.op_max_pt = np.max(self.op_pt, axis=-1).data
        self.pt_span = self.op_max_pt - self.op_min_pt

        self.mch_min_pt = np.max(self.op_pt, axis=2).data
        self.mch_max_pt = np.max(self.op_pt, axis=2)

        self.op_ct_lb = copy.deepcopy(self.op_min_pt)

        for p in range(self.pop_size):
            for k in range(self.number_of_envs):
                for i in range(self.number_of_jobs):
                    self.op_ct_lb[p][k][
                    self.job_first_op_id[p][k][i]:
                    self.job_last_op_id[p][k][i] + 1
                    ] = np.cumsum(
                        self.op_ct_lb[p][k][
                        self.job_first_op_id[p][k][i]:
                        self.job_last_op_id[p][k][i] + 1
                        ]
                    )

        self.op_match_job_left_op_nums = np.array([
            np.array([
                np.repeat(
                    self.job_length[p][k],
                    repeats=self.job_length[p][k]
                )
                for k in range(self.number_of_envs)
            ])
            for p in range(self.pop_size)
        ])

        self.job_remain_work = []

        for p in range(self.pop_size):
            self.pop_job_remain_work = []
            for k in range(self.number_of_envs):
                self.pop_job_remain_work.append(
                    [
                        np.sum(
                            self.op_mean_pt[p][k][
                            self.job_first_op_id[p][k][i]:
                            self.job_last_op_id[p][k][i] + 1
                            ]
                        )
                        for i in range(self.number_of_jobs)
                    ]
                )
            self.job_remain_work.append(self.pop_job_remain_work)

        self.op_match_job_remain_work = np.array([
            np.array([
                np.repeat(
                    self.job_remain_work[p][k],
                    repeats=self.job_length[p][k]
                )
                for k in range(self.number_of_envs)
            ])
            for p in range(self.pop_size)
        ])

        self.construct_op_features_init()

        self.init_quality = np.max(self.op_ct_lb, axis=2)
        self.max_endTime = self.init_quality

        self.mch_available_op_nums = np.copy(self.compatible_mch)
        self.mch_current_available_op_nums = np.copy(self.compatible_mch)

        self.candidate_pt = np.array([
            np.array([
                self.unmasked_op_pt[p][k][self.candidate[p][k]]
                for k in range(self.number_of_envs)
            ])
            for p in range(self.pop_size)
        ])

        self.dynamic_pair_mask = (self.candidate_pt == 0)
        self.candidate_process_relation = np.copy(self.dynamic_pair_mask)

        self.mch_current_available_jc_nums = np.sum(
            ~self.candidate_process_relation,
            axis=2
        )

        self.mch_mean_pt = np.mean(
            self.op_pt,
            axis=2
        ).filled(0)

        self.comp_idx = self.logic_operator_init(
            x=~self.dynamic_pair_mask
        )

        self.init_mch_mask()
        self.construct_mch_features_init()

        self.construct_pair_features_init()

        self.current_makespan = torch.from_numpy(self.current_makespan).float().to(device)
        self.op_ct = torch.from_numpy(self.op_ct).float().to(device)
        self.mch_free_time = torch.from_numpy(self.mch_free_time).float().to(device)
        self.mch_remain_work = torch.from_numpy(self.mch_remain_work).float().to(device)
        self.mch_waiting_time = torch.from_numpy(self.mch_waiting_time).float().to(device)
        self.mch_working_flag = torch.from_numpy(self.mch_working_flag).float().to(device)
        self.next_schedule_time = torch.from_numpy(self.next_schedule_time).float().to(device)
        self.candidate_free_time = torch.from_numpy(self.candidate_free_time).float().to(device)
        self.true_op_ct = torch.from_numpy(self.true_op_ct).float().to(device)
        self.true_candidate_free_time = torch.from_numpy(self.true_candidate_free_time).float().to(device)
        self.true_mch_free_time = torch.from_numpy(self.true_mch_free_time).float().to(device)
        self.candidate = torch.from_numpy(self.candidate).long().to(device)
        self.mask = torch.from_numpy(self.mask).bool().to(device)
        self.op_scheduled_flag = torch.from_numpy(self.op_scheduled_flag).float().to(device)
        self.op_waiting_time = torch.from_numpy(self.op_waiting_time).float().to(device)
        self.op_remain_work = torch.from_numpy(self.op_remain_work).float().to(device)
        self.op_available_mch_nums = torch.from_numpy(self.op_available_mch_nums).float().to(device)
        self.pair_free_time = torch.from_numpy(self.pair_free_time).float().to(device)
        self.remain_process_relation = torch.from_numpy(self.remain_process_relation).bool().to(device)
        self.delete_mask_fea_j = torch.from_numpy(self.delete_mask_fea_j).bool().to(device)
        self.deleted_op_nodes = torch.from_numpy(self.deleted_op_nodes).bool().to(device)

        self.fea_j = torch.from_numpy(self.fea_j).float().to(device)
        self.op_mask = torch.from_numpy(self.op_mask).float().to(device)
        self.fea_m = torch.from_numpy(self.fea_m).float().to(device)
        self.mch_mask = torch.from_numpy(self.mch_mask).bool().to(device)
        self.dynamic_pair_mask = torch.from_numpy(self.dynamic_pair_mask).bool().to(device)
        self.comp_idx = torch.from_numpy(self.comp_idx).float().to(device)
        self.fea_pairs = torch.from_numpy(self.fea_pairs).float().to(device)
        self.op_ct_lb = torch.from_numpy(self.op_ct_lb).float().to(device)
        self.op_match_job_left_op_nums = torch.from_numpy(self.op_match_job_left_op_nums).float().to(device)
        self.op_match_job_remain_work = torch.from_numpy(self.op_match_job_remain_work).float().to(device)
        self.init_quality = torch.from_numpy(self.init_quality).float().to(device)
        self.candidate_pt = torch.from_numpy(self.candidate_pt).float().to(device)
        self.candidate_process_relation = torch.from_numpy(self.candidate_process_relation).bool().to(device)
        self.mch_current_available_op_nums = torch.from_numpy(self.mch_current_available_op_nums).float().to(device)
        self.mch_current_available_jc_nums = torch.from_numpy(self.mch_current_available_jc_nums).float().to(device)

        self.multi_env_mch_diag = torch.from_numpy(self.multi_env_mch_diag).bool().to(device)
        self.env_idxs = torch.from_numpy(self.env_idxs).long().to(device)
        self.env_job_idx = torch.from_numpy(self.env_job_idx).long().to(device)
        self.op_idx = torch.from_numpy(self.op_idx).long().to(device)
        self.pop_idxs = torch.from_numpy(self.pop_idxs).long().to(device)
        self.pop_idxs_step = torch.from_numpy(self.pop_idxs_step).long().to(device)

        self.reverse_process_relation = torch.from_numpy(self.reverse_process_relation).bool().to(device)
        self.job_last_op_id = torch.from_numpy(self.job_last_op_id).int().to(device)
        self.true_op_pt = torch.from_numpy(self.true_op_pt).int().to(device)
        self.unmasked_op_pt = torch.from_numpy(self.unmasked_op_pt).float().to(device)
        self.job_first_op_id = torch.from_numpy(self.job_first_op_id).long().to(device)
        self.op_mean_pt = torch.from_numpy(self.op_mean_pt).float().to(device)
        self.process_relation = torch.from_numpy(self.process_relation).bool().to(device)
        self.op_pt = torch.from_numpy(self.op_pt).float().to(device)

        self.op_min_pt = torch.from_numpy(self.op_min_pt).float().to(device)
        self.pt_span = torch.from_numpy(self.pt_span).float().to(device)
        self.mch_min_pt = torch.from_numpy(self.mch_min_pt).float().to(device)
        self.mch_mean_pt = torch.from_numpy(self.mch_mean_pt).float().to(device)
        self.op_max_pt = torch.from_numpy(self.op_max_pt).float().to(device)
        self.max_endTime = torch.from_numpy(self.max_endTime).float().to(device)
        self.compatible_op = torch.from_numpy(self.compatible_op).long().to(device)






        self.old_state.update(self.fea_j, self.op_mask,
                              self.fea_m, self.mch_mask,
                              self.dynamic_pair_mask, self.comp_idx, self.candidate,
                              self.fea_pairs)

        # old record
        self.old_op_mask = self.op_mask.clone()
        self.old_mch_mask = self.mch_mask.clone()
        self.old_op_ct_lb = self.op_ct_lb.clone()
        self.old_op_match_job_left_op_nums = self.op_match_job_left_op_nums.clone()
        self.old_op_match_job_remain_work = self.op_match_job_remain_work.clone()
        self.old_init_quality = self.init_quality.clone()
        self.old_candidate_pt = self.candidate_pt.clone()
        self.old_candidate_process_relation = self.candidate_process_relation.clone()
        self.old_mch_current_available_op_nums = self.mch_current_available_op_nums.clone()
        self.old_mch_current_available_jc_nums = self.mch_current_available_jc_nums.clone()
        # state
        self.state = copy.deepcopy(self.old_state)
        return self.state

    def reset(self):
        """
           reset the environments
        :return: the state
        """
        self.initial_vars()

        # copy the old data
        self.op_mask = self.old_op_mask.clone()
        self.mch_mask = self.old_mch_mask.clone()
        self.op_ct_lb = self.old_op_ct_lb.clone()
        self.op_match_job_left_op_nums = self.old_op_match_job_left_op_nums.clone()
        self.op_match_job_remain_work = self.old_op_match_job_remain_work.clone()
        self.init_quality = self.old_init_quality.clone()
        self.max_endTime = self.init_quality
        self.candidate_pt = self.old_candidate_pt.clone()
        self.candidate_process_relation = self.old_candidate_process_relation.clone()
        self.mch_current_available_op_nums = self.old_mch_current_available_op_nums.clone()
        self.mch_current_available_jc_nums = self.old_mch_current_available_jc_nums.clone()
        # copy the old state
        self.state = copy.deepcopy(self.old_state)
        return self.state

    def initial_vars(self):
        self.step_count = 0

        self.current_makespan = torch.full(
            (self.pop_size, self.number_of_envs),
            float("-inf")
        )

        self.op_ct = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.mch_free_time = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.mch_remain_work = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.mch_waiting_time = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.mch_working_flag = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.next_schedule_time = torch.zeros(
            (self.pop_size, self.number_of_envs)
        )

        self.candidate_free_time = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_jobs)
        )

        self.true_op_ct = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.true_candidate_free_time = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_jobs)
        )

        self.true_mch_free_time = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.candidate = self.job_first_op_id.clone()

        self.mask = torch.full(
            (self.pop_size, self.number_of_envs, self.number_of_jobs),
            fill_value=0,
            dtype=torch.bool
        )

        self.op_scheduled_flag = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.op_waiting_time = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.op_remain_work = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.op_available_mch_nums = (
                self.compatible_op.clone() / self.number_of_machines
        )

        self.pair_free_time = torch.zeros(
            (
                self.pop_size,
                self.number_of_envs,
                self.number_of_jobs,
                self.number_of_machines
            )
        )

        self.remain_process_relation = self.process_relation.clone()

        self.delete_mask_fea_j = torch.full(
            (
                self.pop_size,
                self.number_of_envs,
                self.number_of_ops,
                self.op_fea_dim
            ),
            fill_value=0,
            dtype=torch.bool
        )

        self.deleted_op_nodes = torch.full(
            (self.pop_size, self.number_of_envs, self.number_of_ops),
            fill_value=0,
            dtype=torch.bool
        )

    def initial_vars_init(self):
        self.step_count = 0

        self.current_makespan = np.full(
            (self.pop_size, self.number_of_envs),
            float("-inf")
        )

        self.op_ct = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.mch_free_time = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.mch_remain_work = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.mch_waiting_time = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.mch_working_flag = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.next_schedule_time = np.zeros(
            (self.pop_size, self.number_of_envs)
        )

        self.candidate_free_time = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_jobs)
        )

        self.true_op_ct = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.true_candidate_free_time = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_jobs)
        )

        self.true_mch_free_time = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_machines)
        )

        self.candidate = np.copy(self.job_first_op_id)

        self.mask = np.full(
            shape=(self.pop_size, self.number_of_envs, self.number_of_jobs),
            fill_value=0,
            dtype=bool
        )

        self.op_scheduled_flag = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.op_waiting_time = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.op_remain_work = np.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.op_available_mch_nums = (
                np.copy(self.compatible_op) / self.number_of_machines
        )

        self.pair_free_time = np.zeros(
            (
                self.pop_size,
                self.number_of_envs,
                self.number_of_jobs,
                self.number_of_machines
            )
        )

        self.remain_process_relation = np.copy(self.process_relation)

        self.delete_mask_fea_j = np.full(
            shape=(
                self.pop_size,
                self.number_of_envs,
                self.number_of_ops,
                self.op_fea_dim
            ),
            fill_value=0,
            dtype=bool
        )

        self.deleted_op_nodes = np.full(
            shape=(self.pop_size, self.number_of_envs, self.number_of_ops),
            fill_value=0,
            dtype=bool
        )

    def step(self, actions):
        chosen_job = actions // self.number_of_machines
        chosen_mch = actions % self.number_of_machines
        chosen_op = self.candidate[self.pop_idxs_step, self.env_idxs, chosen_job]

        if (self.reverse_process_relation[
            self.pop_idxs_step, self.env_idxs, chosen_op, chosen_mch
        ]).any():
            print(
                f"FJSP_Env.py Error from choosing action: "
                f"Op {chosen_op} can't be processed by Mch {chosen_mch}"
            )
            sys.exit()

        self.step_count += 1

        candidate_add_flag = (
                chosen_op != self.job_last_op_id[
            self.pop_idxs_step, self.env_idxs, chosen_job
        ]
        )

        self.candidate[
            self.pop_idxs_step, self.env_idxs, chosen_job
        ] += candidate_add_flag

        self.mask[
            self.pop_idxs_step, self.env_idxs, chosen_job
        ] = (1 - candidate_add_flag.int()).bool()

        chosen_op_st = torch.max(
            self.candidate_free_time[
                self.pop_idxs_step, self.env_idxs, chosen_job
            ],
            self.mch_free_time[
                self.pop_idxs_step, self.env_idxs, chosen_mch
            ]
        )

        self.op_ct[
            self.pop_idxs_step, self.env_idxs, chosen_op
        ] = chosen_op_st + self.op_pt[
            self.pop_idxs_step, self.env_idxs, chosen_op, chosen_mch
        ]

        self.candidate_free_time[
            self.pop_idxs_step, self.env_idxs, chosen_job
        ] = self.op_ct[
            self.pop_idxs_step, self.env_idxs, chosen_op
        ]

        self.mch_free_time[
            self.pop_idxs_step, self.env_idxs, chosen_mch
        ] = self.op_ct[
            self.pop_idxs_step, self.env_idxs, chosen_op
        ]

        true_chosen_op_st = torch.max(
            self.true_candidate_free_time[
                self.pop_idxs_step, self.env_idxs, chosen_job
            ],
            self.true_mch_free_time[
                self.pop_idxs_step, self.env_idxs, chosen_mch
            ]
        )

        self.true_op_ct[
            self.pop_idxs_step, self.env_idxs, chosen_op
        ] = true_chosen_op_st + self.true_op_pt[
            self.pop_idxs_step, self.env_idxs, chosen_op, chosen_mch
        ]

        self.true_candidate_free_time[
            self.pop_idxs_step, self.env_idxs, chosen_job
        ] = self.true_op_ct[
            self.pop_idxs_step, self.env_idxs, chosen_op
        ]

        self.true_mch_free_time[
            self.pop_idxs_step, self.env_idxs, chosen_mch
        ] = self.true_op_ct[
            self.pop_idxs_step, self.env_idxs, chosen_op
        ]

        self.current_makespan = torch.max(
            self.current_makespan,
            self.true_op_ct[
                self.pop_idxs_step, self.env_idxs, chosen_op
            ]
        )

        mask_temp = candidate_add_flag

        self.candidate_pt[
            mask_temp, chosen_job[mask_temp]
        ] = self.unmasked_op_pt[
            mask_temp, chosen_op[mask_temp] + 1
        ]

        self.candidate_process_relation[
            mask_temp, chosen_job[mask_temp]
        ] = self.reverse_process_relation[
            mask_temp, chosen_op[mask_temp] + 1
        ]

        self.candidate_process_relation[
            ~mask_temp, chosen_job[~mask_temp]
        ] = 1

        candidateFT_for_compare = self.candidate_free_time.unsqueeze(3)
        mchFT_for_compare = self.mch_free_time.unsqueeze(2)

        self.pair_free_time = torch.max(
            candidateFT_for_compare,
            mchFT_for_compare
        )

        schedule_matrix = self.pair_free_time.masked_fill(
            self.candidate_process_relation,
            float("inf")
        )

        self.next_schedule_time = torch.min(
            schedule_matrix.reshape(
                self.pop_size, self.number_of_envs, -1
            ),
            axis=2
        ).values

        self.remain_process_relation[
            self.pop_idxs_step, self.env_idxs, chosen_op
        ] = 0

        self.op_scheduled_flag[
            self.pop_idxs_step, self.env_idxs, chosen_op
        ] = 1

        self.deleted_op_nodes = torch.logical_and(
            self.op_ct <= self.next_schedule_time[:, :, None],
            self.op_scheduled_flag
        )

        self.delete_mask_fea_j = self.deleted_op_nodes[
                                 :, :, :, None
                                 ].repeat(1, 1, 1, self.op_fea_dim)

        self.update_op_mask()

        diff = self.op_ct[
                   self.pop_idxs_step, self.env_idxs, chosen_op
               ] - self.op_ct_lb[
                   self.pop_idxs_step, self.env_idxs, chosen_op
               ]

        mask1 = (
                (self.op_idx >= chosen_op[:, :, None]) &
                (
                        self.op_idx <
                        (
                                self.job_last_op_id[
                                    self.pop_idxs_step,
                                    self.env_idxs,
                                    chosen_job
                                ] + 1
                        )[:, :, None]
                )
        )

        self.op_ct_lb[mask1] += diff[:, :, None].repeat(
            1, 1, self.number_of_ops
        )[mask1]

        mask2 = (
                (
                        self.op_idx >=
                        (
                            self.job_first_op_id[
                                self.pop_idxs_step,
                                self.env_idxs,
                                chosen_job
                            ]
                        )[:, :, None]
                ) &
                (
                        self.op_idx <
                        (
                                self.job_last_op_id[
                                    self.pop_idxs_step,
                                    self.env_idxs,
                                    chosen_job
                                ] + 1
                        )[:, :, None]
                )
        )

        self.op_match_job_left_op_nums[mask2] -= 1

        self.op_match_job_remain_work[mask2] -= (
            self.op_mean_pt[
                self.pop_idxs_step,
                self.env_idxs,
                chosen_op
            ][:, :, None].repeat(1, 1, self.number_of_ops)[mask2]
        )

        self.op_waiting_time = torch.zeros(
            (self.pop_size, self.number_of_envs, self.number_of_ops)
        )

        self.op_waiting_time[
            self.pop_idxs, self.env_job_idx, self.candidate
        ] = (
                (1 - self.mask.int()).bool() *
                torch.maximum(
                    self.next_schedule_time.unsqueeze(2) -
                    self.candidate_free_time,
                    torch.tensor(0.0)
                )
                +
                self.mask *
                self.op_waiting_time[
                    self.pop_idxs,
                    self.env_job_idx,
                    self.candidate
                ]
        )

        self.op_remain_work = torch.maximum(
            self.op_ct - self.next_schedule_time.unsqueeze(2),
            torch.tensor(0.0)
        )

        self.construct_op_features()

        self.dynamic_pair_mask = self.candidate_process_relation.clone()

        self.unavailable_pairs = (
                self.pair_free_time >
                self.next_schedule_time[:, :, None, None]
        )

        self.dynamic_pair_mask = torch.logical_or(
            self.dynamic_pair_mask,
            self.unavailable_pairs
        )

        self.comp_idx = self.logic_operator(
            x=~self.dynamic_pair_mask
        )

        self.update_mch_mask()

        self.mch_current_available_jc_nums = torch.sum(
            ~self.dynamic_pair_mask,
            dim=2
        )

        self.mch_current_available_op_nums -= self.process_relation[
            self.pop_idxs_step,
            self.env_idxs,
            chosen_op
        ].int()

        mch_free_duration = (
                self.next_schedule_time.unsqueeze(2) -
                self.mch_free_time
        )

        mch_free_flag = mch_free_duration < 0

        self.mch_working_flag = mch_free_flag + 0

        self.mch_waiting_time = (
                (1 - mch_free_flag.int()) *
                mch_free_duration
        )

        self.mch_remain_work = torch.maximum(
            -mch_free_duration,
            torch.tensor(0.0)
        )

        self.construct_mch_features()
        self.construct_pair_features()

        reward = (
                self.max_endTime -
                torch.max(self.op_ct_lb, axis=2).values
        )

        self.max_endTime = torch.max(
            self.op_ct_lb, axis=2
        ).values

        self.state.update(
            self.fea_j,
            self.op_mask,
            self.fea_m,
            self.mch_mask,
            self.dynamic_pair_mask,
            self.comp_idx,
            self.candidate,
            self.fea_pairs
        )

        return self.state, reward, self.done()

    def done(self):
        """
            compute the done flag
        """
        return torch.ones(self.number_of_envs) * (self.step_count >= self.number_of_ops)

    def construct_op_features(self):
        self.fea_j = torch.stack((
            self.op_scheduled_flag,
            self.op_ct_lb,
            self.op_min_pt,
            self.pt_span,
            self.op_mean_pt,
            self.op_waiting_time,
            self.op_remain_work,
            self.op_match_job_left_op_nums,
            self.op_match_job_remain_work,
            self.op_available_mch_nums
        ), dim=3)

        if self.step_count != self.number_of_ops:
            self.norm_op_features()

    def norm_op_features(self):
        self.fea_j[self.delete_mask_fea_j] = 0

        num_delete_nodes = torch.count_nonzero(self.deleted_op_nodes, dim=2)
        num_delete_nodes = num_delete_nodes.unsqueeze(2)

        num_left_nodes = self.number_of_ops - num_delete_nodes

        mean_fea_j = torch.sum(self.fea_j, dim=2) / num_left_nodes

        temp = torch.where(
            self.delete_mask_fea_j,
            mean_fea_j[:, :, None, :],
            self.fea_j
        )

        var_fea_j = torch.var(temp, dim=2, unbiased=False)

        std_fea_j = torch.sqrt(
            var_fea_j * self.number_of_ops / num_left_nodes
        )

        self.fea_j = (
                             temp - mean_fea_j[:, :, None, :]
                     ) / (std_fea_j[:, :, None, :] + 1e-8)

    def construct_mch_features(self):
        self.fea_m = torch.stack((
            self.mch_current_available_jc_nums,
            self.mch_current_available_op_nums,
            self.mch_min_pt,
            self.mch_mean_pt,
            self.mch_waiting_time,
            self.mch_remain_work,
            self.mch_free_time,
            self.mch_working_flag
        ), dim=3)

        if self.step_count != self.number_of_ops:
            self.norm_machine_features()

    def norm_machine_features(self):
        self.fea_m[self.delete_mask_fea_m] = 0

        num_delete_mchs = torch.count_nonzero(
            self.delete_mask_fea_m[:, :, :, 0],
            dim=2
        )

        num_delete_mchs = num_delete_mchs.unsqueeze(-1)
        num_left_mchs = self.number_of_machines - num_delete_mchs

        mean_fea_m = torch.sum(self.fea_m, dim=2) / num_left_mchs

        temp = torch.where(
            self.delete_mask_fea_m,
            mean_fea_m[:, :, None, :],
            self.fea_m
        )

        var_fea_m = torch.var(temp, dim=2, unbiased=False)

        std_fea_m = torch.sqrt(
            var_fea_m * self.number_of_machines / num_left_mchs
        )

        self.fea_m = (
                             temp - mean_fea_m[:, :, None, :]
                     ) / (std_fea_m[:, :, None, :] + 1e-8)

    def construct_pair_features(self):
        remain_op_pt = self.op_pt.masked_fill(
            ~self.remain_process_relation,
            float("-inf")
        )

        chosen_op_max_pt = self.op_max_pt[
            self.pop_idxs,
            self.env_job_idx,
            self.candidate
        ].unsqueeze(-1)

        max_remain_op_pt = torch.max(
            torch.max(remain_op_pt, dim=2, keepdim=True).values,
            dim=3,
            keepdim=True
        ).values + 1e-8

        mch_max_remain_op_pt = torch.max(
            remain_op_pt,
            dim=2,
            keepdim=True
        ).values + 1e-8

        pair_max_pt = torch.max(
            torch.max(self.candidate_pt, dim=2, keepdim=True).values,
            dim=3,
            keepdim=True
        ).values + 1e-8

        mch_max_candidate_pt = torch.max(
            self.candidate_pt,
            dim=2,
            keepdim=True
        ).values + 1e-8

        pair_wait_time = self.op_waiting_time[
            self.pop_idxs,
            self.env_job_idx,
            self.candidate
        ]

        pair_wait_time = pair_wait_time.unsqueeze(-1) + \
                         self.mch_waiting_time.unsqueeze(2)

        chosen_job_remain_work = self.op_match_job_remain_work[
                                     self.pop_idxs,
                                     self.env_job_idx,
                                     self.candidate
                                 ].unsqueeze(-1) + 1e-8

        self.fea_pairs = torch.stack((
            self.candidate_pt,
            self.candidate_pt / chosen_op_max_pt,
            self.candidate_pt / mch_max_candidate_pt,
            self.candidate_pt / max_remain_op_pt,
            self.candidate_pt / mch_max_remain_op_pt,
            self.candidate_pt / pair_max_pt,
            self.candidate_pt / chosen_job_remain_work,
            pair_wait_time
        ), dim=-1)

    def update_mch_mask(self):
        self.mch_mask = torch.sum(
            self.logic_operator(self.remain_process_relation),
            dim=-1
        ).to(torch.bool)

        self.delete_mask_fea_m = ~(
            self.mch_mask.sum(dim=-1, keepdim=True).to(torch.bool)
        ).repeat(1, 1, 1, self.mch_fea_dim)

        self.mch_mask[self.multi_env_mch_diag] = 1

    def init_mch_mask(self):
        self.mch_mask = self.logic_operator_init(
            self.remain_process_relation
        ).sum(axis=-1).astype(bool)

        self.delete_mask_fea_m = np.tile(
            ~(
                np.sum(
                    self.mch_mask,
                    keepdims=True,
                    axis=-1
                ).astype(bool)
            ),
            (1, 1, 1, self.mch_fea_dim)
        )

        self.mch_mask[self.multi_env_mch_diag] = 1

    def init_op_mask(self):
        self.op_mask = np.full(
            shape=(
                self.pop_size,
                self.number_of_envs,
                self.number_of_ops,
                3
            ),
            fill_value=0,
            dtype=np.float32
        )

        self.op_mask[
            self.pop_idxs,
            self.env_job_idx,
            self.job_first_op_id,
            0
        ] = 1

        self.op_mask[
            self.pop_idxs,
            self.env_job_idx,
            self.job_last_op_id,
            2
        ] = 1

    def update_op_mask(self):
        object_mask = torch.zeros_like(self.op_mask)

        object_mask[:, :, :, 2] = self.deleted_op_nodes
        object_mask[:, :, 1:, 0] = self.deleted_op_nodes[:, :, :-1]

        self.op_mask = torch.logical_or(
            object_mask,
            self.op_mask
        ).float()

    def logic_operator(self, x, flagT=True):
        if flagT:
            x = x.permute(0, 1, 3, 2)

        d1 = x.unsqueeze(3)
        d2 = x.unsqueeze(2)

        return torch.logical_and(d1, d2).float()

    def construct_op_features_init(self):
        """
            construct operation raw features
        """

        self.fea_j = np.stack((self.op_scheduled_flag,
                               self.op_ct_lb,
                               self.op_min_pt,
                               self.pt_span,
                               self.op_mean_pt,
                               self.op_waiting_time,
                               self.op_remain_work,
                               self.op_match_job_left_op_nums,
                               self.op_match_job_remain_work,
                               self.op_available_mch_nums), axis=3)

        if self.step_count != self.number_of_ops:
            self.norm_op_features_init()

    def norm_op_features_init(self):
        """
            normalize operation raw features (across the second dimension)
        """
        self.fea_j[self.delete_mask_fea_j] = 0
        num_delete_nodes = np.count_nonzero(self.deleted_op_nodes, axis=2)
        num_delete_nodes = num_delete_nodes[:, :, np.newaxis]
        num_left_nodes = self.number_of_ops - num_delete_nodes
        mean_fea_j = np.sum(self.fea_j, axis=2) / num_left_nodes
        temp = np.where(self.delete_mask_fea_j, mean_fea_j[:, :, np.newaxis, :], self.fea_j)
        var_fea_j = np.var(temp, axis=2)  # 计算方差

        std_fea_j = np.sqrt(var_fea_j * self.number_of_ops / num_left_nodes)

        self.fea_j = (temp - mean_fea_j[:, :, np.newaxis, :]) / \
                     (std_fea_j[:, :, np.newaxis, :] + 1e-8)

    def construct_mch_features_init(self):
        """
            construct machine raw features
        """
        self.fea_m = np.stack((self.mch_current_available_jc_nums,
                               self.mch_current_available_op_nums,
                               self.mch_min_pt,
                               self.mch_mean_pt,
                               self.mch_waiting_time,
                               self.mch_remain_work,
                               self.mch_free_time,
                               self.mch_working_flag), axis=3)

        if self.step_count != self.number_of_ops:
            self.norm_machine_features_init()

    def norm_machine_features_init(self):
        """
            normalize machine raw features (across the second dimension)
        """
        self.fea_m[self.delete_mask_fea_m] = 0
        num_delete_mchs = np.count_nonzero(self.delete_mask_fea_m[:, :, :, 0], axis=2)
        num_delete_mchs = num_delete_mchs[:, :, np.newaxis]
        num_left_mchs = self.number_of_machines - num_delete_mchs
        mean_fea_m = np.sum(self.fea_m, axis=2) / num_left_mchs
        temp = np.where(self.delete_mask_fea_m,
                        mean_fea_m[:, :, np.newaxis, :], self.fea_m)
        var_fea_m = np.var(temp, axis=2)
        std_fea_m = np.sqrt(var_fea_m * self.number_of_machines / num_left_mchs)

        self.fea_m = (temp - mean_fea_m[:, :, np.newaxis, :]) / \
                     (std_fea_m[:, :, np.newaxis, :] + 1e-8)

    def construct_pair_features_init(self):
        """
            construct pair features
        """
        remain_op_pt = ma.array(self.op_pt, mask=~self.remain_process_relation)

        chosen_op_max_pt = np.expand_dims(self.op_max_pt[self.pop_idxs, self.env_job_idx, self.candidate], axis=-1)

        max_remain_op_pt = np.max(np.max(remain_op_pt, axis=2, keepdims=True), axis=3, keepdims=True) \
            .filled(0 + 1e-8)

        mch_max_remain_op_pt = np.max(remain_op_pt, axis=2, keepdims=True). \
            filled(0 + 1e-8)

        pair_max_pt = np.max(np.max(self.candidate_pt, axis=2, keepdims=True),
                             axis=3, keepdims=True) + 1e-8

        mch_max_candidate_pt = np.max(self.candidate_pt, axis=2, keepdims=True) + 1e-8

        pair_wait_time = self.op_waiting_time[self.pop_idxs, self.env_job_idx, self.candidate][:, :, :,
                         np.newaxis] + self.mch_waiting_time[:, :, np.newaxis, :]

        chosen_job_remain_work = np.expand_dims(self.op_match_job_remain_work
                                                [self.pop_idxs, self.env_job_idx, self.candidate],
                                                axis=-1) + 1e-8

        self.fea_pairs = np.stack((self.candidate_pt,
                                   self.candidate_pt / chosen_op_max_pt,
                                   self.candidate_pt / mch_max_candidate_pt,
                                   self.candidate_pt / max_remain_op_pt,
                                   self.candidate_pt / mch_max_remain_op_pt,
                                   self.candidate_pt / pair_max_pt,
                                   self.candidate_pt / chosen_job_remain_work,
                                   pair_wait_time), axis=-1)


    def logic_operator_init(self, x, flagT=True):

        if flagT:
            x = x.transpose(0, 1, 3, 2)
        d1 = np.expand_dims(x, 3)
        d2 = np.expand_dims(x, 2)

        return np.logical_and(d1, d2).astype(np.float32)
