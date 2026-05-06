# Copyright (c) 2026 Xiaomi Corporation and Shandong University
#
# This source code is licensed under the MIT License.
# See the LICENSE file in the project root for license information.

from common_utils import *
from params import configs
from tqdm import tqdm
from data_utils import load_data_from_files, CaseGenerator, SD2_instance_generator
from common_utils import strToSuffix, setup_seed
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from fjsp_env_same_op_nums_master import FJSPEnvForSameOpNumsMaster
from fjsp_env_various_op_nums import FJSPEnvForVariousOpNums
from copy import deepcopy
import os
import random
import time
import sys
from model.META import META_initialize
import torch
import Optimizer
import numpy as np
str_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id
device = torch.device(configs.device)


class Trainer:
    def __init__(self, config):

        self.n_j = config.n_j
        self.n_m = config.n_m
        self.low = config.low
        self.high = config.high
        self.op_per_job_min = int(0.8 * self.n_m)
        self.op_per_job_max = int(1.2 * self.n_m)
        self.data_source = config.data_source  # SD2
        self.config = config
        self.max_updates = config.max_updates
        self.reset_env_timestep = config.reset_env_timestep
        self.validate_timestep = config.validate_timestep
        self.num_envs = config.num_envs
        self.pop_size = config.pop_size
        self.sigma = config.sigma

        if not os.path.exists(f'./trained_network/{self.data_source}'):
            os.makedirs(f'./trained_network/{self.data_source}')

        if device.type == 'cuda':
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else:
            torch.set_default_tensor_type('torch.FloatTensor')

        if self.data_source == 'SD1':
            self.data_name = f'{self.n_j}x{self.n_m}'
        elif self.data_source == 'SD2':
            self.data_name = f'{self.n_j}x{self.n_m}{strToSuffix(config.data_suffix)}'

        self.vali_data_path = f'./data/data_train_vali/{self.data_source}/{self.data_name}'
        self.test_data_path = f'./data/{self.data_source}/{self.data_name}'
        self.model_name = f'{self.data_name}'

        # seed
        self.seed_train = config.seed_train
        self.seed_test = config.seed_test
        setup_seed(self.seed_train)

        self.env = FJSPEnvForSameOpNums(self.n_j, self.n_m, self.pop_size)
        self.env_master = FJSPEnvForSameOpNumsMaster(self.n_j, self.n_m)
        self.test_data = load_data_from_files(self.test_data_path)
        # validation data set
        self.vali_data = load_data_from_files(self.vali_data_path)

        if self.data_source == 'SD1':
            self.vali_env = FJSPEnvForVariousOpNums(self.n_j, self.n_m)
        elif self.data_source == 'SD2':
            self.vali_env = FJSPEnvForSameOpNumsMaster(self.n_j, self.n_m)

        self.vali_env.set_initial_data(self.vali_data[0], self.vali_data[1])
        self.meta = META_initialize()
        self.adam = Optimizer.Adam(self.meta.policy_master, 0.05)
        self.train_mode = config.train_mode
        self.sample_times = config.sample_times

    def train(self):
        """
            train the model following the config
        """
        setup_seed(self.seed_train)
        self.record = float('inf')

        # print the setting
        print("-" * 25 + "Training Setting" + "-" * 25)
        print(f"source : {self.data_source}")
        print(f"model name :{self.model_name}")
        print(f"vali data :{self.vali_data_path}")
        print(f"Whether to sample :{self.train_mode}")
        print("\n")

        with torch.no_grad():

            for i_update in tqdm(range(self.max_updates), file=sys.stdout, desc="progress", colour='blue'):
                ep_st = time.time()
                master_weights = self.meta.policy_master.get_weights()

                # resampling the training data
                if i_update % self.reset_env_timestep == 0:
                    dataset_job_length, dataset_op_pt = self.sample_training_instances()

                weight_update_list = []
                for inst in range(len(dataset_job_length)):
                    self.meta.policy_master_in.set_weights(master_weights)
                    self.adam_in = Optimizer.Adam(self.meta.policy_master_in, 0.05)
                    if self.train_mode:
                        state = self.env.set_initial_data([dataset_job_length[inst]]*self.sample_times, [dataset_op_pt[inst]]*self.sample_times)
                    else:
                        state = self.env.set_initial_data([dataset_job_length[inst]] * 20, [dataset_op_pt[inst]] * 20)
                    for tune in range(3):
                        master_weights_in = self.meta.policy_master_in.get_weights()
                        noises = torch.randn(self.pop_size, len(master_weights_in))
                        noises[len(noises) // 2:] = -1 * noises[: len(noises) // 2]
                        noise_weights = master_weights_in + self.sigma * noises
                        self.meta.policy.set_weights(noise_weights)
                        state = self.env.reset()
                        ep_rewards_array = - deepcopy(self.env.init_quality)

                        while True:
                            # state store
                            with torch.no_grad():
                                pi_envs = self.meta.policy(fea_j=state.fea_j_tensor,
                                                                         op_mask=state.op_mask_tensor,
                                                                         candidate=state.candidate_tensor,
                                                                         fea_m=state.fea_m_tensor,
                                                                         mch_mask=state.mch_mask_tensor,
                                                                         comp_idx=state.comp_idx_tensor,
                                                                         dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                                                         fea_pairs=state.fea_pairs_tensor)

                            # sample the action
                            action_envs, action_logprob_envs = sample_action(pi_envs)
                            # state transition
                            state, reward, done = self.env.step(actions=action_envs)
                            ep_rewards_array += reward

                            if done.all():
                                if self.train_mode:
                                    max_values, _ = torch.max(ep_rewards_array, dim=1)
                                    ep_rewards_array = max_values.unsqueeze(1)
                                break
                        mean_vals = ep_rewards_array.mean(dim=0)
                        std_vals = ep_rewards_array.std(dim=0)
                        normalized_array = (ep_rewards_array - mean_vals) / std_vals
                        weight_update = torch.matmul(noises.T, normalized_array)
                        weight_update = weight_update.mean(dim=1)
                        self.adam_in.update(weight_update)
                    weight_update_list.append(weight_update)
                weight_update_array = torch.stack(weight_update_list, dim=1)
                weight_update = weight_update_array.mean(dim=1)
                self.adam.update(weight_update)

                # validate the trained model
                if (i_update + 1) % self.validate_timestep == 0:
                    if self.train_mode:
                        if self.data_source == "SD1":
                            vali_result = sum(self.validate_envs_with_same_op_nums()) / len(
                                self.validate_envs_with_same_op_nums())
                        else:
                            vali_result = sum(self.validate_envs_with_same_op_nums()) / len(
                                self.validate_envs_with_same_op_nums())
                    else:
                        if self.data_source == "SD1":
                            vali_result = self.validate_envs_with_various_op_nums().mean()
                        else:
                            vali_result = self.validate_envs_with_same_op_nums().mean()


                    if vali_result < self.record:
                        self.save_model()
                        self.record = vali_result

                    tqdm.write(f'The validation quality is: {vali_result} (best : {self.record})')


    def sample_training_instances(self):
        """
            sample training instances following the config, 
            the sampling process of SD1 data is imported from "songwenas12/fjsp-drl" 
        :return: new training instances
        """
        prepare_JobLength = [random.randint(self.op_per_job_min, self.op_per_job_max) for _ in range(self.n_j)]
        dataset_JobLength = []
        dataset_OpPT = []
        for i in range(self.num_envs):
            if self.data_source == 'SD1':
                case = CaseGenerator(self.n_j, self.n_m, self.op_per_job_min, self.op_per_job_max,
                                     nums_ope=prepare_JobLength, path='./test', flag_doc=False)
                JobLength, OpPT, _ = case.get_case(i)

            else:
                JobLength, OpPT, _ = SD2_instance_generator(config=self.config)
            dataset_JobLength.append(JobLength)
            dataset_OpPT.append(OpPT)

        return dataset_JobLength, dataset_OpPT

    def validate_envs_with_same_op_nums(self):
        if self.train_mode:
            best_makespan_list = []
            for vali_inst in range(20):
                state = self.vali_env.set_initial_data([self.vali_data[0][vali_inst]] * self.sample_times,
                                                       [self.vali_data[1][vali_inst]] * self.sample_times)
                while True:

                    with torch.no_grad():
                        pi = self.meta.policy_master(fea_j=state.fea_j_tensor,  # [sz_b, N, 8]
                                                    op_mask=state.op_mask_tensor,
                                                    candidate=state.candidate_tensor,  # [sz_b, J]
                                                    fea_m=state.fea_m_tensor,  # [sz_b, M, 6]
                                                    mch_mask=state.mch_mask_tensor,  # [sz_b, M, M]
                                                    comp_idx=state.comp_idx_tensor,  # [sz_b, M, M, J]
                                                    dynamic_pair_mask=state.dynamic_pair_mask_tensor,  # [sz_b, J, M]
                                                    fea_pairs=state.fea_pairs_tensor)  # [sz_b, J, M]

                    action, _ = sample_action(pi)
                    state, _, done = self.vali_env.step(action.cpu().numpy())

                    if done.all():
                        break
                best_makespan = np.min(self.vali_env.current_makespan)
                best_makespan_list.append(best_makespan)

            return best_makespan_list
        else:
            state = self.vali_env.reset()

            while True:

                with torch.no_grad():
                    pi = self.meta.policy_master(fea_j=state.fea_j_tensor,
                                                op_mask=state.op_mask_tensor,
                                                candidate=state.candidate_tensor,
                                                fea_m=state.fea_m_tensor,
                                                mch_mask=state.mch_mask_tensor,
                                                comp_idx=state.comp_idx_tensor,
                                                dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                                fea_pairs=state.fea_pairs_tensor)

                action = greedy_select_action(pi)
                state, _, done = self.vali_env.step(action.cpu().numpy())

                if done.all():
                    break

            return self.vali_env.current_makespan

    def validate_envs_with_various_op_nums(self):
        """
            validate the policy using the greedy strategy
            where the validation instances have various number of operations
        :return: the makespan of the validation set
        """
        state = self.vali_env.reset()

        while True:

            with torch.no_grad():
                batch_idx = ~torch.from_numpy(self.vali_env.done_flag)
                pi = self.meta.policy_master(fea_j=state.fea_j_tensor[batch_idx],
                                        op_mask=state.op_mask_tensor[batch_idx],
                                        candidate=state.candidate_tensor[batch_idx],
                                        fea_m=state.fea_m_tensor[batch_idx],
                                        mch_mask=state.mch_mask_tensor[batch_idx],
                                        comp_idx=state.comp_idx_tensor[batch_idx],
                                        dynamic_pair_mask=state.dynamic_pair_mask_tensor[batch_idx],
                                        fea_pairs=state.fea_pairs_tensor[batch_idx])

            action = greedy_select_action(pi)
            state, _, done = self.vali_env.step(action.cpu().numpy())

            if done.all():
                break

        return self.vali_env.current_makespan
    def save_model(self):
        """
            save the model
        """
        if self.train_mode:
            torch.save(self.meta.policy_master.state_dict(), f'./trained_network/{self.data_source}'
                                                             f'/{self.model_name}_metas.pth')
        else:
            torch.save(self.meta.policy_master.state_dict(), f'./trained_network/{self.data_source}'
                                                             f'/{self.model_name}_metag.pth')

    def load_model(self):
        """
            load the trained model
        """
        model_path = f'./trained_network/{self.data_source}/{self.model_name}.pth'
        self.meta.policy.load_state_dict(torch.load(model_path, map_location='cuda'))


def main():
    trainer = Trainer(configs)
    trainer.train()


if __name__ == '__main__':
    main()
