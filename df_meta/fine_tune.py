# Copyright (c) 2026 Xiaomi Corporation and Shandong University
#
# This source code is licensed under the MIT License.
# See the LICENSE file in the project root for license information.

import time
import os
from common_utils import *
from params import configs
from tqdm import tqdm
from data_utils import pack_data_from_config
from model.META import META_initialize
from common_utils import setup_seed
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from fjsp_env_same_op_nums_master import FJSPEnvForSameOpNumsMaster
from copy import deepcopy
import Optimizer


torch.set_printoptions(profile='full')
os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id
import torch

device = torch.device(configs.device)
torch.set_default_tensor_type('torch.cuda.FloatTensor')
meta = META_initialize()
sigma = 0.04
pop_size = configs.pop_size

def test_greedy_strategy(data_set, model_path, seed):
    with torch.no_grad():
        setup_seed(seed)
        meta.policy_master.load_state_dict(torch.load(model_path, map_location='cuda'))
        master_weights_out = meta.policy_master.get_weights()
        n_j = data_set[0][0].shape[0]
        n_op, n_m = data_set[1][0].shape
        env_master = FJSPEnvForSameOpNumsMaster(n_j=n_j, n_m=n_m)
        env = FJSPEnvForSameOpNums(n_j, n_m, pop_size)

        span_array = []
        for i in tqdm(range(len(data_set[0])), file=sys.stdout, desc="progress", colour='blue'):
            meta.policy_master.set_weights(master_weights_out)
            state = env.set_initial_data([data_set[0][i]]*20, [data_set[1][i]]*20)
            adam = Optimizer.Adam(meta.policy_master, 0.05)
            span_list = []
            for tune in range(11):
                state = env.reset()
                master_weights = meta.policy_master.get_weights()
                noises = torch.randn(pop_size, len(master_weights))
                noises[len(noises) // 2:] = -1 * noises[: len(noises) // 2]
                noise_weights = master_weights + sigma * noises
                meta.policy.set_weights(noise_weights)
                ep_rewards_array = - deepcopy(env.init_quality)

                while True:
                    # state store
                    with torch.no_grad():
                        pi_envs = meta.policy(fea_j=state.fea_j_tensor,  # [sz_b, N, 8]
                                                                 op_mask=state.op_mask_tensor,  # [sz_b, N, N]
                                                                 candidate=state.candidate_tensor,  # [sz_b, J]
                                                                 fea_m=state.fea_m_tensor,  # [sz_b, M, 6]
                                                                 mch_mask=state.mch_mask_tensor,  # [sz_b, M, M]
                                                                 comp_idx=state.comp_idx_tensor,  # [sz_b, M, M, J]
                                                                 dynamic_pair_mask=state.dynamic_pair_mask_tensor,  # [sz_b, J, M]
                                                                 fea_pairs=state.fea_pairs_tensor)  # [sz_b, J, M]

                    action_envs, action_logprob_envs = sample_action(pi_envs)
                    state, reward, done = env.step(actions=action_envs)
                    ep_rewards_array += reward
                    if done.all():
                        break

                mean_vals = ep_rewards_array.mean(dim=0)
                std_vals = ep_rewards_array.std(dim=0) + 1e-10
                normalized_array = (ep_rewards_array - mean_vals) / std_vals
                weight_update = torch.matmul(noises.T, normalized_array)
                weight_update = weight_update.mean(dim=1)
                state_master = env_master.set_initial_data([data_set[0][i]], [data_set[1][i]])
                t1 = time.time()
                while True:

                    with torch.no_grad():
                        pi = meta.policy_master(fea_j=state_master.fea_j_tensor,  # [1, N, 8]
                                           op_mask=state_master.op_mask_tensor,  # [1, N, N]
                                           candidate=state_master.candidate_tensor,  # [1, J]
                                           fea_m=state_master.fea_m_tensor,  # [1, M, 6]
                                           mch_mask=state_master.mch_mask_tensor,  # [1, M, M]
                                           comp_idx=state_master.comp_idx_tensor,  # [1, M, M, J]
                                           dynamic_pair_mask=state_master.dynamic_pair_mask_tensor,
                                           fea_pairs=state_master.fea_pairs_tensor)  # [1, J, M]

                    action = greedy_select_action(pi)
                    state_master, reward, done = env_master.step(actions=action.cpu().numpy())
                    if done:
                        break

                adam.update(weight_update)
                span_list.append(env_master.current_makespan[0])
            span_array.append(span_list)
        tensor = torch.tensor(span_array)
        first_column = tensor[:, 0]
        mean_first_column = torch.mean(first_column.float())
        row_mins = torch.min(tensor, dim=1).values
        minspan = torch.mean(row_mins.float())
        print('Before fine-tuning: ', mean_first_column)
        print('After fine-tuning: ', minspan)



def test_sampling_strategy(data_set, model_path, sample_times, seed):
    from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
    test_result_list = []
    with torch.no_grad():
        setup_seed(seed)
        meta.policy_master.load_state_dict(torch.load(model_path, map_location='cuda'))
        master_weights_out = meta.policy_master.get_weights()
        n_j = data_set[0][0].shape[0]
        n_op, n_m = data_set[1][0].shape
        env_master = FJSPEnvForSameOpNumsMaster(n_j=n_j, n_m=n_m)
        env = FJSPEnvForSameOpNums(n_j, n_m, pop_size)

        span_array = []
        for i in tqdm(range(len(data_set[0])), file=sys.stdout, desc="progress", colour='blue'):
            meta.policy_master.set_weights(master_weights_out)
            state = env.set_initial_data([data_set[0][i]]*100, [data_set[1][i]]*100)
            adam = Optimizer.Adam(meta.policy_master, 0.05)
            JobLength_dataset = np.tile(np.expand_dims(data_set[0][i], axis=0), (sample_times, 1))
            OpPT_dataset = np.tile(np.expand_dims(data_set[1][i], axis=0), (sample_times, 1, 1))
            span_list = []
            for tune in range(11):

                state = env.reset()
                master_weights = meta.policy_master.get_weights()
                noises = torch.randn(pop_size, len(master_weights))
                noises[len(noises) // 2:] = -1 * noises[: len(noises) // 2]
                noise_weights = master_weights + sigma * noises
                meta.policy.set_weights(noise_weights)

                ep_rewards_array = - deepcopy(env.init_quality)

                while True:
                    # state store
                    with torch.no_grad():
                        pi_envs = meta.policy(fea_j=state.fea_j_tensor,  # [sz_b, N, 8]
                                                                 op_mask=state.op_mask_tensor,  # [sz_b, N, N]
                                                                 candidate=state.candidate_tensor,  # [sz_b, J]
                                                                 fea_m=state.fea_m_tensor,  # [sz_b, M, 6]
                                                                 mch_mask=state.mch_mask_tensor,  # [sz_b, M, M]
                                                                 comp_idx=state.comp_idx_tensor,  # [sz_b, M, M, J]
                                                                 dynamic_pair_mask=state.dynamic_pair_mask_tensor,  # [sz_b, J, M]
                                                                 fea_pairs=state.fea_pairs_tensor)  # [sz_b, J, M]


                    action_envs, action_logprob_envs = sample_action(pi_envs)

                    state, reward, done = env.step(actions=action_envs)
                    ep_rewards_array += reward


                    if done.all():
                        max_values, _ = torch.max(ep_rewards_array, dim=1)
                        ep_rewards_array = max_values.unsqueeze(1)
                        break

                mean_vals = ep_rewards_array.mean(dim=0)
                std_vals = ep_rewards_array.std(dim=0) + 1e-10
                normalized_array = (ep_rewards_array - mean_vals) / std_vals
                weight_update = torch.matmul(noises.T, normalized_array)
                weight_update = weight_update.mean(dim=1)
                state_master = env_master.set_initial_data(JobLength_dataset, OpPT_dataset)

                while True:

                    with torch.no_grad():
                        pi = meta.policy_master(fea_j=state_master.fea_j_tensor,  # [1, N, 8]
                                           op_mask=state_master.op_mask_tensor,  # [1, N, N]
                                           candidate=state_master.candidate_tensor,  # [1, J]
                                           fea_m=state_master.fea_m_tensor,  # [1, M, 6]
                                           mch_mask=state_master.mch_mask_tensor,  # [1, M, M]
                                           comp_idx=state_master.comp_idx_tensor,  # [1, M, M, J]
                                           dynamic_pair_mask=state_master.dynamic_pair_mask_tensor,
                                           fea_pairs=state_master.fea_pairs_tensor)  # [1, J, M]

                    action_envs, _ = sample_action(pi)
                    state_master, _, done = env_master.step(action_envs.cpu().numpy())
                    if done.all():
                        break

                best_makespan = np.min(env_master.current_makespan)
                adam.update(weight_update)
                span_list.append(best_makespan)
                print(best_makespan)
            span_array.append(span_list)
        tensor = torch.tensor(span_array)
        first_column = tensor[:, 0]
        mean_first_column = torch.mean(first_column.float())
        row_mins = torch.min(tensor, dim=1).values
        minspan = torch.mean(row_mins.float())
        print('Before fine-tuning: ', mean_first_column)
        print('After fine-tuning: ', minspan)













def main(config):
    setup_seed(config.seed_test)
    test_model = []
    for model_name in config.test_model:
        test_model.append((f'./trained_network/{config.model_source}/{model_name}.pth', model_name))
    # collect the test data
    test_data = pack_data_from_config(config.data_source, config.test_data)
    if config.test_mode:
        model_prefix = "DANIELS"
    else:
        model_prefix = "DANIELG"
    for data in test_data:
        print("-" * 25 + "Test Learned Model" + "-" * 25)
        print(f"test data name: {data[1]}")
        print(f"test mode: {model_prefix}")
        for model in test_model:
            print(f"Model name : {model[1]}")
            print(f"data name: ./data/{config.data_source}/{data[1]}")
            if not config.test_mode:
                print("Test mode: Greedy")
                test_greedy_strategy(data[0], model[0], config.seed_test)
            else:
                # Sample mode, test once.
                print("Test mode: Sample")
                test_sampling_strategy(data[0], model[0], config.sample_times, config.seed_test)




if __name__ == '__main__':
    main(configs)

