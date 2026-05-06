# Copyright (c) 2026 Xiaomi Corporation and Shandong University
#
# This source code is licensed under the MIT License.
# See the LICENSE file in the project root for license information.

from data_utils import pack_data_from_config
from common_utils import *
from params import configs
from tqdm import tqdm
from common_utils import strToSuffix, setup_seed
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from copy import deepcopy
import os
import time
import sys
from model.EAS import EAS_initialize
from model.EAS import Memory
import torch
os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id
torch.set_printoptions(threshold=float('inf'))
device = torch.device(configs.device)

simple_time = 20
bench_time = simple_time + 1


def test_greedy_strategy(data_set, model_path, seed):
    setup_seed(seed)
    n_j = data_set[0][0].shape[0]
    n_op, n_m = data_set[1][0].shape
    env = FJSPEnvForSameOpNums(n_j=n_j, n_m=n_m)
    memory = Memory(gamma=configs.gamma, gae_lambda=configs.gae_lambda)
    array = []
    for i in tqdm(range(len(data_set[0])), file=sys.stdout, desc="progress", colour='blue'):
        state = env.set_initial_data([data_set[0][i]], [data_set[1][i]])
        eas = EAS_initialize(state)
        eas.policy.load_state_dict(torch.load(model_path, map_location='cuda'))
        result_list = []
        eas.policy.requires_grad_(False)
        eas.policy.fea_j_static.requires_grad_(True)
        eas.policy.fea_m_static.requires_grad_(True)
        eas.policy.fea_pairs_static.requires_grad_(True)
        optimizer = torch.optim.Adam([eas.policy.fea_j_static, eas.policy.fea_m_static, eas.policy.fea_pairs_static],
                                     lr=0.0041)
        for tune in range(11):

            state = env.set_initial_data([data_set[0][i]], [data_set[1][i]])

            while True:

                with torch.no_grad():
                    pi, _ = eas.policy(fea_j=state.fea_j_tensor,  # [1, N, 8]
                                       op_mask=state.op_mask_tensor,  # [1, N, N]
                                       candidate=state.candidate_tensor,  # [1, J]
                                       fea_m=state.fea_m_tensor,  # [1, M, 6]
                                       mch_mask=state.mch_mask_tensor,  # [1, M, M]
                                       comp_idx=state.comp_idx_tensor,  # [1, M, M, J]
                                       dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                       fea_pairs=state.fea_pairs_tensor)  # [1, J, M]

                action = greedy_select_action(pi)
                state, reward, done = env.step(actions=action.cpu().numpy())
                if done:
                    break

            result_list.append(env.current_makespan[0])
            print(env.current_makespan[0])

            state = env.set_initial_data([data_set[0][i]] * bench_time, [data_set[1][i]] * bench_time)
            ep_rewards = - deepcopy(env.init_quality)
            step = 0
            while True:


                memory.push(state)


                pi_envs, vals_envs = eas.policy(fea_j=state.fea_j_tensor,  # [sz_b, N, 8]
                                                         op_mask=state.op_mask_tensor,  # [sz_b, N, N]
                                                         candidate=state.candidate_tensor,  # [sz_b, J]
                                                         fea_m=state.fea_m_tensor,  # [sz_b, M, 6]
                                                         mch_mask=state.mch_mask_tensor,  # [sz_b, M, M]
                                                         comp_idx=state.comp_idx_tensor,  # [sz_b, M, M, J]
                                                         dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                                         # [sz_b, J, M]
                                                         fea_pairs=state.fea_pairs_tensor)  # [sz_b, J, M]

                action_envs, action_logprob_envs = sample_action(pi_envs)
                if tune > 0:
                    action_envs = action_envs.clone()
                    action_logprob_envs = action_logprob_envs.clone()
                    action_envs[-1] = incumbent_solutions[step]
                    action_logprob_envs[-1] = torch.log(pi_envs[-1][incumbent_solutions[step]])
                # state transition
                state, reward, done = env.step(actions=action_envs.cpu().numpy())
                ep_rewards += reward
                reward = torch.from_numpy(reward).to(device)

                memory.done_seq.append(torch.from_numpy(done).to(device))
                memory.reward_seq.append(reward)
                memory.action_seq.append(action_envs)
                memory.log_probs.append(action_logprob_envs)
                memory.val_seq.append(vals_envs.squeeze(1))
                step = step + 1

                if done.all():
                    break
            action_seq = torch.stack(memory.action_seq)
            max_index = torch.argmax(torch.tensor(ep_rewards))
            incumbent_solutions = action_seq[:, max_index]
            group_reward = torch.tensor(ep_rewards)[ :simple_time].to(device)
            group_advantage = group_reward - group_reward.mean()
            log_probs = torch.stack(memory.log_probs)
            group_log_prob = log_probs.sum(dim=0)
            group_loss = -group_advantage * group_log_prob[ :simple_time]

            loss_1 = group_loss.mean()
            loss_2 = -group_log_prob[simple_time].mean()
            loss = loss_1 + loss_2 * 0.013

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            memory.clear_memory()

        print(result_list)
        array.append(result_list)
        print(min(result_list))

    tensor_data = torch.tensor(array, dtype=torch.float)
    print(tensor_data)
    print('Before fine-tuning: ', tensor_data[:,0].mean())
    print('After fine-tuning: ', torch.min(tensor_data, dim=1).values.mean())


def test_sampling_strategy(data_set, model_path, sample_times, seed):
    setup_seed(seed)
    n_j = data_set[0][0].shape[0]
    n_op, n_m = data_set[1][0].shape
    env_vali = FJSPEnvForSameOpNums(n_j=n_j, n_m=n_m)
    env = FJSPEnvForSameOpNums(n_j=n_j, n_m=n_m)
    memory = Memory(gamma=configs.gamma, gae_lambda=configs.gae_lambda)
    array = []
    for i in tqdm(range(len(data_set[0])), file=sys.stdout, desc="progress", colour='blue'):

        state = env.set_initial_data([data_set[0][i]], [data_set[1][i]])
        eas = EAS_initialize(state)
        eas.policy.load_state_dict(torch.load(model_path, map_location='cuda'))
        result_list = []
        eas.policy.requires_grad_(False)
        eas.policy.fea_j_static.requires_grad_(True)
        eas.policy.fea_m_static.requires_grad_(True)
        eas.policy.fea_pairs_static.requires_grad_(True)
        optimizer = torch.optim.Adam([eas.policy.fea_j_static, eas.policy.fea_m_static, eas.policy.fea_pairs_static],
                                     lr=0.0041)
        for tune in range(11):
            JobLength_dataset = np.tile(np.expand_dims(data_set[0][i], axis=0), (sample_times, 1))
            OpPT_dataset = np.tile(np.expand_dims(data_set[1][i], axis=0), (sample_times, 1, 1))
            state_vali = env_vali.set_initial_data(JobLength_dataset, OpPT_dataset)
            while True:
                with torch.no_grad():
                    pi, _ = eas.policy(fea_j=state_vali.fea_j_tensor,  # [1, N, 8]
                                       op_mask=state_vali.op_mask_tensor,  # [1, N, N]
                                       candidate=state_vali.candidate_tensor,  # [1, J]
                                       fea_m=state_vali.fea_m_tensor,  # [1, M, 6]
                                       mch_mask=state_vali.mch_mask_tensor,  # [1, M, M]
                                       comp_idx=state_vali.comp_idx_tensor,  # [1, M, M, J]
                                       dynamic_pair_mask=state_vali.dynamic_pair_mask_tensor,
                                       fea_pairs=state_vali.fea_pairs_tensor)  # [1, J, M]

                action_envs, _ = sample_action(pi)
                state_vali, _, done = env_vali.step(action_envs.cpu().numpy())
                if done.all():
                    break

            best_makespan = np.min(env_vali.current_makespan)
            result_list.append(best_makespan)
            print(best_makespan)

            state = env.set_initial_data([data_set[0][i]] * bench_time, [data_set[1][i]] * bench_time)

            ep_rewards = - deepcopy(env.init_quality)
            step = 0
            while True:


                memory.push(state)


                pi_envs, vals_envs = eas.policy(fea_j=state.fea_j_tensor,  # [sz_b, N, 8]
                                                op_mask=state.op_mask_tensor,  # [sz_b, N, N]
                                                candidate=state.candidate_tensor,  # [sz_b, J]
                                                fea_m=state.fea_m_tensor,  # [sz_b, M, 6]
                                                mch_mask=state.mch_mask_tensor,  # [sz_b, M, M]
                                                comp_idx=state.comp_idx_tensor,  # [sz_b, M, M, J]
                                                dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                                # [sz_b, J, M]
                                                fea_pairs=state.fea_pairs_tensor)  # [sz_b, J, M]


                action_envs, action_logprob_envs = sample_action(pi_envs)
                if tune > 0:
                    action_envs = action_envs.clone()
                    action_logprob_envs = action_logprob_envs.clone()
                    action_envs[-1] = incumbent_solutions[step]
                    action_logprob_envs[-1] = torch.log(pi_envs[-1][incumbent_solutions[step]])

                state, reward, done = env.step(actions=action_envs.cpu().numpy())
                ep_rewards += reward
                reward = torch.from_numpy(reward).to(device)


                memory.done_seq.append(torch.from_numpy(done).to(device))
                memory.reward_seq.append(reward)
                memory.action_seq.append(action_envs)
                memory.log_probs.append(action_logprob_envs)
                memory.val_seq.append(vals_envs.squeeze(1))
                step = step + 1

                if done.all():
                    break
            action_seq = torch.stack(memory.action_seq)
            max_index = torch.argmax(torch.tensor(ep_rewards))
            incumbent_solutions = action_seq[:, max_index]
            group_reward = torch.tensor(ep_rewards)[:simple_time].to(device)
            group_advantage = group_reward - group_reward.mean()
            log_probs = torch.stack(memory.log_probs)
            group_log_prob = log_probs.sum(dim=0)
            group_loss = -group_advantage * group_log_prob[:simple_time]

            loss_1 = group_loss.mean()
            loss_2 = -group_log_prob[simple_time].mean()
            loss = loss_1 + loss_2 * 0.013

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            memory.clear_memory()



        print(result_list)
        array.append(result_list)
        print(min(result_list))

    tensor_data = torch.tensor(array, dtype=torch.float)
    print(tensor_data)
    print('Before fine-tuning: ', tensor_data[:,0].mean())
    print('After fine-tuning: ', torch.min(tensor_data, dim=1).values.mean())



def main(config):
    setup_seed(config.seed_test)
    test_model = []
    for model_name in config.test_model:
        test_model.append((f'./trained_network/{config.model_source}/{model_name}.pth', model_name))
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
                print("Test mode: Sample")
                test_sampling_strategy(data[0], model[0], config.sample_times, config.seed_test)




if __name__ == '__main__':
    main(configs)
