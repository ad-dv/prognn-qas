#!/usr/bin/env python
# -*- coding: utf-8 -*-
from collections import deque

import torch
import torch.nn.functional as F

from model.pnn import PNN

from common.qenv import create_env

import pickle
import time

from pnn.src.common.utils import seed_everything

def test(pid, opt, current, gmodel):
    start_time = time.time()

    seed_everything(opt.seed + pid)
    # writer = SummaryWriter(opt.log_path)
    allenvs = create_env(opt)
    lmodel = PNN(opt, allenvs)

    # turn to eval mode
    lmodel.eval()

    def pad_state(s):
        s = torch.Tensor(s)
        if s.shape[0] < lmodel.shared_input_dim:
            pad = torch.zeros(lmodel.shared_input_dim - s.shape[0])
            s = torch.cat([s, pad])
        return s

    model_info = {}

    for cid, env in enumerate(allenvs):

        while current.value < cid:
            time.sleep(1)
        lmodel.current = cid

        env._mean = None
        env._std = None
        obs, gatesInfo = env.reset(seed=opt.seed + pid)
        state = pad_state(obs)
        done, truncated, aborted = True, False, False
        lstep, gstep, episode, reward_sum, weighted = 0,0, 0, 0, 0
        actions = deque(maxlen=opt.max_actions)
        col_info = {}

        while current.value <= cid:
            gstep += 1
            lstep += 1
            if done or truncated or aborted:
                lmodel.load_state_dict(gmodel.state_dict())

            with torch.no_grad():
                _, logits = lmodel(state.unsqueeze(0))
            mask = torch.tensor(env.legal_action_mask(), dtype=torch.bool)
            logits = logits.masked_fill(~mask, -1e8)
            prob = F.softmax(logits, dim=-1)
            action = prob.max(1, keepdim=True)[1].numpy()
            aborted = False

            state, reward, done, truncated, info = env.step(action[0, 0])
            state = pad_state(state)
            reward_sum += reward

            actions.append(action[0, 0])
            if actions.count(actions[0]) == actions.maxlen:
                aborted = True

            # if opt.render:
            #     env.render()

            if done or truncated or aborted:
                manhattan = 0
                for pair in gatesInfo['Interaction gates ahead']:
                    if pair[0] % 2 != pair[1] % 2:
                        manhattan += 1
                    pair[0] /= 2
                    pair[1] /= 2
                    manhattan += abs(pair[0] - pair[1]) - 1

                wasdone = 0
                if done:
                    wasdone = 1
                col_info[gstep] = {'rewards': reward_sum, "num_swaps": info["Number of swaps inserted"],
                                   'time': time.time() - start_time, 'manhattanDist': manhattan, "complete": wasdone}

                episode += 1
                weighted = opt.discount * weighted + \
                           (1 - opt.discount) * reward_sum
                # only when this episode is done we can collect rewards
                # writer.add_scalar(f"Eval Column {cid}/Reward", reward_sum,
                #                   gstep)
                progress_data = f"step: {lstep}, episode: {episode}, reward: {reward_sum:5.1f}, weighted: {weighted:5.1f}"
                #iterator.set_postfix_str(progress_data)

                lstep, reward_sum = 0, 0
                actions.clear()
                obs, gatesInfo = env.reset()
                state = pad_state(obs)

                # time to move on
                # freeze parameters on global model
                #if weighted > get_threshold(env.unwrapped.spec.id):
                #    gmodel.freeze()
                #    break

        torch.save(lmodel.state_dict(), opt.save_path / "pnn")

        model_info[cid] = col_info

        # freeze local model
        lmodel.freeze()

    total_time = time.time() - start_time
    print(f"Testing took {total_time / 60:.1f} minutes")

    filename = (f"TRIAL_{opt.ncolumns}cols_{opt.envs}q_seed{opt.seed}_pid{pid}.pkl")
    with open(opt.info_path / filename, 'wb') as f:
       pickle.dump(model_info, f)

    print("Evaluation process terminated")
