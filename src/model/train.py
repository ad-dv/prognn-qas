#!/usr/bin/env python
# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm, auto

from model.pnn import PNN

from common.qenv import create_env

import pickle
import time

from pnn.src.common.utils import seed_everything


def train(pid, opt, current, barrier, gmodel, optimizer):
    start_time = time.time()

    seed_everything(opt.seed + pid)
    # writer = SummaryWriter(opt.log_path)
    allenvs = create_env(opt)
    lmodel = PNN(opt, allenvs)
    model_info = {}

    # turn to train mode
    lmodel.train()

    def pad_state(s):
        s = torch.Tensor(s)
        if s.shape[0] < lmodel.shared_input_dim:
            pad = torch.zeros(lmodel.shared_input_dim - s.shape[0])
            s = torch.cat([s, pad])
        return s

    for cid, env in enumerate(allenvs):
        lmodel.current = cid
        gmodel.current = cid
        env._mean = None
        env._std = None
        obs, gatesInfo = env.reset(seed=opt.seed + pid)
        # get state
        state = pad_state(obs)

        iterator = tqdm(range(int(opt.ngsteps[cid]// opt.nlsteps[cid])),
                        unit='step', disable=pid != 0)

        lstep, done = 0, True
        col_info = {}
        # number of total steps locally
        for gstep in iterator:
            # 1. local model resets to global network
            lmodel.load_state_dict(gmodel.state_dict())

            log_probs, values, rewards, entropies = [], [], [], []
            done = False

            episode_nswaps = 0
            episode_reward = 0
            # interacting for n local steps
            for lstep in range(opt.nlsteps[cid]):
                # unsqueeze is needed since image is 3d but conv needs 4d input
                # (N, C, H, W)
                value, logits = lmodel(state.unsqueeze(0))
                mask = torch.tensor(env.legal_action_mask(), dtype=torch.bool)
                logits = logits.masked_fill(~mask, -1e8)
                prob = F.softmax(logits, dim=-1)
                log_prob = F.log_softmax(logits, dim=-1)
                entropy = -(prob * log_prob).sum(1, keepdim=True)

                action = prob.multinomial(num_samples=1).detach()
                log_prob = log_prob.gather(1, action)

                # 2. local model interacts with the environment
                state, reward, done, trunc, info = env.step(action.item())

                episode_nswaps = info["Number of swaps inserted"]
                episode_reward += reward

                state = pad_state(state)

                # clip reward (necessary ?????)
                # reward = max(min(reward, 1), -1)

                values.append(value)
                log_probs.append(log_prob)
                rewards.append(reward)
                entropies.append(entropy)

                iterator.set_postfix(reward=f"{rewards[-1]:.1f}", num_swaps=f"{episode_nswaps}", episode=gstep)

                if done or trunc or lstep == opt.nlsteps[cid] - 1:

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
                    col_info[gstep] = {'rewards': episode_reward, "num_swaps": episode_nswaps,
                                       'time': time.time() - start_time, 'manhattanDist': manhattan,"complete": wasdone}
                    obs, gatesInfo = env.reset()
                    state = pad_state(obs)
                    break

            R = torch.zeros((1, 1), dtype=torch.float)
            if not done:
                value, _ = lmodel(state.unsqueeze(0))
                R = value.detach()
            values.append(R)

            # 3. local model calculates the value and policy loss
            actor_loss, critic_loss = 0, 0
            gae = torch.zeros((1, 1), dtype=torch.float)
            for i in reversed(range(len(rewards))):
                R = R * opt.gamma + rewards[i]
                advantage = R - values[i]
                critic_loss += 0.5 * advantage.pow(2)

                # Generalized Advantage Estimation
                delta = rewards[i] + opt.gamma * values[i + 1] - values[i]
                gae = gae * opt.gamma * opt.tau + delta

                actor_loss -= opt.beta * entropies[i] + \
                              log_probs[i] * gae.detach()

            loss = actor_loss + opt.critic_loss_coef * critic_loss

            # 4. local model gets gradients from losses
            lmodel.zero_grad()
            # back prop
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lmodel.parameters(cid), opt.clip)

            # move to next environment if global model is ahead
            #if lmodel.current < current.value:
            #    break

            #  optimizer.zero_grad()
            # 5. local model updates global network with gradients
            for lparams, gparams in zip(lmodel.parameters(cid),
                                        gmodel.parameters(cid)):
                if lparams.grad is not None:
                    gparams._grad = lparams.grad
            # global model moves towards minima
            optimizer.step()

            # TIME TO LOG DATA
            # writer.add_scalar(f"Train_{pid}_Column_{cid}/Loss", loss, gstep)

        model_info[cid] = col_info

        # FREEZE PREVIOUS COLUMNS FOR LOCAL MODEL
        for gp in gmodel.parameters(cid):
            gp.grad = None
        barrier.wait()
        if pid == 0:
            current.value = cid + 1
        lmodel.freeze()

    total_time = time.time() - start_time
    print(f"Training took {total_time / 60:.1f} minutes")

    filename = (f"TRIAL_{opt.ncolumns}cols_{opt.envs}q_seed{opt.seed}_pid{pid}.pkl")
    with open(opt.info_path / filename, 'wb') as f:
        pickle.dump(model_info, f)

    print(f"Training process {pid} terminated")
