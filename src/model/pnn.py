#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


class PNNColumn(nn.Module):
    def __init__(self, cid, opt, input_dimention, nactions, shared_input_dim):
        super(PNNColumn, self).__init__()
        nhidden = opt.nhidden # maybe change later to 128 or 64
        self.cid = cid
        # 6 layers neural network
        self.nlayers = opt.nlayers

        # print("before ", torch.initial_seed())
        # print("dims ", shared_input_dim, " ", input_dimention)
        self.input_adapter = nn.Linear(shared_input_dim, input_dimention)
        # print("after ", torch.initial_seed())

        # init normal nn, lateral connection, adapter layer and alpha
        self.w = nn.ModuleList()
        self.u = nn.ModuleList()
        self.v = nn.ModuleList()
        self.alpha = nn.ModuleList()

        # normal neural network
        self.w.append(
            nn.Linear(input_dimention, 32))
        self.w.extend([
            nn.Linear(32, 32)
            for _ in range(self.nlayers - 3)
        ])
        self.w.append(nn.Linear(32, nhidden))
        # w[-2] is the critic layer and w[-1] is the actor layer
        self.w.append(
            nn.ModuleList(
                [nn.Linear(nhidden, 1),
                 nn.Linear(nhidden, nactions)]))

        # only add lateral connections and adapter layers if not first column
        # v[col][layer][(nnList on that layer)]
        for i in range(self.cid):
            self.v.append(nn.ModuleList())
            # adapter layer
            self.v[i].append(nn.Identity())
            self.v[i].extend([
                nn.Linear(32, 1)
                for _ in range(self.nlayers - 3)
            ])
            self.v[i].append(nn.Linear(32, 32))
            self.v[i].append(
                nn.ModuleList(
                    [nn.Linear(nhidden, nhidden),
                     nn.Linear(nhidden, nhidden)]))

            # alpha
            self.alpha.append(nn.ParameterList())
            self.alpha[i].append(
                nn.Parameter(torch.Tensor(1), requires_grad=False))
            self.alpha[i].extend([
                nn.Parameter(
                    torch.Tensor(np.array(np.random.choice([1e0, 1e-1,
                                                            1e-2]))))
                for _ in range(self.nlayers)
            ])

            # lateral connection
            self.u.append(nn.ModuleList())
            self.u[i].append(nn.Identity())
            self.u[i].extend([
                nn.Linear(1, 32)
                for _ in range(self.nlayers - 3)
            ])
            self.u[i].append(nn.Linear(32, nhidden))
            self.u[i].append(
                nn.ModuleList(
                    [nn.Linear(nhidden, 1),
                     nn.Linear(nhidden, nactions)]))

        # init weights
        self._reset_parameters()
        self.w[-1][0].weight.data = self._normalized(self.w[-1][0].weight.data)
        self.w[-1][1].weight.data = self._normalized(self.w[-1][1].weight.data,
                                                     1e-2)

        for i in range(self.cid):
            self.v[i][-1][0].weight.data = self._normalized(
                self.v[i][-1][0].weight.data)
            self.v[i][-1][1].weight.data = self._normalized(
                self.v[i][-1][1].weight.data, 1e-2)

            self.u[i][-1][0].weight.data = self._normalized(
                self.u[i][-1][0].weight.data)
            self.u[i][-1][1].weight.data = self._normalized(
                self.u[i][-1][1].weight.data, 1e-2)

    def forward(self, x, pre_out):
        """feed forward process for a single column"""
        x = self.input_adapter(x)
        next_out, w_out = [torch.zeros(x.shape)], x

        # pass input layer by layer
        critic_out, actor_out = None, None
        for i in range(self.nlayers - 1):
            if i == self.nlayers - 2:
                w_out = w_out.view(w_out.size(0), -1)
                for k in range(self.cid):
                    pre_out[k][i] = pre_out[k][i].view(pre_out[k][i].size(0),
                                                       -1)
            # pass into normal network
            w_out = self.w[i](w_out)
            # u, alpha, v are only valid if cid is not zero
            # summing over for all networks from previous cols
            # u[k][i]: u network for ith layer kth column
            u_out = [
                self.u[k][i](self._activate(self.v[k][i](self.alpha[k][i] *
                                                         (pre_out[k][i]))))
                if self.cid and i else torch.zeros(w_out.shape)
                for k in range(self.cid)
            ]
            w_out = self._activate(w_out + sum(u_out))
            next_out.append(w_out)

        # last layer
        critic_out = self.w[-1][0](w_out)
        pre_critic_out = [
            self.u[k][-1][0](self._activate(self.v[k][-1][0](
                self.alpha[k][-2] * pre_out[k][self.nlayers - 1])))
            if self.cid else torch.zeros(critic_out.shape)
            for k in range(self.cid)
        ]
        actor_out = self.w[-1][1](w_out)
        pre_actor_out = [
            self.u[k][-1][1](self._activate(self.v[k][-1][1](
                self.alpha[k][-1] * pre_out[k][self.nlayers - 1])))
            if self.cid else torch.zeros(actor_out.shape)
            for k in range(self.cid)
        ]

        return critic_out + sum(pre_critic_out), \
               actor_out + sum(pre_actor_out), \
               next_out
        #  return critic_out, actor_out, next_out

    def _activate(self, x):
        return F.elu(x)

    def _normalized(self, weights, std=1.0):
        output = torch.randn(weights.size())
        output *= std / torch.sqrt(output.pow(2).sum(1, keepdim=True))
        return output

    # def _get_conv_out(self, shape):
    #     output = torch.zeros(1, *shape)
    #     for i in range(self.nlayers - 2):
    #         output = self.w[i](output)
    #     return int(np.prod(output.size()))

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)


class PNN(nn.Module):
    """Progressive Neural Network"""
    def __init__(self, opt, allenvs, shared=None):
        super(PNN, self).__init__()
        self.shared = shared
        # current column index
        self.current = 0
        # complete network
        self.columns = nn.ModuleList()

        obs_dims = [env.reset()[0].shape[0] for env in allenvs]
        self.shared_input_dim = max(obs_dims)

        for i, env in enumerate(allenvs):
            obs, _ = env.reset()
            input_dim = obs.shape[0]
            nactions = env.action_space.n
            # print("action: ", " " , nactions)
            self.columns.append(
                PNNColumn(len(self.columns), opt, input_dim, nactions, self.shared_input_dim))
            # freeze parameters that is not on first column
            if i != 0:
                for params in self.columns[i].parameters():
                    params.requires_grad = False

    def forward(self, X):
        """
        PNN forwarding method
        X is the state of the current environment being trained
        """
        h_actor, h_critic, next_out = None, None, []

        for i in range(self.current + 1):
            h_critic, h_actor, out = self.columns[i](X, next_out)
            next_out.append(out)


        return h_critic, h_actor

    def freeze(self):
        """freeze previous columns"""
        self.current += 1

        if self.shared is not None:
            self.shared.value = self.current

        if self.current >= len(self.columns):
            return

        # freeze previous columns
        for i in range(self.current):
            for params in self.columns[i].parameters():
                params.requires_grad = False

        # enable grad on next column
        for params in self.columns[self.current].parameters():
            params.requires_grad = True
        # diable those constant parameters
        for i in range(self.current):
            self.columns[self.current].alpha[i][0].requires_grad = False

    def parameters(self, cid=None):
        """return parameters of the current column"""
        if cid is None:
            return super(PNN, self).parameters()
        return self.columns[cid].parameters()
