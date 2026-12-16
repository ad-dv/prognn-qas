#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np

import networkx as nx
from gymnasium import spaces
from qgym.envs import Routing
import gymnasium as gym
from qgym.envs.routing import BasicRewarder
from qgym.generators import BasicInteractionGenerator

def create_env(opt):

    envs = []
    connection_graph_4qubits = nx.Graph()
    connection_graph_4qubits.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
    connection_graph_6qubits = nx.Graph()
    connection_graph_6qubits.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5)])
    connection_graph_8qubits = nx.Graph()
    connection_graph_8qubits.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5), (4, 6), (5, 7), (6, 7)])

    connection_graph_16qubits = nx.Graph()
    connection_graph_16qubits.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5), (4, 6), (5, 7), (6, 7),
                                              (6, 8), (7, 9), (8, 9), (8, 10), (9, 11), (10, 11), (10, 12), (11, 13), (12, 13), (12, 14), (13, 15), (14, 15)])

    connection_graph_32qubits = nx.Graph()
    li1 = [(k, k + 2) for k in range(30)]
    li2 = [(k, k + 1) for k in range(31) if k % 2 == 0]
    edges_32qubits = li1 + li2
    connection_graph_32qubits.add_edges_from(edges_32qubits)

    rewarder = BasicRewarder(illegal_action_penalty=-10, penalty_per_swap=-1, reward_per_surpass=10)

    rewarder_16 = BasicRewarder(illegal_action_penalty=-10, penalty_per_swap=-1, reward_per_surpass=100)
    interaction_gen_fivemax = BasicInteractionGenerator(max_length=5, seed=opt.seed)

    rewarder_32 = BasicRewarder(illegal_action_penalty=-10, penalty_per_swap=-1, reward_per_surpass=500)

    if opt.envs == "4_8":
        if opt.ncolumns == 1:
            envs = [
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_8qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder))
            ]
        elif opt.ncolumns == 2:
            envs = [
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_4qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder)),
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_8qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder)),
            ]
    elif opt.envs == "4_6":
        if opt.ncolumns == 1:
            envs = [
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_6qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder))
            ]
        elif opt.ncolumns == 2:
            envs = [
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_4qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder)),
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_6qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder)),
            ]
    elif opt.envs == "6_8":
        if opt.ncolumns == 1:
            envs = [
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_8qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder))
            ]
        elif opt.ncolumns == 2:
            envs = [
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_6qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder)),
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_8qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder)),
            ]
    elif opt.envs == "16":
        if opt.ncolumns == 1:
            envs = [
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_16qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder_16))
            ]
        elif opt.ncolumns == 3:
            envs = [
                NormalizedEnv(Routing(connection_graph=connection_graph_4qubits, interaction_generator=interaction_gen_fivemax,
                                      observe_connection_graph=True, rewarder=rewarder)),
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_8qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder)),
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_16qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder_16)),
            ]
    elif opt.envs == "32":
        if opt.ncolumns == 1:
            envs = [
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_32qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder_32))
            ]
        elif opt.ncolumns == 3:
            envs = [
                NormalizedEnv(Routing(connection_graph=connection_graph_8qubits, interaction_generator=interaction_gen_fivemax,
                                      observe_connection_graph=True, rewarder=rewarder)),
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_16qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder_16)),
                NormalizedEnv(
                    Routing(connection_graph=connection_graph_32qubits, interaction_generator=interaction_gen_fivemax,
                            observe_connection_graph=True, rewarder=rewarder_32)),
            ]

    return envs

def _scale_for(space):
    if isinstance(space, spaces.Box):
        lim = np.maximum(np.abs(space.low), np.abs(space.high)).astype(np.float64)
        lim[~np.isfinite(lim)] = 1.0
        return np.maximum(lim, 1.0).ravel()
    if isinstance(space, spaces.Discrete):
        return np.array([max(space.n - 1, 1)], dtype=np.float64)
    if isinstance(space, spaces.MultiDiscrete):
        return np.maximum(np.asarray(space.nvec, dtype=np.float64) - 1, 1.0).ravel()
    if isinstance(space, spaces.MultiBinary):
        return np.ones(int(np.prod(space.shape)), dtype=np.float64)
    raise NotImplementedError(f"No scaling rule for {type(space)}")

class NormalizedEnv(gym.ObservationWrapper):
    def __init__(self, env=None):
        super().__init__(env)
        self._last_dict_obs = None  # raw (unflattened) obs, kept for action masking

        if isinstance(self.observation_space, spaces.Dict):
            # sorted keys -> same ordering everywhere, independent of dict insertion order
            self._keys = sorted(self.observation_space.spaces.keys())
            self._scale = np.concatenate(
                [_scale_for(self.observation_space.spaces[k]) for k in self._keys]
            )
        else:
            self._keys = None
            self._scale = _scale_for(self.observation_space)

    def observation(self, observation):
        if isinstance(observation, dict):
            self._last_dict_obs = observation
            flat = np.concatenate(
                [np.asarray(observation[k], dtype=np.float64).ravel() for k in self._keys]
            )
        else:
            self._last_dict_obs = None
            flat = np.asarray(observation, dtype=np.float64).ravel()

        assert flat.shape == self._scale.shape, (flat.shape, self._scale.shape)
        return (flat / self._scale).astype(np.float32)

    def legal_action_mask(self):
        n_actions = self.action_space.n
        mask = np.ones(n_actions, dtype=bool)
        if self._last_dict_obs is not None and "is_legal_surpass" in self._last_dict_obs:
            mask[-1] = bool(self._last_dict_obs["is_legal_surpass"][0])
        return mask