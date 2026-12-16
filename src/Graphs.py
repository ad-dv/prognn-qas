import os
import pickle
import statistics

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common.params import Parameters
"""
bilArray4to6 seeds used : "NEWMETRIC_EXPERIMENT_2col_bilArray4to6_seed772.pkl", "NEWMETRIC_EXPERIMENT_2col_bilArray4to6_seed2431.pkl",
                 "NEWMETRIC_EXPERIMENT_2col_bilArray4to6_seed2616.pkl", "NEWMETRIC_EXPERIMENT_2col_bilArray4to6_seed4100.pkl",
                 "NEWMETRIC_EXPERIMENT_2col_bilArray4to6_seed4300.pkl"
best : "NEWMETRIC_EXPERIMENT_2col_bilArray4to6_seed2431.pkl"
bilArray baseline seeds used : "NEWMETRIC_EXPERIMENT_1col_line_square_seed2089.pkl",
                          "NEWMETRIC_EXPERIMENT_1col_line_square_seed5663.pkl", "NEWMETRIC_EXPERIMENT_1col_line_square_seed9171.pkl",
                          "NEWMETRIC_EXPERIMENT_1col_line_square_seed9286.pkl", "NEWMETRIC_EXPERIMENT_1col_line_square_seed9318.pkl"
best : "NEWMETRIC_EXPERIMENT_1col_line_square_seed2089.pkl"

square_line seeds used : "NEWMETRIC_EXPERIMENT_2col_actual_square_line_seed6753.pkl", "NEWMETRIC_EXPERIMENT_2col_actual_square_line_seed7014.pkl",
             "NEWMETRIC_EXPERIMENT_2col_actual_square_line_seed7474.pkl", "NEWMETRIC_EXPERIMENT_2col_actual_square_line_seed7519.pkl", 
             "NEWMETRIC_EXPERIMENT_2col_actual_square_line_seed9688.pkl"
best : "NEWMETRIC_EXPERIMENT_2col_actual_square_line_seed7519.pkl"
square_line baseline seeds used : "NEWMETRIC_EXPERIMENT_1col_square_line_seed6.pkl", "NEWMETRIC_EXPERIMENT_1col_square_line_seed165.pkl",
                      "NEWMETRIC_EXPERIMENT_1col_square_line_seed3716.pkl", "NEWMETRIC_EXPERIMENT_1col_square_line_seed6314.pkl",
                      "NEWMETRIC_EXPERIMENT_1col_square_line_seed6526.pkl"
best : "NEWMETRIC_EXPERIMENT_1col_square_line_seed3716.pkl"

bilArray4to8 seeds used : "NEWMETRIC_EXPERIMENT_2col_bilArray4to8_seed4875.pkl", "NEWMETRIC_EXPERIMENT_2col_bilArray4to8_seed6169.pkl",
                        "NEWMETRIC_EXPERIMENT_2col_bilArray4to8_seed6216.pkl", "NEWMETRIC_EXPERIMENT_2col_bilArray4to8_seed8311.pkl",
                        "NEWMETRIC_EXPERIMENT_2col_bilArray4to8_seed9751.pkl"
best: "NEWMETRIC_EXPERIMENT_2col_bilArray4to8_seed4875.pkl"
bilArray4to8 baseline seeds used : "NEWMETRIC_EXPERIMENT_1col_bilArray8_seed2538.pkl", "NEWMETRIC_EXPERIMENT_1col_bilArray8_seed4183.pkl",
                                    "NEWMETRIC_EXPERIMENT_1col_bilArray8_seed4397.pkl", "NEWMETRIC_EXPERIMENT_1col_bilArray8_seed4508.pkl",
                                    "NEWMETRIC_EXPERIMENT_1col_bilArray8_seed6155.pkl"
best: "NEWMETRIC_EXPERIMENT_1col_bilArray8_seed4508.pkl"
"""
opt = Parameters()

def movingWindow(data, size=500):
    windowed = []
    for i in range(len(data) - size + 1):
        windowed.append(sum(data[i:(i+size)]) / size)
    return windowed

mode = "final_table<3"

onlyRight = True

filenames = ["TRIAL_PNN_4_8_16q_seed1686_pid0.pkl", "TRIAL_PNN_4_8_16q_seed1686_pid1.pkl", "TRIAL_PNN_4_8_16q_seed1686_pid2.pkl", "TRIAL_PNN_4_8_16q_seed1686_pid3.pkl"]

prev = -1

baseline_filenames = []

case = "TESTRUN"
barLabel = "completion" #options rn : completion, time, swaps, reward

if mode == "average":
    fig, axs = plt.subplots(2)
    fig.set_figheight(5)
    fig.set_figwidth(15)
    if not onlyRight:
        fig.suptitle(case + ', average performance (full)')
    else:
        fig.suptitle(case + ' average performance (only last column)')

    middle = 0

    color = 'b'

    all_swaps = []
    all_rewards = []

    percentages = []

    for name in filenames:
        with open(opt.info_path / name, "rb") as f:
            current = pickle.load(f)

        col1_nswaps = movingWindow(np.array([i['num_swaps'] - i['manhattanDist'] for i in current[0].values()]))
        col1_reward = movingWindow(np.array([i['rewards'] for i in current[0].values()]))
        col2_nswaps = movingWindow(np.array([i['num_swaps'] for i in current[2].values()]))
        col2_reward = movingWindow(np.array([i['rewards'] for i in current[2].values()]))

        if not onlyRight:
            completions = np.concatenate([
                np.array([i['complete'] for i in current[0].values()]),
                np.array([i['complete'] for i in current[1].values()])
            ])
        else:
            completions = np.concatenate([
                np.array([i['complete'] for i in current[2].values()])
            ])
        percentage = completions.mean() * 100

        percentages.append(percentage)

        col1_nswaps.extend(col2_nswaps)
        col1_reward.extend(col2_reward)
        if not onlyRight:
            all_swaps.append(col1_nswaps)
            all_rewards.append(col1_reward)
        else:
            all_swaps.append(col2_nswaps)
            all_rewards.append(col2_reward)

    swaps_np = np.array(all_swaps)
    rewards_np = np.array(all_rewards)
    print("SUCCESS RATES: ", percentages)

    mean_nswaps = swaps_np.mean(axis=0)
    mean_reward = rewards_np.mean(axis=0)
    std_nswaps = swaps_np.std(axis=0)
    std_reward = rewards_np.std(axis=0)

    color = 'b'
    axs[0].plot(range(len(mean_nswaps)), mean_nswaps, color=color, label="Prog NN")
    axs[0].fill_between(range(len(mean_nswaps)), mean_nswaps - std_nswaps, mean_nswaps + std_nswaps, color=color,
                        alpha=0.2)

    axs[1].plot(range(len(mean_reward)), mean_reward, color=color, label="Prog NN")
    axs[1].fill_between(range(len(mean_reward)), mean_reward - std_reward, mean_reward + std_reward, color=color,
                        alpha=0.2)
    """
    base_swaps = []
    base_rewards = []

    for name in baseline_filenames:
        with open(opt.info_path / name, "rb") as f:
            base = pickle.load(f)

        col1_nswaps = movingWindow(np.array([i['num_swaps'] - i['manhattanDist'] for i in base[0].values()]))
        col1_reward = movingWindow(np.array([i['rewards'] for i in base[0].values()]))

        completions = np.array([i['complete'] for i in base[0].values()])
        if onlyRight:
            col1_nswaps = col1_nswaps[-int(50000):]
            col1_reward = col1_reward[-int(50000):]
            completions = completions[-int(50000):]

        percentage = completions.mean() * 100
        print("MLP SUCCESS RATES: ", percentage)

        base_swaps.append(col1_nswaps)
        base_rewards.append(col1_reward)

    base_swaps_np = np.array(base_swaps)
    base_reward_np = np.array(base_rewards)

    mean_base_swaps = base_swaps_np.mean(axis=0)
    mean_base_reward = base_reward_np.mean(axis=0)
    std_base_swaps = base_swaps_np.std(axis=0)
    std_base_reward = base_reward_np.std(axis=0)

    axs[0].plot(range(len(mean_base_swaps)), mean_base_swaps, color="r", label="Baseline")
    axs[0].fill_between(range(len(mean_base_swaps)), mean_base_swaps - std_base_swaps, mean_base_swaps + std_base_swaps, color="r",
                        alpha=0.2)

    axs[1].plot(range(len(mean_base_reward)), mean_base_reward, color="r", label="Baseline")
    axs[1].fill_between(range(len(mean_base_reward)), mean_base_reward - std_base_reward, mean_base_reward + std_base_reward, color="r",
                        alpha=0.2)
    """
    if not onlyRight:
        axs[0].axvline(x=len(col1_nswaps) / 2, color='r', label='column separator')
    axs[0].set_title("Difference between a naive metric (sum of manhattan distances) and the number of swaps performed")
    axs[0].set_xlabel("Episodes")
    axs[0].set_ylabel("Difference")
    axs[0].legend()

    if not onlyRight:
        axs[1].axvline(x=len(col1_reward) / 2, color='r', label='column separator')
    axs[1].set_title("Reward values across episodes")
    axs[1].set_xlabel("Episodes")
    axs[1].set_ylabel("Rewards")
    axs[1].legend()

    plt.tight_layout()
    if not onlyRight:
        plt.savefig(opt.info_path / ("NEWMETRIC_" + case + "_fullAVG.png"), dpi=500)
        plt.savefig(opt.info_path / ("newMetric_" + case + "_FullAVG.pdf"), dpi=500)
    else:
        plt.savefig(opt.info_path / ("16qubits.png"), dpi=500)
        plt.savefig(opt.info_path / ("16qubits.png"), dpi=500)
    plt.show()
elif mode == "best":
    fig, axs = plt.subplots(2)
    fig.set_figheight(5)
    fig.set_figwidth(15)
    if not onlyRight:
        fig.suptitle(case + ', best performance (full)')
    else:
        fig.suptitle(case + ' best performance (only last column)')

    middle = 0

    color = 'b'

    all_swaps = []
    all_rewards = []

    percentages = []

    for name in filenames:
        with open(opt.info_path / name, "rb") as f:
            current = pickle.load(f)

        col1_nswaps = movingWindow(np.array([i['num_swaps'] - i['manhattanDist'] for i in current[0].values()]))
        col1_reward = movingWindow(np.array([i['rewards'] for i in current[0].values()]))
        col2_nswaps = movingWindow(np.array([i['num_swaps'] - i['manhattanDist'] for i in current[1].values()]))
        col2_reward = movingWindow(np.array([i['rewards'] for i in current[1].values()]))

        if not onlyRight:
            completions = np.concatenate([
                np.array([i['complete'] for i in current[0].values()]),
                np.array([i['complete'] for i in current[1].values()])
            ])
        else:
            completions = np.concatenate([
                np.array([i['complete'] for i in current[1].values()])
            ])
        percentage = completions.mean() * 100

        percentages.append(percentage)

        col1_nswaps.extend(col2_nswaps)
        col1_reward.extend(col2_reward)
        if not onlyRight:
            all_swaps.append(col1_nswaps)
            all_rewards.append(col1_reward)
        else:
            all_swaps.append(col2_nswaps)
            all_rewards.append(col2_reward)

    swaps_np = np.array(all_swaps)
    rewards_np = np.array(all_rewards)
    print("SUCCESS RATES: ", percentages)

    mean_nswaps = swaps_np.mean(axis=0)
    mean_reward = rewards_np.mean(axis=0)
    std_nswaps = swaps_np.std(axis=0)
    std_reward = rewards_np.std(axis=0)

    color = 'b'
    axs[0].plot(range(len(mean_nswaps)), mean_nswaps, color=color, label="Prog NN")
    axs[0].fill_between(range(len(mean_nswaps)), mean_nswaps - std_nswaps, mean_nswaps + std_nswaps, color=color,
                        alpha=0.2)

    axs[1].plot(range(len(mean_reward)), mean_reward, color=color, label="Prog NN")
    axs[1].fill_between(range(len(mean_reward)), mean_reward - std_reward, mean_reward + std_reward, color=color,
                        alpha=0.2)

    base_swaps = []
    base_rewards = []

    for name in baseline_filenames:
        with open(opt.info_path / name, "rb") as f:
            base = pickle.load(f)

        col1_nswaps = movingWindow(np.array([i['num_swaps'] - i['manhattanDist'] for i in base[0].values()]))
        col1_reward = movingWindow(np.array([i['rewards'] for i in base[0].values()]))

        completions = np.array([i['complete'] for i in base[0].values()])
        if onlyRight:
            col1_nswaps = col1_nswaps[-int(50000):]
            col1_reward = col1_reward[-int(50000):]
            completions = completions[-int(50000):]

        percentage = completions.mean() * 100
        print("MLP SUCCESS RATES: ", percentage)

        base_swaps.append(col1_nswaps)
        base_rewards.append(col1_reward)

    base_swaps_np = np.array(base_swaps)
    base_reward_np = np.array(base_rewards)

    mean_base_swaps = base_swaps_np.mean(axis=0)
    mean_base_reward = base_reward_np.mean(axis=0)
    std_base_swaps = base_swaps_np.std(axis=0)
    std_base_reward = base_reward_np.std(axis=0)

    axs[0].plot(range(len(mean_base_swaps)), mean_base_swaps, color="r", label="Baseline")
    axs[0].fill_between(range(len(mean_base_swaps)), mean_base_swaps - std_base_swaps, mean_base_swaps + std_base_swaps,
                        color="r",
                        alpha=0.2)

    axs[1].plot(range(len(mean_base_reward)), mean_base_reward, color="r", label="Baseline")
    axs[1].fill_between(range(len(mean_base_reward)), mean_base_reward - std_base_reward,
                        mean_base_reward + std_base_reward, color="r",
                        alpha=0.2)

    if not onlyRight:
        axs[0].axvline(x=len(col1_nswaps) / 2, color='r', label='column separator')
    axs[0].set_title("Difference between a naive metric (sum of manhattan distances) and the number of swaps performed")
    axs[0].set_xlabel("Episodes")
    axs[0].set_ylabel("Difference")
    axs[0].legend()

    if not onlyRight:
        axs[1].axvline(x=len(col1_reward) / 2, color='r', label='column separator')
    axs[1].set_title("Reward values across episodes")
    axs[1].set_xlabel("Episodes")
    axs[1].set_ylabel("Rewards")
    axs[1].legend()

    plt.tight_layout()
    if not onlyRight:
        plt.savefig(opt.info_path / ("newMetric_" + case + "_fullBEST.png"), dpi=500)
        plt.savefig(opt.info_path / ("newMetric_" + case + "_FullBEST.pdf"), dpi=500)
    else:
        plt.savefig(opt.info_path / ("newMetric_" + case + "_lastColBEST.png"), dpi=500)
        plt.savefig(opt.info_path / ("newMetric_" + case + "_lastColBEST.pdf"), dpi=500)
    plt.show()
elif mode == "barplot":

    progRightSwaps = []
    progRightRewards = []
    progRightCompletion = []
    progRightTimes = []

    for name in filenames:
        with open(opt.info_path / name, "rb") as f:
            current = pickle.load(f)

        rightSwaps = np.concatenate([
            np.array([i['num_swaps'] for i in current[1].values()])
        ])
        progRightSwaps.append(rightSwaps.mean())

        rightRewards = np.concatenate([
            np.array([i['rewards'] for i in current[1].values()])
        ])
        progRightRewards.append(rightRewards.mean())

        rightTimes = np.concatenate([
            np.array([i['time'] for i in current[1].values()])
        ])
        progRightTimes.append(np.diff(rightTimes).mean())

        rightCompletions = np.concatenate([
            np.array([i['complete'] for i in current[1].values()])
        ])
        rightPercentage = rightCompletions.mean() * 100
        progRightCompletion.append(rightPercentage)


    baseRightSwaps = []
    baseRightRewards = []
    baseRightCompletion = []
    baseRightTimes = []

    for name in baseline_filenames:
        with open(opt.info_path / name, "rb") as f:
            base = pickle.load(f)

        fullSwaps = np.array([i['num_swaps'] for i in base[0].values()])
        rightSwaps = fullSwaps[-int(50000):]
        baseRightSwaps.append(rightSwaps.mean())

        fullRewards = np.array([i['rewards'] for i in base[0].values()])
        rightRewards = fullRewards[-int(50000):]
        baseRightRewards.append(rightRewards.mean())

        fullTimes = np.array([i['time'] for i in base[0].values()])
        rightTimes = fullTimes[-int(50000):]
        baseRightTimes.append(np.diff(rightTimes).mean())

        fullCompletions = np.array([i['complete'] for i in base[0].values()])
        rightCompletions = fullCompletions[-int(50000):]
        rightPercentage = rightCompletions.mean() * 100
        baseRightCompletion.append(rightPercentage)

    labels = ["Prog NN", "Baseline"]

    if barLabel == "completion":
        lists = np.array([progRightCompletion, baseRightCompletion])
    elif barLabel == "time":
        lists = np.array([progRightTimes, baseRightTimes])
    elif barLabel == "reward":
        lists = np.array([progRightRewards, baseRightRewards])
    elif barLabel == "swaps":
        lists = np.array([progRightSwaps, baseRightSwaps])

    means = np.array([np.mean(l) for l in lists])
    mins = np.array([np.min(l) for l in lists])
    maxs = np.array([np.max(l) for l in lists])

    bar_colors = ['tab:blue', 'tab:red']

    print("mean", barLabel, "% increase: ", abs(means[0] - means[1]) / means[1] * 100 )
    print("best performing", barLabel, "% increase: ", abs(maxs[0] - maxs[1]) / maxs[1] * 100)

    fig, ax = plt.subplots()

    ax.bar(labels, means, yerr=[means - mins, maxs - means], color=bar_colors)
    if barLabel == "completion":
        ax.set_ylabel("Percentage of times a routing was computed")
        ax.set_title(case + ", amount of times a routing was found")
    elif barLabel == "time":
        ax.set_ylabel("Seconds per episode")
        ax.set_title(case + ", average episode length (in seconds)")
    elif barLabel == "reward":
        ax.set_ylabel("Avg reward per episode")
        ax.set_title(case + ", average reward per episode")
    elif barLabel == "swaps":
        ax.set_ylabel("Avg #swaps per episode")
        ax.set_title(case + ", average #swaps per episode")

    plt.tight_layout()
    if barLabel == "completion":
        plt.savefig(opt.info_path / ("newMetric_" + case + "_completionPLot.png"), dpi=500)
        plt.savefig(opt.info_path / ("newMetric_" + case + "_completionPlot.pdf"), dpi=500)
    elif barLabel == "time":
        plt.savefig(opt.info_path / ("newMetric_" + case + "_timePLot.png"), dpi=500)
        plt.savefig(opt.info_path / ("newMetric_" + case + "_timePlot.pdf"), dpi=500)
    elif barLabel == "reward":
        plt.savefig(opt.info_path / ("newMetric_" + case + "_rewardPLot.png"), dpi=500)
        plt.savefig(opt.info_path / ("newMetric_" + case + "_rewardPlot.pdf"), dpi=500)
    elif barLabel == "swaps":
        plt.savefig(opt.info_path / ("newMetric_" + case + "_swapsPLot.png"), dpi=500)
        plt.savefig(opt.info_path / ("newMetric_" + case + "_swapsPlot.pdf"), dpi=500)
    plt.show()
elif mode == "overall":
    a = np.linspace(0, 1, 500)
    b = 1 - a

    progRightSwaps = []
    progRightRewards = []
    maxRewards = 25

    for name in filenames:
        with open(opt.info_path / name, "rb") as f:
            current = pickle.load(f)


        rightSwaps = np.concatenate([
            np.array([i['num_swaps'] for i in current[1].values()])
        ])
        progRightSwaps.append(rightSwaps.mean())

        rightRewards = np.concatenate([
            np.array([i['rewards'] for i in current[1].values()])
        ])

        progRightRewards.append(rightRewards.mean())

    baseRightSwaps = []
    baseRightRewards = []

    for name in baseline_filenames:
        with open(opt.info_path / name, "rb") as f:
            base = pickle.load(f)

        fullSwaps = np.array([i['num_swaps'] for i in base[0].values()])
        rightSwaps = fullSwaps[-int(50000):]
        baseRightSwaps.append(rightSwaps.mean())

        fullRewards = np.array([i['rewards'] for i in base[0].values()])
        rightRewards = fullRewards[-int(50000):]
        baseRightRewards.append(rightRewards.mean())

    progNN_total = a * np.mean(progRightSwaps) + b * (maxRewards - np.mean(progRightRewards))
    baseline_total = a * np.mean(baseRightSwaps) + b * (maxRewards - np.mean(baseRightRewards))
    plt.plot(a, progNN_total, label="Prog NN")
    plt.plot(a, baseline_total, label="baseline", color="r")
    plt.xlabel("a")
    plt.ylabel("value")
    plt.title("a * (average_number_of_swaps) + b * (max_possible_reward - average_reward)")
    plt.legend()
    plt.savefig(opt.info_path / ("newMetric_" + case + "_overall.png"), dpi=500)
    plt.savefig(opt.info_path / ("newMetric_" + case + "_overall.pdf"), dpi=500)
    plt.show()
elif mode == "testrun":
        fig, axs = plt.subplots(2)
        fig.set_figheight(5)
        fig.set_figwidth(15)
        if not onlyRight:
            fig.suptitle(case + ', average performance (full)')
        else:
            fig.suptitle(case + ' average performance (only last column)')

        middle = 0

        color = 'b'

        all_swaps = []
        all_rewards = []

        percentages = []

        for name in filenames:
            with open(opt.info_path / name, "rb") as f:
                current = pickle.load(f)

            col1_nswaps = movingWindow(np.array([i['num_swaps'] - i['manhattanDist'] for i in current[0].values()]))
            col1_reward = movingWindow(np.array([i['rewards'] for i in current[0].values()]))
            col2_nswaps = movingWindow(np.array([i['num_swaps'] - i['manhattanDist'] for i in current[1].values()]))
            col2_reward = movingWindow(np.array([i['rewards'] for i in current[1].values()]))

            if not onlyRight:
                completions = np.concatenate([
                    np.array([i['complete'] for i in current[0].values()]),
                    np.array([i['complete'] for i in current[1].values()])
                ])
            else:
                completions = np.concatenate([
                    np.array([i['complete'] for i in current[1].values()])
                ])
            percentage = completions.mean() * 100

            percentages.append(percentage)

            col1_nswaps.extend(col2_nswaps)
            col1_reward.extend(col2_reward)
            if not onlyRight:
                all_swaps.append(col1_nswaps)
                all_rewards.append(col1_reward)
            else:
                all_swaps.append(col2_nswaps)
                all_rewards.append(col2_reward)

        swaps_np = np.array(all_swaps)
        rewards_np = np.array(all_rewards)
        print("SUCCESS RATES: ", percentages)

        mean_nswaps = swaps_np.mean(axis=0)
        mean_reward = rewards_np.mean(axis=0)
        std_nswaps = swaps_np.std(axis=0)
        std_reward = rewards_np.std(axis=0)

        color = 'b'
        axs[0].plot(range(len(mean_nswaps)), mean_nswaps, color=color, label="Prog NN")
        axs[0].fill_between(range(len(mean_nswaps)), mean_nswaps - std_nswaps, mean_nswaps + std_nswaps, color=color,
                            alpha=0.2)

        axs[1].plot(range(len(mean_reward)), mean_reward, color=color, label="Prog NN")
        axs[1].fill_between(range(len(mean_reward)), mean_reward - std_reward, mean_reward + std_reward, color=color,
                            alpha=0.2)

        base_swaps = []
        base_rewards = []

        for name in baseline_filenames:
            with open(opt.info_path / name, "rb") as f:
                base = pickle.load(f)

            col1_nswaps = movingWindow(np.array([i['num_swaps'] - i['manhattanDist'] for i in base[1].values()]))
            col1_reward = movingWindow(np.array([i['rewards'] for i in base[1].values()]))
            completions = np.array([i['complete'] for i in base[1].values()])

            percentage = completions.mean() * 100
            print("MLP SUCCESS RATES: ", percentage)

            base_swaps.append(col1_nswaps)
            base_rewards.append(col1_reward)

        base_swaps_np = np.array(base_swaps)
        base_reward_np = np.array(base_rewards)

        mean_base_swaps = base_swaps_np.mean(axis=0)
        mean_base_reward = base_reward_np.mean(axis=0)
        std_base_swaps = base_swaps_np.std(axis=0)
        std_base_reward = base_reward_np.std(axis=0)

        axs[0].plot(range(len(mean_base_swaps)), mean_base_swaps, color="r", label="Baseline")
        axs[0].fill_between(range(len(mean_base_swaps)), mean_base_swaps - std_base_swaps,
                            mean_base_swaps + std_base_swaps, color="r",
                            alpha=0.2)

        axs[1].plot(range(len(mean_base_reward)), mean_base_reward, color="r", label="Baseline")
        axs[1].fill_between(range(len(mean_base_reward)), mean_base_reward - std_base_reward,
                            mean_base_reward + std_base_reward, color="r",
                            alpha=0.2)

        if not onlyRight:
            axs[0].axvline(x=len(col1_nswaps) / 2, color='r', label='column separator')
        axs[0].set_title(
            "Difference between a naive metric (sum of manhattan distances) and the number of swaps performed")
        axs[0].set_xlabel("Episodes")
        axs[0].set_ylabel("Difference")
        axs[0].legend()

        if not onlyRight:
            axs[1].axvline(x=len(col1_reward) / 2, color='r', label='column separator')
        axs[1].set_title("Reward values across episodes")
        axs[1].set_xlabel("Episodes")
        axs[1].set_ylabel("Rewards")
        axs[1].legend()

        plt.tight_layout()
        if not onlyRight:
            plt.savefig(opt.info_path / ("NEWMETRIC_" + case + "_fullAVG.png"), dpi=500)
            plt.savefig(opt.info_path / ("newMetric_" + case + "_FullAVG.pdf"), dpi=500)
        else:
            plt.savefig(opt.info_path / ("newMetric_" + case + "_lastColAVG.png"), dpi=500)
            plt.savefig(opt.info_path / ("newMetric_" + case + "_lastColAVG.pdf"), dpi=500)
        plt.show()
elif mode == "hyperparam":
    names = os.listdir(opt.info_path / "hyperparam_runs")

    hyperparam_nhidden = [16, 32, 64]
    hyperparam_nlayers = [6, 10, 15]
    hyperparam_processes = [4, 8, 16]

    testruns = False
    nswaps = False

    fig, axes = plt.subplots(
        9, 3, figsize=(10, 20),
        sharex=True, sharey=True, layout="constrained",
    )

    rowindex = 0
    colindex = 0
    for nhidden in hyperparam_nhidden:
        for nlayers in hyperparam_nlayers:
            for process in hyperparam_processes:
                search_string = "nh" + str(nhidden) + "_l" + str(nlayers) + "_p" + str(process)

                selected = [name for name in names if (search_string in name and ("pid") + str(process) not in name)]
                test_processes = [name for name in names if (search_string in name and ("pid") + str(process) in name)]

                if not testruns:
                    filenames = selected
                else:
                    filenames = test_processes

                percentages = []

                base_swaps = []
                base_rewards = []

                for name in filenames:
                    with open(opt.info_path / "hyperparam_runs" / name, "rb") as f:
                        current = pickle.load(f)

                    if nswaps:
                        col1_nswaps = movingWindow(
                            np.array([i['num_swaps'] for i in current[0].values()]))
                        completions = np.array([i['complete'] for i in current[0].values()])
                        col1_nswaps = col1_nswaps[:49501]
                        completions = completions[:49501]

                        percentage = completions.mean() * 100
                        percentages.append(percentage)

                        base_swaps.append(col1_nswaps)
                    else:
                        col1_reward = movingWindow(np.array([i['rewards'] for i in current[0].values()]))
                        completions = np.array([i['complete'] for i in current[0].values()])
                        col1_reward = col1_reward[:49501]
                        completions = completions[:49501]

                        percentage = completions.mean() * 100
                        percentages.append(percentage)

                        base_rewards.append(col1_reward)

                mn = statistics.mean(percentages)
                color = ""
                if mn < 25:
                    color = "tab:red"
                elif mn < 50:
                    color = "tab:orange"
                else:
                    color = "tab:green"

                if nswaps:
                    base_swaps_np = np.array(base_swaps)
                    mean_base_swaps = base_swaps_np.mean(axis=0)
                    std_base_swaps = base_swaps_np.std(axis=0)

                    axes[rowindex][colindex].plot(range(len(mean_base_swaps)), mean_base_swaps, color=color)
                    axes[rowindex][colindex].fill_between(range(len(mean_base_swaps)), mean_base_swaps - std_base_swaps,
                                     mean_base_swaps + std_base_swaps, color=color,
                                     alpha=0.2)

                else:
                    base_reward_np = np.array(base_rewards)
                    mean_base_reward = base_reward_np.mean(axis=0)
                    std_base_reward = base_reward_np.std(axis=0)

                    axes[rowindex][colindex].plot(range(len(mean_base_reward)), mean_base_reward, color=color)
                    axes[rowindex][colindex].fill_between(range(len(mean_base_reward)), mean_base_reward - std_base_reward,
                                     mean_base_reward + std_base_reward, color=color,
                                     alpha=0.2)

                axes[rowindex][colindex].set_title(f"#hidden neurons {nhidden}, #layers {nlayers}, #processes {process}", fontsize=7, loc="left")

                if colindex == 2:
                    colindex = 0
                    rowindex += 1
                else:
                    colindex += 1

    fig.supxlabel("Episode", fontsize=7)
    newfilename = ""
    if nswaps:
        fig.supylabel("#swaps metric", fontsize=7)
        newfilename = "test_nswaps" if testruns else "train_nswaps"
    else:
        fig.supylabel("reward metric", fontsize=7)
        newfilename = "test_rewards" if testruns else "train_rewards"
    fig.legend(
        handles=[Line2D([0], [0], color=c, lw=2) for c in ["tab:red", "tab:orange", "tab:green"]],
        labels=["completion % < 25", "completion % < 50", "completion % > 50"],
    )
    fig.savefig(opt.info_path / (newfilename + "_hyperparams.png"), dpi=500)
    fig.show()
elif mode == "hyperparam_table":
    names = os.listdir(opt.info_path / "hyperparam_runs")

    hyperparam_nhidden = [16, 32, 64]
    hyperparam_nlayers = [6, 10, 15]
    hyperparam_processes = [4, 8, 16]

    testruns = False
    nswaps = True

    rowindex = 0
    colindex = 0

    nhid = []
    nlay = []
    nproc = []
    avg_nsteps_minus = []
    avg_nsteps = []
    avg_nsteps_plus = []
    avg_reward_minus = []
    avg_rewards = []
    avg_reward_plus = []
    completion = []

    for nhidden in hyperparam_nhidden:
        for nlayers in hyperparam_nlayers:
            for process in hyperparam_processes:
                search_string = "nh" + str(nhidden) + "_l" + str(nlayers) + "_p" + str(process)

                selected = [name for name in names if (search_string in name and ("pid") + str(process) not in name)]
                test_processes = [name for name in names if (search_string in name and ("pid") + str(process) in name)]

                if not testruns:
                    filenames = selected
                else:
                    filenames = test_processes

                percentages = []

                base_swaps = []
                base_rewards = []

                for name in filenames:
                    with open(opt.info_path / "hyperparam_runs" / name, "rb") as f:
                        current = pickle.load(f)

                    col1_nswaps = np.array([i['num_swaps'] for i in current[0].values()])
                    completions = np.array([i['complete'] for i in current[0].values()])
                    col1_nswaps = col1_nswaps[:50000]

                    base_swaps.append(col1_nswaps)

                    col1_reward = np.array([i['rewards'] for i in current[0].values()])
                    col1_reward = col1_reward[:50000]
                    completions = completions[:50000]

                    percentage = completions.mean() * 100
                    percentages.append(percentage)

                    base_rewards.append(col1_reward)

                completion_avg = statistics.mean(percentages)

                base_swaps_np = np.array(base_swaps)
                mean_base_swaps = base_swaps_np.mean()
                std_base_swaps = base_swaps_np.std()

                base_reward_np = np.array(base_rewards)
                mean_base_reward = base_reward_np.mean()
                std_base_reward = base_reward_np.std()

                nhid.append(nhidden)
                nlay.append(nlayers)
                nproc.append(process)

                avg_nsteps_minus.append(mean_base_swaps - std_base_swaps)
                avg_nsteps.append(mean_base_swaps)
                avg_nsteps_plus.append(mean_base_swaps + std_base_swaps)

                avg_reward_minus.append(mean_base_reward - std_base_reward)
                avg_rewards.append(mean_base_reward)
                avg_reward_plus.append(mean_base_reward + std_base_reward)

                completion.append(completion_avg)

    data = {"#neurons" : nhid, "#layers" : nlay, "#processes" : nproc, "#steps - sigma": avg_nsteps_minus, "#steps": avg_nsteps, "#steps + sigma": avg_nsteps_plus,
            "reward - sigma": avg_reward_minus, "reward" : avg_rewards, "reward + sigma": avg_reward_plus, "completion (%)": completion}
    pd.DataFrame.from_dict(data).to_csv(opt.info_path / ("hyperparameter_table" + ".csv"), index=False)

elif mode == "hyperparam2":
    names = os.listdir(opt.info_path / "hyperparam_epnum")

    nsteps = [[1e5, 5e5], [1e5, 1e6], [1e5, 2e6], [5e5, 5e5], [5e5, 1e6], [5e5, 2e6], [1e6, 5e5], [1e6, 1e6],
              [1e6, 2e6]]

    testruns = False
    nswaps = False

    fig, axes = plt.subplots(
        3, 3, figsize=(20, 20),
        sharex=True, sharey=True, layout="constrained",
    )

    rowindex = 0
    colindex = 0
    for nstep in nsteps:
        search_string = "col1_" + str(nstep[0]) + "_col2_" + str(nstep[1])

        selected = [name for name in names if (search_string in name and ("pid") + str(4) not in name)]
        test_processes = [name for name in names if (search_string in name and ("pid") + str(4) in name)]

        if not testruns:
            filenames = selected
        else:
            filenames = test_processes

        percentages = []

        base_swaps = []
        base_rewards = []

        for name in filenames:
            with open(opt.info_path / "hyperparam_epnum" / name, "rb") as f:
                current = pickle.load(f)

            if nswaps:
                col1_nswaps = movingWindow(
                    np.array([i['num_swaps'] for i in current[1].values()]))
                completions = np.array([i['complete'] for i in current[1].values()])
                col1_nswaps = col1_nswaps
                completions = completions

                percentage = completions.mean() * 100
                percentages.append(percentage)

                base_swaps.append(col1_nswaps)
            else:
                col1_reward = movingWindow(np.array([i['rewards'] for i in current[1].values()]))
                completions = np.array([i['complete'] for i in current[1].values()])
                col1_reward = col1_reward
                completions = completions

                percentage = completions.mean() * 100
                percentages.append(percentage)

                base_rewards.append(col1_reward)

        mn = statistics.mean(percentages)
        color = ""
        if mn < 25:
            color = "tab:red"
        elif mn < 50:
            color = "tab:orange"
        else:
            color = "tab:green"

        if nswaps:
            base_swaps_np = np.array(base_swaps)
            mean_base_swaps = base_swaps_np.mean(axis=0)
            std_base_swaps = base_swaps_np.std(axis=0)

            axes[rowindex][colindex].plot(range(len(mean_base_swaps)), mean_base_swaps, color=color)
            axes[rowindex][colindex].fill_between(range(len(mean_base_swaps)), mean_base_swaps - std_base_swaps,
                             mean_base_swaps + std_base_swaps, color=color,
                             alpha=0.2)

        else:
            base_reward_np = np.array(base_rewards)
            mean_base_reward = base_reward_np.mean(axis=0)
            std_base_reward = base_reward_np.std(axis=0)

            axes[rowindex][colindex].plot(range(len(mean_base_reward)), mean_base_reward, color=color)
            axes[rowindex][colindex].fill_between(range(len(mean_base_reward)), mean_base_reward - std_base_reward,
                             mean_base_reward + std_base_reward, color=color,
                             alpha=0.2)

        axes[rowindex][colindex].set_title(f"prog nn {nstep[0]} -> {nstep[1]} steps", fontsize=7, loc="left")

        if colindex == 2:
            colindex = 0
            rowindex += 1
        else:
            colindex += 1

    fig.supxlabel("Episode", fontsize=7)
    newfilename = ""
    if nswaps:
        fig.supylabel("#swaps metric", fontsize=7)
        newfilename = "test_nswaps" if testruns else "train_nswaps"
    else:
        fig.supylabel("reward metric", fontsize=7)
        newfilename = "test_rewards" if testruns else "train_rewards"
    fig.legend(
        handles=[Line2D([0], [0], color=c, lw=2) for c in ["tab:red", "tab:orange", "tab:green"]],
        labels=["completion % < 25", "completion % < 50", "completion % > 50"],
    )
    fig.savefig(opt.info_path / (newfilename + "_hyperparams_2.png"), dpi=500)
    fig.show()
elif mode == "hyperparam2_table":
    names = os.listdir(opt.info_path / "hyperparam_epnum")

    nsteps = [[1e5, 5e5], [1e5, 1e6], [1e5, 2e6], [5e5, 5e5], [5e5, 1e6], [5e5, 2e6], [1e6, 5e5], [1e6, 1e6],
              [1e6, 2e6]]

    testruns = False
    nswaps = True

    rowindex = 0
    colindex = 0

    steps_col1 = []
    steps_col2 = []
    avg_nsteps = []
    std_nsteps = []
    avg_rewards = []
    std_rewards = []
    completion = []

    for nstep in nsteps:
        search_string = "col1_" + str(nstep[0]) + "_col2_" + str(nstep[1])

        selected = [name for name in names if (search_string in name and ("pid") + str(4) not in name)]
        test_processes = [name for name in names if (search_string in name and ("pid") + str(4) in name)]

        if not testruns:
            filenames = selected
        else:
            filenames = test_processes

        percentages = []

        base_swaps = []
        base_rewards = []

        for name in filenames:
            with open(opt.info_path / "hyperparam_epnum" / name, "rb") as f:
                current = pickle.load(f)

            col1_nswaps = np.array([i['num_swaps'] for i in current[1].values()])
            completions = np.array([i['complete'] for i in current[1].values()])
            col1_nswaps = col1_nswaps

            base_swaps.append(col1_nswaps)

            col1_reward = np.array([i['rewards'] for i in current[1].values()])
            col1_reward = col1_reward
            completions = completions

            percentage = completions.mean() * 100
            percentages.append(percentage)

            base_rewards.append(col1_reward)

        completion_avg = statistics.mean(percentages)

        base_swaps_np = np.array(base_swaps)
        mean_base_swaps = base_swaps_np.mean()
        std_base_swaps = base_swaps_np.std()

        base_reward_np = np.array(base_rewards)
        mean_base_reward = base_reward_np.mean()
        std_base_reward = base_reward_np.std()

        steps_col1.append(nstep[0])
        steps_col2.append(nstep[1])

        avg_nsteps.append(mean_base_swaps)
        std_nsteps.append(std_base_swaps)

        avg_rewards.append(mean_base_reward)
        std_rewards.append(std_base_reward)

        completion.append(completion_avg)

    data = {"#steps col 1" : steps_col1, "#steps col 2" : steps_col2, "#swaps": avg_nsteps, "std. dev. #swaps": std_nsteps,
            "reward" : avg_rewards, "std. dev. reward": std_rewards, "completion (%)": completion}
    pd.DataFrame.from_dict(data).to_csv(opt.info_path / ("prog_hyperparameter_table" + ".csv"), index=False)
elif mode == "final_table<3":
    names = os.listdir(opt.info_path)

    search_strings = ["PNN_8_16_32q", "BASELINE_PNN_8_16_32q"]

    avg_nsteps1 = []
    avg_nsteps2 = []
    avg_nsteps3 = []
    avg_nsteps4 = []
    avg_nsteps5 = []

    best_nsteps1 = []
    best_nsteps2 = []
    best_nsteps3 = []
    best_nsteps4 = []
    best_nsteps5 = []

    avg_rewards1 = []
    avg_rewards2 = []
    avg_rewards3 = []
    avg_rewards4 = []
    avg_rewards5 = []

    best_rewards1 = []
    best_rewards2 = []
    best_rewards3 = []
    best_rewards4 = []
    best_rewards5 = []

    avg_completions1 = []
    avg_completions2 = []
    avg_completions3 = []
    avg_completions4 = []
    avg_completions5 = []

    best_completions1 = []
    best_completions2 = []
    best_completions3 = []
    best_completions4 = []
    best_completions5 = []

    for search_string in search_strings:
        selected = [name for name in names if (search_string in name and ("pid") + str(4) not in name)]

        nswaps_first_10k = []
        nswaps_second_10k = []
        nswaps_third_10k = []
        nswaps_fourth_10k = []
        nswaps_fifth_10k = []

        rewards_first_10k = []
        rewards_second_10k = []
        rewards_third_10k = []
        rewards_fourth_10k = []
        rewards_fifth_10k = []

        completes_first_10k = []
        completes_second_10k = []
        completes_third_10k = []
        completes_fourth_10k = []
        completes_fifth_10k = []

        for name in selected:
            with open(opt.info_path / name, "rb") as f:
                current = pickle.load(f)
            colunm = 2
            if "BASELINE" in name:
                colunm = 0
            col1_nswaps = np.array([i['num_swaps'] for i in current[colunm].values()])
            completions = np.array([i['complete'] for i in current[colunm].values()])
            col1_reward = np.array([i['rewards'] for i in current[colunm].values()])

            const = len(col1_reward) // 10

            #print(len(col1_nswaps))

            nswaps_first_10k.append(np.array(col1_nswaps[:const]).mean())
            nswaps_second_10k.append(np.array(col1_nswaps[:2*const]).mean())
            nswaps_third_10k.append(np.array(col1_nswaps[:3*const]).mean())
            nswaps_fourth_10k.append(np.array(col1_nswaps[:4*const]).mean())
            nswaps_fifth_10k.append(np.array(col1_nswaps[:5*const]).mean())

            rewards_first_10k.append(np.array(col1_reward[:const]).mean())
            rewards_second_10k.append(np.array(col1_reward[:2 * const]).mean())
            rewards_third_10k.append(np.array(col1_reward[:3 * const]).mean())
            rewards_fourth_10k.append(np.array(col1_reward[:4 * const]).mean())
            rewards_fifth_10k.append(np.array(col1_reward[:5 * const]).mean())

            completes_first_10k.append(np.array(completions[:const]).mean() * 100)
            completes_second_10k.append(np.array(completions[:2*const]).mean() * 100)
            completes_third_10k.append(np.array(completions[:3*const]).mean() * 100)
            completes_fourth_10k.append(np.array(completions[:4*const]).mean() * 100)
            completes_fifth_10k.append(np.array(completions[:5*const]).mean() * 100)



        avg_nsteps1.append(np.array(nswaps_first_10k).mean())
        best_nsteps1.append(min(nswaps_first_10k))
        avg_nsteps2.append(np.array(nswaps_second_10k).mean())
        best_nsteps2.append(min(nswaps_second_10k))
        avg_nsteps3.append(np.array(nswaps_third_10k).mean())
        best_nsteps3.append(min(nswaps_third_10k))
        avg_nsteps4.append(np.array(nswaps_fourth_10k).mean())
        best_nsteps4.append(min(nswaps_fourth_10k))
        avg_nsteps5.append(np.array(nswaps_fifth_10k).mean())
        best_nsteps5.append(min(nswaps_fifth_10k))

        avg_rewards1.append(np.array(rewards_first_10k).mean())
        best_rewards1.append(max(rewards_first_10k))
        avg_rewards2.append(np.array(rewards_second_10k).mean())
        best_rewards2.append(max(rewards_second_10k))
        avg_rewards3.append(np.array(rewards_third_10k).mean())
        best_rewards3.append(max(rewards_third_10k))
        avg_rewards4.append(np.array(rewards_fourth_10k).mean())
        best_rewards4.append(max(rewards_fourth_10k))
        avg_rewards5.append(np.array(rewards_fifth_10k).mean())
        best_rewards5.append(max(rewards_fifth_10k))

        avg_completions1.append(np.array(completes_first_10k).mean())
        best_completions1.append(max(completes_first_10k))
        avg_completions2.append(np.array(completes_second_10k).mean())
        best_completions2.append(max(completes_second_10k))
        avg_completions3.append(np.array(completes_third_10k).mean())
        best_completions3.append(max(completes_third_10k))
        avg_completions4.append(np.array(completes_fourth_10k).mean())
        best_completions4.append(max(completes_fourth_10k))
        avg_completions5.append(np.array(completes_fifth_10k).mean())
        best_completions5.append(max(completes_fifth_10k))


    data = {"problem" : search_strings, "average_s1" : avg_nsteps1, "best_s1" : best_nsteps1, "average_r1" : avg_rewards1, "best_r1": best_rewards1,
            "average_c1" : avg_completions1, "best_c1" : best_completions1,
            "average_s2" : avg_nsteps2, "best_s2" : best_nsteps2, "average_r2" : avg_rewards2, "best_r2": best_rewards2,
            "average_c2": avg_completions2, "best_c2": best_completions2,
            "average_s3": avg_nsteps3, "best_s3": best_nsteps3, "average_r3" : avg_rewards3, "best_r3": best_rewards3,
            "average_c3": avg_completions3, "best_c3": best_completions3,
            "average_s4": avg_nsteps4, "best_s4": best_nsteps4, "average_r4" : avg_rewards4, "best_r4": best_rewards4,
            "average_c4": avg_completions4, "best_c4": best_completions4,
            "average_s5": avg_nsteps5, "best_s5": best_nsteps5, "average_r5" : avg_rewards5, "best_r5": best_rewards5,
            "average_c5": avg_completions5, "best_c5": best_completions5,
            }
    pd.DataFrame.from_dict(data).to_csv(opt.info_path / ("trial" + ".csv"), index=False)

