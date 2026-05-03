import pickle
import matplotlib.pyplot as plt
import numpy as np

from common.params import Parameters

opt = Parameters()

with open(opt.info_path / 'noisy_noiseless_train2.pkl', 'rb') as f:
    train_r1_noisy_noiseless = pickle.load(f)
with open(opt.info_path / 'noisy_noiseless_test2.pkl', 'rb') as f:
    test_r1_noisy_noiseless = pickle.load(f) # run 1 of noisy -> noiseless

with open(opt.info_path / 'noisy_noiseless_train_run2.pkl', 'rb') as f:
    train_r2_noisy_noiseless = pickle.load(f)
with open(opt.info_path / 'noisy_noiseless_test_run2.pkl', 'rb') as f:
    test_r2_noisy_noiseless = pickle.load(f) # run 2 of noisy -> noiseless

with open(opt.info_path / 'noiseless_noisy_train.pkl', 'rb') as f:
    train_r1_noiseless_noisy = pickle.load(f)
with open(opt.info_path / 'noiseless_noisy_test.pkl', 'rb') as f:
    test_r1_noiseless_noisy = pickle.load(f) # run 1 of noiseless -> noisy

with open(opt.info_path / 'noiseless_noisy_train_run2.pkl', 'rb') as f:
    train_r2_noiseless_noisy = pickle.load(f)
with open(opt.info_path / 'noiseless_noisy_test_run2.pkl', 'rb') as f:
    test_r2_noiseless_noisy = pickle.load(f) # run 2 of noiseless -> noisy

# noisy performance 1 col vs 2 col
col1_noisy_losses_r1 = np.array([i['loss'] for i in train_r1_noisy_noiseless[0].values()])
col1_noisy_losses_r2 = np.array([j['loss'] for j in train_r2_noisy_noiseless[0].values()])
col2_noisy_losses_r1 = np.array([i['loss'] for i in train_r1_noiseless_noisy[1].values()])
col2_noisy_losses_r2 = np.array([j['loss'] for j in train_r2_noiseless_noisy[1].values()])

col1_noisy_rewards_r1 = np.array([i['rewards'] for i in train_r1_noisy_noiseless[0].values()])
col1_noisy_rewards_r2 = np.array([j['rewards'] for j in train_r2_noisy_noiseless[0].values()])
col2_noisy_rewards_r1 = np.array([i['rewards'] for i in train_r1_noiseless_noisy[1].values()])
col2_noisy_rewards_r2 = np.array([j['rewards'] for j in train_r2_noiseless_noisy[1].values()])

col1_noisy_test = np.array([(i['reward'] + j['reward'])/ 2.0 for (i, j) in zip(test_r1_noisy_noiseless[0].values(), test_r2_noisy_noiseless[0].values())])
col2_noisy_test = np.array([(i['reward'] + j['reward'])/ 2.0 for (i, j) in zip(test_r1_noisy_noiseless[1].values(), test_r2_noiseless_noisy[1].values())])

# noiseless performance 1 col vs 2 col
col1_noiseless_losses = np.array([(i['loss'] + j['loss'])/ 2.0 for (i, j) in zip(train_r1_noiseless_noisy[0].values(), train_r2_noiseless_noisy[0].values())])
col2_noiseless_losses = np.array([(i['loss'] + j['loss'])/ 2.0 for (i, j) in zip(train_r1_noisy_noiseless[1].values(), train_r2_noisy_noiseless[1].values())])

col1_noiseless_rewards_r1 = np.array([i['rewards'] for i in train_r1_noiseless_noisy[0].values()])
col1_noiseless_rewards_r2 = np.array([j['rewards'] for j in train_r2_noiseless_noisy[0].values()])
col2_noiseless_rewards_r1 = np.array([i['rewards'] for i in train_r1_noisy_noiseless[1].values()])
col2_noiseless_rewards_r2 = np.array(j['rewards'] for j in train_r2_noisy_noiseless[1].values())

col1_noiseless_test = np.array([(i['reward'] + j['reward'])/ 2.0 for (i, j) in zip(test_r1_noiseless_noisy[0].values(), test_r2_noiseless_noisy[0].values())])[-1000:]
col2_noiseless_test = np.array([(i['reward'] + j['reward'])/ 2.0 for (i, j) in zip(test_r1_noisy_noiseless[1].values(), test_r2_noisy_noiseless[1].values())])[-1000:]

# noisy train reward info
col1_noisy_wins_r1 = len((col1_noisy_rewards_r1[np.where(col1_noisy_rewards_r1 == 1)]))
col1_noisy_draws_r1 = len((col1_noisy_rewards_r1[np.where(col1_noisy_rewards_r1 == 0)]))
col1_noisy_loss_r1 = len((col1_noisy_rewards_r1[np.where(col1_noisy_rewards_r1 == -1)]))
col1_noisy_wins_r2 = len((col1_noisy_rewards_r2[np.where(col1_noisy_rewards_r2 == 1)]))
col1_noisy_draws_r2 = len((col1_noisy_rewards_r2[np.where(col1_noisy_rewards_r2 == 0)]))
col1_noisy_loss_r2 = len((col1_noisy_rewards_r2[np.where(col1_noisy_rewards_r2 == -1)]))
col2_noisy_wins_r1 = len((col2_noisy_rewards_r1[np.where(col2_noisy_rewards_r1 == 1)]))
col2_noisy_draws_r1 = len((col2_noisy_rewards_r1[np.where(col2_noisy_rewards_r1 == 0)]))
col2_noisy_loss_r1 = len((col2_noisy_rewards_r1[np.where(col2_noisy_rewards_r1 == -1)]))
col2_noisy_wins_r2 = len((col2_noisy_rewards_r2[np.where(col2_noisy_rewards_r2 == 1)]))
col2_noisy_draws_r2 = len((col2_noisy_rewards_r2[np.where(col2_noisy_rewards_r2 == 0)]))
col2_noisy_loss_r2 = len((col2_noisy_rewards_r2[np.where(col2_noisy_rewards_r2 == -1)]))

x = ['NN 1', 'NN 2', 'Prog 1', 'Prog 2']
wins = [col1_noisy_wins_r1, col1_noisy_wins_r2, col2_noisy_wins_r1, col2_noisy_wins_r2]
draws = [col1_noisy_draws_r1, col1_noisy_draws_r2, col2_noisy_draws_r1, col2_noisy_draws_r2]
loses = [col1_noisy_loss_r1, col1_noisy_loss_r2, col2_noisy_loss_r1, col2_noisy_loss_r2]

labels = ['Wins', 'Draws', 'Losses']
c1_r1 = np.array([col1_noisy_wins_r1, col1_noisy_draws_r1, col1_noisy_loss_r1])
c1_r2 = np.array([col1_noisy_wins_r2, col1_noisy_draws_r2, col1_noisy_loss_r2])
c2_r1 = np.array([col2_noisy_wins_r1, col2_noisy_draws_r1, col2_noisy_loss_r1])
c2_r2 = np.array([col2_noisy_wins_r2, col2_noisy_draws_r2, col2_noisy_loss_r2])

# noiseless train rewards
col1_noiseless_wins_r1 = len((col1_noiseless_rewards_r1[np.where(col1_noiseless_rewards_r1 == 1)]))
col1_noiseless_draws_r1 = len((col1_noiseless_rewards_r1[np.where(col1_noiseless_rewards_r1 == 0)]))
col1_noiseless_loss_r1 = len((col1_noiseless_rewards_r1[np.where(col1_noiseless_rewards_r1 == -1)]))
col1_noiseless_wins_r2 = len((col1_noiseless_rewards_r2[np.where(col1_noiseless_rewards_r2 == 1)]))
col1_noiseless_draws_r2 = len((col1_noiseless_rewards_r2[np.where(col1_noiseless_rewards_r2 == 0)]))
col1_noiseless_loss_r2 = len((col1_noiseless_rewards_r2[np.where(col1_noiseless_rewards_r2 == -1)]))
col2_noiseless_wins_r1 = len((col2_noiseless_rewards_r1[np.where(col2_noiseless_rewards_r1 == 1)]))
col2_noiseless_draws_r1 = len((col2_noiseless_rewards_r1[np.where(col2_noiseless_rewards_r1 == 0)]))
col2_noiseless_loss_r1 = len((col2_noiseless_rewards_r1[np.where(col2_noiseless_rewards_r1 == -1)]))
#col2_noiseless_wins_r2 = len((col2_noiseless_rewards_r2[np.where(col2_noiseless_rewards_r2 == 1)]))
#col2_noiseless_draws_r2 = len((col2_noiseless_rewards_r2[np.where(col2_noiseless_rewards_r2 == 0)]))
#col2_noiseless_loss_r2 = len((col2_noiseless_rewards_r2[np.where(col2_noiseless_rewards_r2 == -1)]))

nc1_r1 = np.array([col1_noiseless_wins_r1, col1_noiseless_draws_r1, col1_noiseless_loss_r1])
nc2_r1 = np.array([col2_noiseless_wins_r1, col2_noiseless_draws_r1, col2_noiseless_loss_r1])

print(nc1_r1.sum())
print(nc2_r1.sum())

fig, ax = plt.subplots(figsize=(10, 6))

w, x = 0.4, np.arange(len(labels))
ax.bar(x - w/2, nc1_r1, width=0.3, label='NN', color='b')
ax.bar(x + w/2, nc2_r1, width=0.3, label='Prog NN', color='r')
ax.legend()
plt.xticks(x, labels)
plt.ylabel('count')

pie_ax = fig.add_axes([0.1, 0.5, 0.3, 0.3])
pie_ax.pie(nc1_r1 + nc2_r1, labels=labels, radius=1, startangle=90, wedgeprops=dict(width=0.3, edgecolor='w'))
arr = np.array(list(zip(nc1_r1, nc2_r1)))
inner_colors = ['b', 'r', 'b', 'r', 'b', 'r']
pie_ax.pie(arr.flatten(), radius=0.7, startangle=90, colors=inner_colors, wedgeprops=dict(width=0.3, edgecolor='w'))

#ax[0, 1].pie(c1_r2, labels=labels, startangle=90, autopct='%1.1f%%')
#ax[0, 1].set_title('NN Run 2')

plt.suptitle("Noisy -> Noiseless experiment (Train)")
plt.savefig(opt.info_path / 'win_draw_loss_noiseless.png', dpi=300)
plt.savefig(opt.info_path / 'win_draw_loss_noiseless.pdf', dpi=300)
plt.tight_layout()
plt.show()

"""
ax[0, 0].bar(x, wins)
ax[0, 0].set_title('Win Distribution')

ax[0, 1].bar(x, draws)
ax[0, 1].set_title('Draw Distribution')

ax[1, 0].bar(x, loses)
ax[1, 0].set_title('Loss Distribution')

plt.suptitle("Noisy Pong Train rewards")
plt.tight_layout()
plt.show()
"""







"""
plt.plot(range(len(col1_noiseless_rewards)), col1_noiseless_rewards, '.', color='blue', label='NN')
plt.plot(range(len(col2_noiseless_rewards)), col2_noiseless_rewards, 'x', color='red', label='Prog NN')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Test Reward  (last 1000 eps)')
plt.legend()
plt.tight_layout()
#plt.savefig(opt.info_path / 'noiseless_test_1000eps.png', dpi=300)
#plt.savefig(opt.info_path / 'noiseless_test_1000eps.pdf', dpi=300)
plt.show()
"""
