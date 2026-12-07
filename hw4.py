import math
import random

import matplotlib.pyplot as plt

PROBABILITIES = {
    1: 0.62,
    2: 0.70,
    3: 0.50,
}


def pull(arm):
    return int(random.random() < PROBABILITIES[arm])


def warmup():
    return {arm: [pull(arm), 1] for arm in PROBABILITIES}


def _success_rate(state, arm):
    successes, trials = state[arm]
    return successes / trials


def epsilon_greedy(epsilon, n_trials=100, seed=1):
    random.seed(seed)
    state = warmup()
    total_reward = 0
    cumulative_reward = []

    for _ in range(n_trials):
        if random.random() < (1 - epsilon):
            arm = max(state, key=lambda a: _success_rate(state, a))
        else:
            arm = random.choice(list(PROBABILITIES))

        success = pull(arm)
        total_reward += success
        cumulative_reward.append(total_reward)
        state[arm][0] += success
        state[arm][1] += 1

    return state, total_reward, cumulative_reward


def ucb(alpha=2, n_trials=100, seed=1):
    random.seed(seed)
    state = warmup()
    total_reward = 0
    cumulative_reward = []
    total_pulls = sum(trials for _, trials in state.values())

    for _ in range(n_trials):
        arm = max(
            state,
            key=lambda a: _success_rate(state, a)
            + alpha * math.sqrt(math.log(total_pulls) / state[a][1]),
        )

        success = pull(arm)
        total_reward += success
        cumulative_reward.append(total_reward)
        state[arm][0] += success
        state[arm][1] += 1
        total_pulls += 1

    return state, total_reward, cumulative_reward


def thompson_sampling(n_trials=100, seed=1):
    random.seed(seed)
    state = warmup()
    total_reward = 0
    cumulative_reward = []

    for _ in range(n_trials):
        samples = {}
        for arm in PROBABILITIES:
            successes, trials = state[arm]
            failures = trials - successes
            samples[arm] = random.betavariate(1 + successes, 1 + failures)

        arm = max(samples, key=samples.get)

        success = pull(arm)
        total_reward += success
        cumulative_reward.append(total_reward)
        state[arm][0] += success
        state[arm][1] += 1

    return state, total_reward, cumulative_reward


def plot_results(results, filename="hw4_cumulative_reward.png"):
    plt.figure()
    for label, cumulative in results.items():
        plt.plot(range(1, len(cumulative) + 1), cumulative, label=label)
    plt.xlabel("Decision epoch (after warm-up)")
    plt.ylabel("Cumulative attended appointments")
    plt.title("Cumulative reward: epsilon-greedy, UCB, and Thompson Sampling")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()

def average_score_table(horizons=(25, 100, 1000, 10000, 100000), seeds=range(1, 101)):
    """Average total reward over seeds, for each method and horizon.

    Rows are the 5 methods, columns are horizons n in `horizons`.
    Each entry is the mean total attended appointments over `seeds`
    (default seeds 1-100) in n epochs after warm-up.
    """
    seeds = list(seeds)
    methods = [
        ("epsilon-greedy (eps=0)", lambda n, seed: epsilon_greedy(0, n_trials=n, seed=seed)),
        ("epsilon-greedy (eps=0.25)", lambda n, seed: epsilon_greedy(0.25, n_trials=n, seed=seed)),
        ("epsilon-greedy (eps=0.75)", lambda n, seed: epsilon_greedy(0.75, n_trials=n, seed=seed)),
        ("UCB (alpha=2)", lambda n, seed: ucb(alpha=2, n_trials=n, seed=seed)),
        ("Thompson Sampling", lambda n, seed: thompson_sampling(n_trials=n, seed=seed)),
    ]

    max_n = max(horizons)
    sums = {label: {n: 0.0 for n in horizons} for label, _ in methods}

    for seed in seeds:
        for label, func in methods:
            _, _, cumulative = func(max_n, seed)
            for n in horizons:
                sums[label][n] += cumulative[n - 1]
        print(f"seed {seed} done", flush=True)

    averages = {
        label: {n: sums[label][n] / len(seeds) for n in horizons}
        for label, _ in methods
    }

    print()
    print(f"{'Method':<30}" + "".join(f"{n:>12}" for n in horizons))
    print("-" * (30 + 12 * len(horizons)))
    for label, _ in methods:
        print(
            f"{label:<30}"
            + "".join(f"{averages[label][n]:12.2f}" for n in horizons)
        )
    return averages

average_score_table()

# seed = 1
# n_trials = 100

# runs = {
#     "epsilon-greedy (eps=0)": epsilon_greedy(0, n_trials=n_trials, seed=seed),
#     "epsilon-greedy (eps=0.25)": epsilon_greedy(0.25, n_trials=n_trials, seed=seed),
#     "epsilon-greedy (eps=0.75)": epsilon_greedy(0.75, n_trials=n_trials, seed=seed),
#     "UCB (alpha=2)": ucb(alpha=2, n_trials=n_trials, seed=seed),
#     "Thompson Sampling": thompson_sampling(n_trials=n_trials, seed=seed),
# }

# results_for_plot = {}
# for label, (state, total_reward, cumulative_reward) in runs.items():
#     print(f"{label}: state={state}, total_reward={total_reward}")
#     results_for_plot[label] = cumulative_reward

# plot_results(results_for_plot, filename = 'hw4_seed1.png')

