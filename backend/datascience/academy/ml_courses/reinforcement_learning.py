"""Course 53: Reinforcement Learning and Decision Intelligence.

See ``datascience.academy.ml_courses`` for the lesson format. The code
snippets below are shown in the lessons and executed by the tests, so they
must stay short, offline and deterministic.
"""

from __future__ import annotations

_CODE_RETURNS = '''import numpy as np

def discounted_return(rewards, gamma):
    """G_0 computed backwards with G_t = r_(t+1) + gamma * G_(t+1)."""
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
    return G

steady = [1.0] * 10              # +1 on each of 10 steps, then the episode ends
delayed = [0.0] * 29 + [20.0]    # nothing for 29 steps, then +20 on step 30
for gamma in (0.9, 0.95, 0.99):
    a, b = discounted_return(steady, gamma), discounted_return(delayed, gamma)
    better = "steady" if a > b else "delayed"
    print(f"gamma {gamma}: steady {a:6.3f}  delayed {b:6.3f}  -> prefers {better}  (horizon 1/(1-gamma) = {1 / (1 - gamma):.0f} steps)")

# The discount at which the two plans are worth the same, by bisection
low, high = 0.9, 0.99
for _ in range(60):
    mid = (low + high) / 2
    if discounted_return(steady, mid) > discounted_return(delayed, mid):
        low = mid
    else:
        high = mid
print(f"break-even discount: {mid:.4f}")
'''

_CODE_MDP = '''import math
import numpy as np

def step(s, force, tau=0.02):
    """Cart-pole Euler step with the Gymnasium CartPole-v1 constants; s = (x, x_dot, theta, theta_dot)."""
    x, xd, th, thd = s
    sin, cos = math.sin(th), math.cos(th)
    temp = (force + 0.05 * thd ** 2 * sin) / 1.1
    thacc = (9.8 * sin - cos * temp) / (0.5 * (4 / 3 - 0.1 * cos ** 2 / 1.1))
    xacc = temp - 0.05 * thacc * cos / 1.1
    return (x + tau * xd, xd + tau * xacc, th + tau * thd, thd + tau * thacc)

rng = np.random.default_rng(0)
rows = []                        # (theta_prev, theta_now, theta_dot_now, theta_next)
for episode in range(200):
    s, prev = tuple(rng.uniform(-0.05, 0.05, 4)), None
    for t in range(200):
        nxt = step(s, rng.choice([-10.0, 10.0]))
        if prev is not None:
            rows.append((prev[2], s[2], s[3], nxt[2]))
        prev, s = s, nxt
        if abs(s[2]) > 0.2095 or abs(s[0]) > 2.4:
            break
data = np.array(rows)
y = data[:, 3]
for name, cols in [("theta now", [1]), ("theta now and before", [0, 1]), ("theta and theta_dot now", [1, 2])]:
    X = np.column_stack([data[:, cols], np.ones(len(y))])
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    rmse = np.sqrt(np.mean((X @ w - y) ** 2))
    print(f"predict next theta from {name:24s}: RMSE {rmse:.2e} rad")
print(f"{len(y)} transitions; spread of next theta: {y.std():.3f} rad")
'''

_CODE_BELLMAN = '''import numpy as np

rng = np.random.default_rng(1)
n_states, n_actions, gamma = 5, 2, 0.9
P = rng.dirichlet(np.ones(n_states), size=(n_states, n_actions))   # P[s, a, s']
R = rng.normal(size=(n_states, n_actions))                          # expected reward R[s, a]
pi = np.full((n_states, n_actions), 0.5)                             # the uniformly random policy

# Bellman expectation equation as a linear system: V = R_pi + gamma * P_pi V
P_pi = np.einsum("sa,sat->st", pi, P)
R_pi = (pi * R).sum(axis=1)
V_exact = np.linalg.solve(np.eye(n_states) - gamma * P_pi, R_pi)

# The same values by repeated backups (iterative policy evaluation)
V, sweeps = np.zeros(n_states), 0
while True:
    V_new = R_pi + gamma * P_pi @ V
    sweeps += 1
    if np.max(np.abs(V_new - V)) < 1e-10:
        break
    V = V_new
Q = R + gamma * P @ V_exact                                          # Q[s, a] from V
print("V exact     :", np.round(V_exact, 4))
print("V iterative :", np.round(V_new, 4), f"after {sweeps} sweeps")
print("max |V - sum_a pi Q| =", f"{np.max(np.abs(V_exact - (pi * Q).sum(axis=1))):.1e}")
print("greedy improvement picks actions", Q.argmax(axis=1), "with Q gaps", np.round(np.abs(Q[:, 0] - Q[:, 1]), 3))
'''

_CODE_DP = '''import numpy as np

# 10 cells, goal in cell 9; a move succeeds with prob. 0.8, else slips the other way; -1 per step
n, gamma = 10, 0.95
P, R = np.zeros((n, 2, n)), np.full((n, 2), -1.0)
for s in range(n):
    for a, d in enumerate((-1, +1)):
        if s == n - 1:
            P[s, a, s], R[s, a] = 1.0, 0.0                # the goal is absorbing and free
            continue
        P[s, a, min(max(s + d, 0), n - 1)] += 0.8
        P[s, a, min(max(s - d, 0), n - 1)] += 0.2

def evaluate(policy):
    P_pi, R_pi = P[np.arange(n), policy], R[np.arange(n), policy]
    return np.linalg.solve(np.eye(n) - gamma * P_pi, R_pi)

policy, rounds = np.zeros(n, dtype=int), 0                # policy iteration from "always left"
while True:
    V = evaluate(policy)
    better, rounds = (R + gamma * P @ V).argmax(axis=1), rounds + 1
    if np.array_equal(better, policy):
        break
    policy = better
V_vi, sweeps = np.zeros(n), 0                             # value iteration from V = 0
while True:
    V_next, sweeps = (R + gamma * P @ V_vi).max(axis=1), sweeps + 1
    if np.max(np.abs(V_next - V_vi)) < 1e-8:
        break
    V_vi = V_next
print(f"policy iteration: {rounds} evaluations; value iteration: {sweeps} sweeps")
print("same values:", np.allclose(V, V_next, atol=1e-6), "| V*:", np.round(V, 2))
'''

_CODE_MC = '''import numpy as np

# Episodes of 5 steps. Each step the agent picks action 1 ("good", reward 1) or 0 (reward 0).
# Behaviour policy b: action 1 with probability 0.5. Target policy pi: action 1 with probability 0.9.
T, b1, pi1 = 5, 0.5, 0.9
true_value = T * pi1                                       # expected return under pi: 4.5
rng = np.random.default_rng(0)

def estimates(n_episodes):
    actions = rng.random((n_episodes, T)) < b1             # logged by the behaviour policy
    returns = actions.sum(axis=1).astype(float)
    ratio = np.where(actions, pi1 / b1, (1 - pi1) / (1 - b1)).prod(axis=1)
    ordinary = np.mean(ratio * returns)
    weighted = np.sum(ratio * returns) / np.sum(ratio)
    return ordinary, weighted

runs = np.array([estimates(20) for _ in range(5000)])     # 5000 repetitions of a 20-episode log
for name, column in (("ordinary IS", 0), ("weighted IS", 1)):
    values = runs[:, column]
    print(f"{name}: mean {values.mean():.3f} (true {true_value}, standard error {values.std() / np.sqrt(len(values)):.3f}), "
          f"std of one estimate {values.std():.3f}")
print(f"largest ratio in one episode: {(pi1 / b1) ** T:.1f}; smallest: {((1 - pi1) / (1 - b1)) ** T:.5f}")
'''

_CODE_TD = '''import numpy as np

# Five-state random walk: start in the middle (state 2); step left or right with probability 1/2.
# Leaving on the right pays +1, on the left 0. True values: 1/6, 2/6, ..., 5/6 (gamma = 1).
true_v = np.arange(1, 6) / 6

def run(method, alpha, episodes=100, seed=0):
    rng = np.random.default_rng(seed)
    V = np.full(5, 0.5)
    for _ in range(episodes):
        s, visited = 2, []
        while 0 <= s <= 4:
            s_next = s + (1 if rng.random() < 0.5 else -1)
            r = 1.0 if s_next == 5 else 0.0
            if method == "TD(0)":
                target = r + (V[s_next] if 0 <= s_next <= 4 else 0.0)
                V[s] += alpha * (target - V[s])
            visited.append(s)
            s = s_next
        if method == "Monte Carlo":                        # every return equals the final reward r
            for v in visited:
                V[v] += alpha * (r - V[v])
    return np.sqrt(np.mean((V - true_v) ** 2))

for method, alpha in (("TD(0)", 0.05), ("TD(0)", 0.15), ("Monte Carlo", 0.01), ("Monte Carlo", 0.03)):
    errors = [run(method, alpha, seed=seed) for seed in range(100)]
    print(f"{method:11s} alpha {alpha:.2f}: RMS error after 100 episodes {np.mean(errors):.3f}")
'''

_CODE_QSARSA = '''import numpy as np

ROWS, COLS, START, GOAL = 4, 12, (3, 0), (3, 11)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]                     # up, right, down, left

def step(cell, a):
    r, c = min(max(cell[0] + MOVES[a][0], 0), ROWS - 1), min(max(cell[1] + MOVES[a][1], 0), COLS - 1)
    return (START, -100.0) if r == 3 and 1 <= c <= 10 else ((r, c), -1.0)   # the cliff sends you back

def train(method, seed, episodes=500, alpha=0.5, eps=0.1):
    rng, Q, returns, falls = np.random.default_rng(seed), np.zeros((ROWS, COLS, 4)), [], 0
    act = lambda c: int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[c]))
    for episode in range(episodes):
        cell, a, total = START, act(START), 0.0
        while cell != GOAL:
            nxt, reward = step(cell, a); a2 = act(nxt); total += reward
            falls += reward == -100 and episode >= episodes - 100
            bootstrap = 0.0 if nxt == GOAL else (Q[nxt].max() if method == "Q-learning" else Q[nxt][a2])
            Q[cell][a] += alpha * (reward + bootstrap - Q[cell][a])       # gamma = 1
            cell, a = nxt, a2
        returns.append(total)
    cell, path = START, 0                                       # follow the greedy policy
    while cell != GOAL and path < 40:
        cell, path = step(cell, int(np.argmax(Q[cell])))[0], path + 1
    return np.mean(returns[-100:]), falls / 100, path if cell == GOAL else "stuck"

for method in ("Q-learning", "SARSA"):
    runs = [train(method, seed) for seed in range(5)]
    print(f"{method:10s}: return while exploring {np.mean([r[0] for r in runs]):6.1f}, cliff falls per episode "
          f"{np.mean([r[1] for r in runs]):.2f}, greedy path lengths {[r[2] for r in runs]}")
'''

_CODE_FA = '''import numpy as np

# Baird's counterexample (Sutton and Barto, Example 11.1): 7 states, 8 weights, all rewards 0,
# so the true value of every state is 0 and w = 0 represents it exactly.
X = np.zeros((7, 8))
for s in range(6):
    X[s, s], X[s, 7] = 2.0, 1.0        # upper states: v(s) = 2 w_s + w_8
X[6, 6], X[6, 7] = 1.0, 2.0            # lower state:  v(7) = w_7 + 2 w_8
gamma, alpha = 0.99, 0.01

def expected_semi_gradient_td(target_next, sweeps=1000):
    w = np.array([1, 1, 1, 1, 1, 1, 10, 1], dtype=float)
    norms = []
    for k in range(sweeps):
        v = X @ w
        targets = gamma * target_next(v)                   # E[r + gamma v(S') | s]; rewards are 0
        w += alpha / 7 * X.T @ (targets - v)              # states weighted uniformly
        if k + 1 in (10, 100, 1000):
            norms.append(np.linalg.norm(w))
    return norms

off_policy = expected_semi_gradient_td(lambda v: np.full(7, v[6]))      # target policy always goes to state 7
on_policy = expected_semi_gradient_td(lambda v: np.full(7, v.mean()))   # next state uniform, as behaviour does
print("|w| after 10, 100, 1000 sweeps, off-policy:", np.round(off_policy, 1))
print("|w| after 10, 100, 1000 sweeps, on-policy: ", np.round(on_policy, 3))
'''

_CODE_DQN = '''import numpy as np

# Ten actions whose true values are all 0. Each estimate averages 5 noisy samples (sd 1),
# as a Q-network's estimates are noisy. The bootstrap target takes a max over them.
rng = np.random.default_rng(0)
n_actions, n_samples, trials = 10, 5, 20_000
single, double = [], []
for _ in range(trials):
    estimates_a = rng.normal(0.0, 1.0, (n_actions, n_samples)).mean(axis=1)
    estimates_b = rng.normal(0.0, 1.0, (n_actions, n_samples)).mean(axis=1)
    single.append(estimates_a.max())                       # select and evaluate with the same estimates
    double.append(estimates_b[np.argmax(estimates_a)])     # select with A, evaluate with independent B
print(f"true value of the best action: 0.000")
print(f"max of the estimates (Q-learning / DQN target): {np.mean(single):+.3f}")
print(f"double estimator (Double DQN target):          {np.mean(double):+.3f}")
print(f"standard error of each average: {np.std(single) / np.sqrt(trials):.3f} and {np.std(double) / np.sqrt(trials):.3f}")
'''

_CODE_PG = '''import numpy as np

# A three-armed bandit with a softmax policy at theta = 0 (each arm with probability 1/3).
# Rewards are Normal(mu_a, 1). The exact gradient of J = sum_a pi_a mu_a is pi_k (mu_k - J).
mu = np.array([1.0, 2.0, 3.0])
pi = np.full(3, 1 / 3)
J = pi @ mu
exact = pi * (mu - J)
rng = np.random.default_rng(0)
n = 100_000
actions = rng.choice(3, size=n, p=pi)
rewards = rng.normal(mu[actions], 1.0)
score = np.eye(3)[actions] - pi                         # grad log pi(a) for each sample
for name, baseline in (("no baseline", 0.0), ("baseline b = J", J)):
    g = score * (rewards - baseline)[:, None]           # one-sample gradient estimates
    print(f"{name:15s}: mean {np.round(g.mean(axis=0), 3)}  total variance {g.var(axis=0).sum():.3f}")
print(f"exact gradient : {np.round(exact, 3)}")
'''

_CODE_PPO = '''import numpy as np

def gae(rewards, values, gamma, lam):
    """Generalised advantage estimates for one episode that ends in a terminal state.
    values[t] is V(s_t) for t = 0..T-1; the terminal state's value is 0."""
    v_next = np.append(values[1:], 0.0)
    deltas = rewards + gamma * v_next - values            # TD errors
    adv, running = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        running = deltas[t] + gamma * lam * running
        adv[t] = running
    return adv

rewards = np.array([1.0, 0.0, 0.0, 2.0])
values = np.array([1.5, 1.0, 1.2, 1.8])
gamma = 0.9
mc = np.array([sum(gamma ** k * r for k, r in enumerate(rewards[t:])) for t in range(4)]) - values
print("lambda 0   :", np.round(gae(rewards, values, gamma, 0.0), 3), "(the TD errors)")
print("lambda 0.95:", np.round(gae(rewards, values, gamma, 0.95), 3))
print("lambda 1   :", np.round(gae(rewards, values, gamma, 1.0), 3), "= returns minus V:", np.round(mc, 3))

eps = 0.2                                                  # PPO's clipped surrogate for one sample
for ratio in (0.5, 0.9, 1.1, 1.5):
    for A in (1.0, -1.0):
        clipped = min(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A)
        print(f"ratio {ratio:.1f}, advantage {A:+.0f}: objective {clipped:+.2f}")
'''

_CODE_OFFLINE = '''import math
import numpy as np

def step(s, force, tau=0.02):
    """Cart-pole Euler step with the Gymnasium CartPole-v1 constants; s = (x, x_dot, theta, theta_dot)."""
    x, xd, th, thd = s
    sin, cos = math.sin(th), math.cos(th)
    temp = (force + 0.05 * thd ** 2 * sin) / 1.1
    thacc = (9.8 * sin - cos * temp) / (0.5 * (4 / 3 - 0.1 * cos ** 2 / 1.1))
    xacc = temp - 0.05 * thacc * cos / 1.1
    return np.array([x + tau * xd, xd + tau * xacc, th + tau * thd, thd + tau * thacc])

rng = np.random.default_rng(0)
S = rng.uniform(-0.2, 0.2, (3000, 4))                      # a log of random states and forces
F = rng.choice([-10.0, 10.0], 3000)
S_next = np.array([step(s, f) for s, f in zip(S, F)])
X = np.column_stack([S, F, np.ones(3000)])                 # a linear model: s' = [s, F, 1] W
W, *_ = np.linalg.lstsq(X, S_next, rcond=None)
print(f"one-step error on the log (RMS over all state variables): {np.sqrt(np.mean((X @ W - S_next) ** 2)):.1e}")

errors, final_theta = {1: [], 10: [], 25: [], 50: []}, []
for _ in range(200):                                       # roll the model forward with the true forces
    true = rng.uniform(-0.05, 0.05, 4)
    model = true.copy()
    for t in range(1, 51):
        f = rng.choice([-10.0, 10.0])
        true, model = step(true, f), np.append(model, [f, 1.0]) @ W
        if t in errors:
            errors[t].append(np.linalg.norm(model - true))
    final_theta.append(abs(true[2]))
print("mean state error after k model steps:", {k: f"{np.mean(v):.1e}" for k, v in errors.items()})
print(f"true |theta| after 50 steps: median {np.median(final_theta):.2f} rad; the log covered |theta| <= 0.2")
'''

SPEC = {
    "number": 53,
    "id": "reinforcement-learning",
    "title": "Reinforcement Learning and Decision Intelligence",
    "level": "Advanced",
    "track": "Machine learning",
    "description": (
        "Learning to act from rewards: Markov decision processes and Bellman equations, dynamic programming, "
        "Monte Carlo and temporal-difference learning, Q-learning and SARSA, deep Q-networks, policy "
        "gradients, actor-critic methods and PPO, and the offline and model-based methods used where "
        "exploration is expensive or unsafe. Results are reported over seeds, against computable optima where "
        "they exist, and with explicit attention to rewards that can be gamed."
    ),
    "prerequisites": [
        "Probability, expectation and conditional distributions from Probability Fundamentals.",
        "Linear algebra and calculus at the level of Mathematics for Data Science.",
        "Python programming with NumPy, including writing small simulations.",
        "For the deep RL lessons, training a neural network: Neural Networks from Scratch in the Course Library, or equivalent.",
    ],
    "prerequisite_courses": [
        "probability-fundamentals",
        "mathematics-for-data-science",
        "python-for-data-science",
    ],
    "outcomes": [
        "Formulate a decision problem as an MDP and solve small ones exactly with policy and value iteration",
        "Implement Monte Carlo, TD, Q-learning and SARSA agents and explain their bias, variance and exploration trade-offs",
        "Explain how experience replay, target networks, baselines and clipping stabilise deep RL",
        "Evaluate agents across seeds and environment settings, and identify reward hacking and unsafe exploration",
    ],
    "lesson_topics": [
        # ── 1 ────────────────────────────────────────────────────────────────
        {
            "title": "Agents, rewards and returns",
            "definition": "An agent observes a state, acts, then receives a reward and the next state, and seeks behaviour that maximises expected discounted return G = Σ γ^k r_(t+k+1), not immediate reward.",
            "application": "The reward, the discount and the episode boundaries are the design decisions: γ near 1 values long-term consequences, while dense intermediate rewards make credit assignment easier.",
            "pitfall": "Rewarding a proxy that the agent can exploit, such as points instead of progress, produces behaviour that scores well and fails the real goal: reward hacking.",
            "objectives": [
                "Compute the discounted return of a reward sequence both directly and with the backward recursion G_t = r_(t+1) + γ·G_(t+1).",
                "Explain, using the effective horizon 1/(1 − γ), how the discount, the reward and the episode boundaries change which behaviour is optimal.",
                "Detect reward hacking by measuring the intended outcome separately from the reward, as Step 8 of the build does with steps balanced.",
            ],
            "sections": [
                {
                    "title": "Returns, one step at a time",
                    "body": (
                        "The return that follows time t is a sum over the rest of the episode, and splitting off its first term gives the recursion that almost every algorithm in this course uses, either on sampled rewards or in expectation:"
                        "\n\n"
                        "    G_t = r_(t+1) + γ·r_(t+2) + γ²·r_(t+3) + … = r_(t+1) + γ·G_(t+1)"
                        "\n\n"
                        "Computed backwards from the last reward, with G = 0 after it, the recursion gives every return of an episode in one pass; returns_to_go in Step 6 of the build does exactly this. An episode ends in one of two ways. It terminates when the problem itself is over, such as a pole that has fallen, and then nothing follows. It is truncated when an outside limit, usually a time limit, stops it, and then the return actually observed is shorter than the one the state deserved."
                        "\n\n"
                        "Two features separate this setting from supervised learning. Nobody labels the correct action: the agent learns only how good the outcome was, not what it should have done. And the outcome of an action may arrive many steps later, mixed with the effects of every action in between. Deciding which earlier actions deserve the credit for a reward is the credit assignment problem, and the discount, the reward design and the choice of learning target are all ways of making it easier."
                    ),
                },
                {
                    "title": "What the discount factor does",
                    "body": (
                        "With γ < 1, a reward k steps ahead counts γ^k times as much as the same reward now. A constant reward r received for ever is worth r/(1 − γ), and 1/(1 − γ) is a useful rule of thumb for the agent's effective horizon: about 10 steps for γ = 0.9, 100 for γ = 0.99 and 1,000 for γ = 0.999. Rewards much further away than that barely move the return."
                        "\n\n"
                        "The discount is part of the problem, not only a tuning knob, because it can change which plan is best. In the code below, ten rewards of +1 starting now are worth 6.513 at γ = 0.9, while a single +20 thirty steps away is worth 0.942; at γ = 0.99 the same two plans are worth 9.562 and 14.943, and the preference flips at γ ≈ 0.9722."
                        "\n\n"
                        "Three further readings of γ are worth keeping in mind. It keeps returns finite in continuing tasks, where an undiscounted sum could grow without limit. It can be read as a probability 1 − γ that the interaction stops after any step. And it shortens the horizon over which credit must be assigned, which lowers the variance of learning targets, at the price of optimising a more short-sighted objective than the one you may care about. Episodic tasks that always terminate can use γ = 1."
                    ),
                },
                {
                    "title": "Designing rewards and episode boundaries",
                    "body": (
                        "A reward is a specification of the task. A sparse reward, such as +1 only on reaching a goal, says exactly what is wanted but gives the agent nothing to learn from until it first succeeds. A dense reward, such as progress towards the goal at every step, speeds learning up, but every extra term is another chance to reward the wrong thing."
                        "\n\n"
                        "Episode boundaries are part of the same specification. In cart-pole the episode terminates when the pole passes 12° and is truncated after 500 steps, and with +1 per step the return is simply the number of steps survived. Termination matters to the agent because it ends the stream of future rewards: if rewards are positive, ending is a loss; if every reward is negative, ending is a gain. The same environment with a cost in place of a bonus therefore teaches the opposite behaviour, as Step 8 of the build demonstrates."
                        "\n\n"
                        "Extra terms added to help learning are called shaping. A bonus of the form γ·Φ(s′) − Φ(s), for some potential function Φ of the state, can speed learning up without changing which policy is optimal, because the bonuses telescope along every episode; Exercise 3 of the build notebook implements it. Most other bonuses can change the optimal policy, sometimes in ways nobody intended."
                    ),
                },
                {
                    "title": "Catching reward hacking",
                    "body": (
                        "An agent optimises exactly the return it is given. When the reward is a proxy for the real goal, a capable optimiser finds and exploits any gap between them, and the learning curve gives no warning: the reward goes up either way. The defence is to measure what you want separately from what you reward, and to look at behaviour as well as numbers."
                        "\n\n"
                        "- Log the intended outcome next to the reward. In Step 8 of the build the reward is a quadratic cost, but the evaluation also reports steps balanced, and the two disagree: the agent trained on the cost keeps the pole up for 9.4 steps, while the hand-written controller, which scores worse on the cost, balances for 500."
                        "\n"
                        "- Compare with reference behaviours. If a trivial policy, such as always pushing left, scores almost as well as the learned agent, the reward is probably paying for the wrong thing."
                        "\n"
                        "- Watch episodes, especially the best-scoring ones, and look at how they end."
                        "\n"
                        "- Before training, ask how the reward could be maximised without doing the task: by ending the episode early, by avoiding the situation that is measured, or by triggering the reward repeatedly."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: what a cart-pole episode is worth",
                "body": (
                    "With +1 per step and γ = 0.99, an episode that balances the pole for T steps has the discounted return"
                    "\n\n"
                    "    G_0 = Σ_(k=0..T−1) 0.99^k = (1 − 0.99^T) / (1 − 0.99)"
                    "\n\n"
                    "Balancing for 10 steps is worth 9.56, for 100 steps 63.40 and for the full 500 steps 99.34, close to the limit 1/(1 − γ) = 100. The last 400 steps add less than the first 100 because the agent discounts them: with γ = 0.99 it effectively looks about 100 steps ahead, which is still plenty to prefer balancing to falling."
                    "\n\n"
                    "Now replace the +1 by a small cost, −0.01 per step, and keep the same termination rule. The 10-step episode returns −0.0956 and the 500-step episode −0.9934. The shorter episode is now better: every extra step can only lower the return, so the best plan is to make the pole fall as soon as possible. The physics, the agent and the learning rule are unchanged; one sign in the reward turned 'balance' into 'crash'. Step 8 of the build adds exactly this charge, as an effort cost of 0.01 per push, to a quadratic penalty on the state, and the agent duly learns to crash; it then repairs the reward with one that is never negative."
                ),
            },
            "code": {
                "title": "Discounting decides between a steady and a delayed reward",
                "source": _CODE_RETURNS,
                "explanation": (
                    "At γ = 0.9 the ten steady rewards are worth 6.513 and the delayed +20 only 0.942, and at γ = 0.95 the steady plan still wins, 8.025 to 4.519. At γ = 0.99 the order flips, 9.562 against 14.943, and bisection puts the break-even discount at 0.9722. The effective horizons printed beside each row, 10, 20 and 100 steps, explain the flip: the delayed reward arrives on step 30, comfortably inside the horizon only for the largest discount."
                ),
            },
            "practice": [
                "In Step 1 of the build notebook, the LineWalk episode from seed 0 has rewards −1 and +10. Compute its return by hand for γ = 1 and γ = 0.9, then check both with returns_to_go from Step 6.",
                "Find the smallest number of steps T for which balancing is worth at least 90% of its limit 1/(1 − γ) when γ = 0.99, and say what that implies about how far ahead the agent plans.",
                "In Step 8 of the build notebook, add a survival bonus of 0.05 to every reward of quadratic_cost, retrain with train_q_learning on three seeds and report steps balanced. Explain the result with the returns printed by describe.",
                "Write a reward for a robot that must keep a room clean. Name one way to score well without cleaning, and one measurement outside the reward that would expose it.",
            ],
            "build_step": 8,
        },
        # ── 2 ────────────────────────────────────────────────────────────────
        {
            "title": "Markov decision processes",
            "definition": "A tuple (S, A, P, R, γ) in which transition probabilities and rewards depend only on the current state and action, so the state summarises all the history that matters for the future.",
            "application": "Writing the problem down this way makes explicit what the agent observes; partially observed problems need memory, stacked observations or a belief state.",
            "pitfall": "Calling a problem Markov when the observation omits something the future depends on, such as velocity in a single image, which no memoryless policy can recover.",
            "objectives": [
                "Write a decision problem as a tuple (S, A, P, R, γ) with its terminal states and start distribution, using cart-pole as the worked case.",
                "Test whether an observation is a Markov state by checking whether history improves the prediction of the next observation.",
                "Explain why a missing velocity or a hidden time limit breaks the Markov property, and choose a remedy for each.",
            ],
            "sections": [
                {
                    "title": "The five ingredients, made concrete",
                    "body": (
                        "For cart-pole every ingredient can be written down. The state is s = (x, ẋ, θ, θ̇) ∈ ℝ⁴: cart position and velocity, pole angle and angular velocity. The actions are A = {0, 1}, a push of −10 N or +10 N. The transition model is deterministic, one Euler step of the equations of motion, s′ = f(s, a), which Step 2 of the build implements. The reward is +1 per step and γ = 0.99 in the build's agents. The terminal states are those with |θ| > 12° or |x| > 2.4 m, and each episode starts with all four variables drawn uniformly from [−0.05, 0.05]."
                        "\n\n"
                        "In general P(s′ | s, a) is a probability distribution and R(s, a) an expected reward, so stochastic problems fit the same mould: a robot whose wheels slip, a customer who may or may not buy. Writing the tuple down forces the questions that decide whether learning can work. What exactly does the agent observe? What can it change? When does an episode end, and is that end a real terminal state or a time limit? Is the reward the goal, or a proxy for it? Many failures in applied reinforcement learning trace back to an unexamined answer to one of these questions."
                    ),
                },
                {
                    "title": "The Markov property and how to test it",
                    "body": (
                        "A state signal is Markov when the future depends on the past only through the present:"
                        "\n\n"
                        "    P(s_(t+1), r_(t+1) | s_t, a_t, s_(t−1), a_(t−1), …, s_0) = P(s_(t+1), r_(t+1) | s_t, a_t)"
                        "\n\n"
                        "This is a property of the representation, not of the world. Cart-pole is Markov in (x, ẋ, θ, θ̇): given those four numbers and the action, the next state follows exactly. Drop the velocities and the same world is no longer Markov in what remains, because two moments with the same x and θ can have opposite futures, one pole falling and the other recovering."
                        "\n\n"
                        "A practical test follows from the definition: predict the next observation from the current one, then from the current one plus some history. If the history helps, the observation was not a Markov state. The code below runs this test on cart-pole. The angle alone predicts the next angle with an RMS error of 1.17e-02 rad, adding the previous angle halves the error, and the angle with the angular velocity predicts it to rounding error. Values and policies that depend only on the current observation can be optimal only when the observation is Markov; otherwise a policy with memory can do much better."
                    ),
                },
                {
                    "title": "When the observation is not enough",
                    "body": (
                        "Problems in which the agent sees only part of the state are partially observable. Four standard remedies, from the cheapest to the most general:"
                        "\n\n"
                        "- Add the missing variables to the observation, if a sensor or a calculation can provide them."
                        "\n"
                        "- Stack recent observations, so that differences between frames carry velocity information; the deep Q-network agents for Atari games fed the network the last four frames."
                        "\n"
                        "- Give the policy memory, such as a recurrent network that summarises the history it has seen."
                        "\n"
                        "- Maintain a belief state, a probability distribution over the hidden state that is updated by Bayes' rule after every observation. The belief is Markov even when the observation is not."
                        "\n\n"
                        "Time limits are a subtle case. If an episode is cut off after 500 steps, the time remaining affects the future, so an observation without it is not strictly Markov near the limit. The two usual fixes are to add the remaining time to the observation, or to treat the cut-off as truncation rather than termination and keep bootstrapping from the value of the last state. The build's Q-learning target in Step 4 takes the second route: it drops the bootstrap term only when terminated is true."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: same position, different futures",
                "body": (
                    "Take two cart-pole states with the cart at rest at x = 0 and the pole at the same angle, θ = 0.05 rad. In state a the pole is momentarily still, θ̇ = 0; in state b it is swinging back towards vertical at θ̇ = −0.5 rad/s. Run the equations of motion from Step 2 of the build with the motor switched off, F = 0, for ten steps of 0.02 s."
                    "\n\n"
                    "After one step the Euler update gives θ = 0.05 + 0.02 × 0 = 0.05 in state a but 0.05 + 0.02 × (−0.5) = 0.04 in state b. After ten steps, 0.2 s, pole a has fallen further to the right, θ = 0.0646 rad, while pole b has swung through vertical to θ = −0.0431 rad."
                    "\n\n"
                    "An observation that reports only (x, θ) shows the two states as identical, yet the right push differs: the damped controller of Step 3, which pushes right when θ + 0.5·θ̇ > 0, pushes right in state a (0.05 > 0) and left in state b (0.05 − 0.25 = −0.2). No policy that sees only (x, θ) can act correctly in both. That is why the build's environment returns all four state variables, and why the angle-only controller of Step 3 lasts just 46.5 steps on average."
                ),
            },
            "code": {
                "title": "Testing the Markov property on cart-pole",
                "source": _CODE_MDP,
                "explanation": (
                    "The log holds 4479 transitions from random pushes, and the next angle has a standard deviation of 0.104 rad. A linear prediction from θ alone misses by 1.17e-02 rad (RMS). Adding the previous angle, as frame stacking would, halves the error to 5.83e-03, because the difference of two angles estimates the velocity. Using θ and θ̇ gives 1.02e-16, rounding error: for these equations the next angle is exactly θ + 0.02·θ̇. History helps only because the observation was incomplete."
                ),
            },
            "practice": [
                "Write cart-pole as a tuple (S, A, P, R, γ) in your own words, including the terminal states and the start distribution, and check each item against the CartPole class in Step 2 of the build notebook.",
                "In the code above, predict the next θ̇ instead of the next θ. Which inputs does an exact prediction now need, and why can no linear model of (θ, θ̇) achieve it?",
                "Change the build's CartPole so that its observation is (x, θ) only, adapt the bins of Step 4 and retrain the Q-learning agent. Compare steps balanced with the four-variable version over the five training seeds.",
                "Name a decision problem from your own work whose natural observation is not Markov, and say which of the four remedies you would use and why.",
            ],
            "build_step": 2,
        },
        # ── 3 ────────────────────────────────────────────────────────────────
        {
            "title": "Bellman equations and value functions",
            "definition": "Recursive identities expressing the value of a state or state-action pair as expected immediate reward plus the discounted value of the successor, with a max over actions in the optimal form.",
            "application": "Policy evaluation solves the expectation form for V^π; the optimality form defines Q*(s, a), and acting greedily with respect to Q* is optimal.",
            "pitfall": "Confusing V with Q: improving a policy from V alone needs a model of the transitions, whereas Q lets the agent choose actions without one.",
            "objectives": [
                "Derive the Bellman expectation equation for V^π and Q^π from the recursion of the return.",
                "Solve a small MDP's expectation equation exactly as a linear system and confirm it with iterative policy evaluation.",
                "Explain why acting greedily on Q* needs no model of the transitions while acting greedily on V* does.",
            ],
            "sections": [
                {
                    "title": "Value functions and how they relate",
                    "body": (
                        "The state-value function of a policy π is the expected return from a state, V^π(s) = E_π[G_t | s_t = s]. The action-value function also fixes the first action, Q^π(s, a) = E_π[G_t | s_t = s, a_t = a]. Each can be written in terms of the other:"
                        "\n\n"
                        "    V^π(s) = Σ_a π(a | s) · Q^π(s, a)"
                        "\n"
                        "    Q^π(s, a) = R(s, a) + γ · Σ_s′ P(s′ | s, a) · V^π(s′)"
                        "\n\n"
                        "Here R(s, a) is the expected immediate reward and P(s′ | s, a) the probability of moving to s′. The first identity averages over the policy's choice of action; the second takes one step in the environment and then follows π. The value of a terminal state is 0 by definition, which is where the recursion stops."
                        "\n\n"
                        "Q answers the question policy improvement needs: how much would I gain or lose by taking a different action here, once, and then following π? Comparing Q^π(s, a) across actions answers it with a table lookup, with no need to ask the environment, or a model of it, what would happen."
                    ),
                },
                {
                    "title": "The expectation equation is linear",
                    "body": (
                        "Substituting the second identity into the first gives the Bellman expectation equation for V^π:"
                        "\n\n"
                        "    V^π(s) = Σ_a π(a | s) · [R(s, a) + γ · Σ_s′ P(s′ | s, a) · V^π(s′)]"
                        "\n\n"
                        "Collect the policy's expected reward in a vector R_π, with R_π(s) = Σ_a π(a | s) R(s, a), and its state-to-state transitions in a matrix P_π, with P_π(s, s′) = Σ_a π(a | s) P(s′ | s, a). The equation becomes V = R_π + γ·P_π·V, whose solution is"
                        "\n\n"
                        "    V^π = (I − γ·P_π)⁻¹ · R_π"
                        "\n\n"
                        "For γ < 1 the matrix I − γ·P_π is always invertible, because P_π is a stochastic matrix whose eigenvalues have modulus at most 1, so the values exist and are unique. A direct solve costs about |S|³ operations, which is fine for thousands of states and hopeless for millions. Iterative policy evaluation applies V ← R_π + γ·P_π·V instead, at a cost of |S|² per sweep for a dense model; each sweep shrinks the error by at least a factor γ in the largest-entry norm, so it always converges. The code below does both and checks that they agree."
                    ),
                },
                {
                    "title": "Optimality and the greedy policy",
                    "body": (
                        "The optimal value functions are the best achievable by any policy, V*(s) = max_π V^π(s) and Q*(s, a) = max_π Q^π(s, a). They satisfy the Bellman optimality equations, which have a maximum where the expectation equation had an average:"
                        "\n\n"
                        "    Q*(s, a) = R(s, a) + γ · Σ_s′ P(s′ | s, a) · max_a′ Q*(s′, a′)"
                        "\n"
                        "    V*(s) = max_a Q*(s, a)"
                        "\n\n"
                        "The maximum makes the system nonlinear, so no matrix inverse solves it, but for γ < 1 it still has a unique solution, and every policy that is greedy with respect to Q*, π*(s) = argmax_a Q*(s, a), is optimal. Ties may be broken arbitrarily."
                        "\n\n"
                        "What you need in order to act differs between V and Q. Acting greedily on V* needs a one-step look-ahead, argmax_a [R(s, a) + γ·Σ_s′ P(s′ | s, a)·V*(s′)], which requires the transition model. Acting greedily on Q* needs only a lookup. That is why model-free control methods, from the tabular Q-learning of Step 4 in the build to deep Q-networks, learn Q rather than V. The Q-learning target r + γ·max_a′ Q(s′, a′) is a one-sample estimate of the right-hand side of the optimality equation."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: a two-state chain and a decision",
                "body": (
                    "A fixed policy moves an agent from state A to state B with reward 0. From B, with probability 0.5 the agent receives 10 and the episode ends; otherwise it returns to A with reward 0. With γ = 0.9 the Bellman equations are"
                    "\n\n"
                    "    V(A) = 0 + 0.9 · V(B)"
                    "\n"
                    "    V(B) = 0.5 · 10 + 0.5 · (0 + 0.9 · V(A))"
                    "\n\n"
                    "Substituting the first into the second gives V(B) = 5 + 0.405·V(B), so V(B) = 5 / 0.595 = 8.403 and V(A) = 0.9 × 8.403 = 7.563."
                    "\n\n"
                    "Now give the agent a second action in A, quit, which pays 7 at once and ends the episode. Then Q(A, quit) = 7, while Q(A, move) is the value of A under the original policy, 7.563, so moving remains the better choice. With γ = 0.8 instead, V(B) = 5 / (1 − 0.5 × 0.64) = 7.353 and Q(A, move) = 0.8 × 7.353 = 5.882, below 7, so quitting becomes better. The rewards and transitions did not change; only the discount did, and with the two Q-values in hand the comparison needed no further look at the model."
                ),
            },
            "code": {
                "title": "Solving the Bellman expectation equation two ways",
                "source": _CODE_BELLMAN,
                "explanation": (
                    "For a random MDP with 5 states, 2 actions and γ = 0.9, the linear solve and iterative evaluation give the same values for the uniformly random policy, [-1.5167, -1.31, -1.751, -2.1108, -1.6659]. Iteration needed 203 sweeps for the change to fall below 1e-10, as expected from an error that shrinks by a factor of about 0.9 per sweep. V matches the policy-weighted average of Q to within 4.4e-16, and greedy improvement would choose action 1 in four states and action 0 in state 3."
                ),
            },
            "practice": [
                "Extend the worked example: find the discount at which quit and move are worth the same in state A, first by solving a quadratic equation and then by checking it numerically with NumPy.",
                "In the lab notebook's policy_evaluation section, compute the cliff walk's values under the uniformly random policy with np.linalg.solve instead of iteration, and confirm the start state's value of −261.4.",
                "After Step 4 of the build notebook, print Q_table[discretise(np.zeros(4), EDGES)], the two action values of the upright state at rest. Explain why both are close to 100 and what that says about the state.",
                "Show that V^π(A) = Σ_a π(a | A)·Q^π(A, a) holds in the worked example when π chooses move and quit with probability 1/2 each in A.",
            ],
            "build_step": 4,
        },
        # ── 4 ────────────────────────────────────────────────────────────────
        {
            "title": "Dynamic programming",
            "definition": "Computing values exactly from a known model by repeated backups over all states: one scheme alternates full evaluation and greedy improvement, another applies the optimality backup until convergence.",
            "application": "Policy and value iteration solve small tabular problems exactly and provide the reference answer against which sampling methods are checked; with γ < 1 each backup is a contraction.",
            "pitfall": "Assuming the model is known: most real problems have unknown transition probabilities, and sweeping every state is infeasible for large state spaces.",
            "objectives": [
                "Implement policy iteration and value iteration for a known tabular model and stop each with a justified tolerance.",
                "Use the contraction property to bound the error of value iteration after k sweeps and to turn a tolerance on successive changes into an error bound.",
                "Estimate the cost of dynamic programming for a given state space and explain why it serves as a reference answer rather than a general solver.",
            ],
            "sections": [
                {
                    "title": "Policy iteration",
                    "body": (
                        "Policy iteration alternates two steps until the policy stops changing:"
                        "\n\n"
                        "1. Evaluation: compute V^π for the current policy, exactly with a linear solve or approximately with repeated backups."
                        "\n"
                        "2. Improvement: make the policy greedy with respect to those values, π′(s) = argmax_a [R(s, a) + γ·Σ_s′ P(s′ | s, a)·V^π(s′)]."
                        "\n\n"
                        "The policy improvement theorem guarantees that π′ is at least as good as π in every state, and strictly better in some state unless π was already optimal. A finite MDP has finitely many deterministic policies, so the loop must end, and in practice it usually ends after very few rounds: in the corridor example below, two evaluations are enough. Each round is expensive, though, because it evaluates a policy completely."
                        "\n\n"
                        "One implementation detail matters. Break ties in the argmax consistently, for example always towards the lowest action index. Otherwise two equally good policies can replace each other for ever, and a stopping rule that waits for the policy to stop changing never fires."
                    ),
                },
                {
                    "title": "Value iteration and its error bound",
                    "body": (
                        "Value iteration skips full evaluation and applies the optimality backup T to every state at every sweep:"
                        "\n\n"
                        "    V_(k+1)(s) = max_a [R(s, a) + γ · Σ_s′ P(s′ | s, a) · V_k(s′)]"
                        "\n\n"
                        "T is a γ-contraction in the largest-entry norm: for any two value functions, ‖TV − TU‖∞ ≤ γ·‖V − U‖∞. V* is its unique fixed point, so the error shrinks at least geometrically, ‖V_k − V*‖∞ ≤ γ^k·‖V_0 − V*‖∞."
                        "\n\n"
                        "The same property turns the observable change between sweeps into a bound on the unobservable error: if ‖V_(k+1) − V_k‖∞ < ε, then ‖V_(k+1) − V*‖∞ < γ·ε / (1 − γ). That is how to choose a tolerance. With γ = 0.99 the factor γ / (1 − γ) is 99, so stopping when the change falls below 10⁻⁸ guarantees an error below about 10⁻⁶, while stopping at a change of 0.01 could leave an error close to 1."
                        "\n\n"
                        "Policies usually settle long before values do: the greedy policy is often optimal many sweeps before the values have converged, which is why modified policy iteration, a few backups per evaluation, is a popular compromise between the two schemes."
                    ),
                },
                {
                    "title": "Cost, scaling and asynchronous sweeps",
                    "body": (
                        "A synchronous sweep over a dense model touches every (s, a, s′) triple, about |S|²·|A| operations. With sparse transitions, as in grid worlds where each action leads to a handful of states, the cost is closer to |S|·|A| times the number of successors. Policy iteration's exact evaluation adds a linear solve of order |S|³ per round."
                        "\n\n"
                        "The number of states is the real limit. Discretising cart-pole's four variables into 10 bins each already gives 10⁴ states, 20 bins give 1.6 × 10⁵, and the discretised model would still have to be estimated by simulation, because the true dynamics are continuous. Board games have far more states than could ever be swept. This growth of the state space with the number of variables is Bellman's curse of dimensionality."
                        "\n\n"
                        "Two refinements stretch dynamic programming further. Asynchronous, in-place updates use each new value as soon as it is computed and may visit states in any order, provided none is skipped for ever; they often need fewer sweeps. Prioritised sweeping updates first the states whose values are likely to change most. Neither removes the need for a known model, which is why the methods of the next lessons learn from samples instead."
                    ),
                },
                {
                    "title": "Dynamic programming as the yardstick",
                    "body": (
                        "Where dynamic programming is feasible it gives the exact optimum, and that makes it the most valuable test in reinforcement learning: a sampling method that does not approach the exact answer on a small problem has a bug or a bad setting, whatever its learning curve looks like. The lab notebook uses value iteration this way on the cliff walk, where its 13-step optimal path is the answer the Q-learning and SARSA agents are checked against."
                        "\n\n"
                        "Continuous problems such as cart-pole have no tabular optimum to compute, so the build uses the next best thing in Step 3: a hand-written controller whose performance is known and perfect, 500 steps in every evaluation episode. The two references play the same role. They fix the scale of the y-axis before any learning curve is drawn, and they turn 'the agent learns' into a checkable claim: it reaches a known level, or it does not."
                        "\n\n"
                        "When neither an exact solution nor a strong baseline exists, build a small version of the problem where one does, and test the learning algorithm there first."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: watching value iteration contract",
                "body": (
                    "Take the corridor from the code below: 10 cells, the goal in cell 9, moves that succeed with probability 0.8 and otherwise slip the other way, a cost of 1 per step and γ = 0.95. Its optimal values run from V*(0) = −10.21 at the far end to V*(8) = −1.57 next to the goal."
                    "\n\n"
                    "Start value iteration from V_0 = 0. The initial error is ‖V_0 − V*‖∞ = 10.2149, so the contraction bound guarantees an error of at most 0.95^k × 10.2149 after k sweeps. The measured errors:"
                    "\n\n"
                    "- after 1 sweep, 9.2149 (bound 9.7042), because every cell except the goal has just learned V_1 = −1;"
                    "\n"
                    "- after 5 sweeps, 5.6906 (bound 7.9041);"
                    "\n"
                    "- after 10 sweeps, 2.2743 (bound 6.1161);"
                    "\n"
                    "- after 20 sweeps, 0.1446 (bound 3.6619);"
                    "\n"
                    "- after 30 sweeps, 0.0066 (bound 2.1925)."
                    "\n\n"
                    "The bound holds at every sweep and is loose here: the ratio of successive errors starts near 0.90 and has fallen to about 0.81 by the tenth sweep, faster than γ. The goal's value is exact, so the error that remains after k sweeps comes only from paths that have not reached the goal within k steps, and that share shrinks as well. A bound tells you when it is safe to stop; the measured errors show how much margin you had."
                ),
            },
            "code": {
                "title": "Policy iteration and value iteration on a slippery corridor",
                "source": _CODE_DP,
                "explanation": (
                    "Starting from 'always move left', policy iteration needed only 2 evaluations: the first improvement already produced the optimal policy, and the second evaluation confirmed that nothing changes. Value iteration from V = 0 needed 70 sweeps before the largest change fell below 1e-8. Both reach the same optimal values, from −10.21 in cell 0 to 0 at the goal. A few expensive rounds against many cheap sweeps is the usual trade-off between the two methods."
                ),
            },
            "practice": [
                "In the lab notebook, count the sweeps value_iteration needs on the cliff walk for γ = 0.9, 0.95 and 0.99, and relate the counts to the contraction bound.",
                "In the code above, let moves succeed with probability 0.6. Do the number of policy-iteration evaluations, the number of value-iteration sweeps and V*(0) go up or down? Explain each change.",
                "Estimate how many states a tabular solution of cart-pole would need with 20 bins per variable, and how many transition probabilities a dense model would hold with two actions.",
                "Explain why Step 3 of the build uses a hand-written controller rather than a dynamic-programming solution as its reference, and what property any reference needs in order to be useful.",
            ],
            "build_step": 3,
        },
        # ── 5 ────────────────────────────────────────────────────────────────
        {
            "title": "Monte Carlo methods",
            "definition": "Estimating values by averaging complete sampled returns observed after visiting a state or state-action pair, which needs no model and no bootstrapping but only works for episodic tasks.",
            "application": "Estimates are unbiased but high-variance; first-visit or every-visit averaging with exploring starts or ε-soft policies ensures every action is tried.",
            "pitfall": "Off-policy evaluation with ordinary importance sampling can have unbounded variance; weighted importance sampling trades a little bias for stability.",
            "objectives": [
                "Estimate state values from complete episodes with first-visit and every-visit averaging, and explain how the two differ.",
                "Compute ordinary and weighted importance-sampling estimates of a target policy's value from episodes logged under another policy.",
                "Explain how episode length and the mismatch between policies drive the variance of Monte Carlo estimates.",
            ],
            "sections": [
                {
                    "title": "First-visit and every-visit estimates",
                    "body": (
                        "Monte Carlo prediction estimates V^π(s) as the average of the returns that followed visits to s in episodes generated by π. A state can be visited several times in one episode, which gives two variants:"
                        "\n\n"
                        "- First-visit Monte Carlo averages only the return after the first visit in each episode. Returns from different episodes are independent samples of V^π(s), so the estimate is unbiased and its standard error falls as 1/√n with n episodes."
                        "\n"
                        "- Every-visit Monte Carlo averages the returns after all visits. Samples from the same episode are correlated, which biases it for a finite number of episodes, but it is consistent and often has lower error in practice."
                        "\n\n"
                        "Both need complete episodes, because a return is known only when its episode ends, and neither needs a model or bootstrapping: every estimate depends on observed rewards alone, never on other estimates. The episode runner of Step 1 in the build produces exactly the trajectories these methods consume, and evaluate_policy in Step 7 is Monte Carlo evaluation of the start states: the average of complete-episode returns."
                        "\n\n"
                        "An incremental form avoids storing returns, V(s) ← V(s) + (G − V(s)) / n(s), and a constant step size in place of 1/n(s) lets the estimate track a problem that changes over time."
                    ),
                },
                {
                    "title": "Control: exploring starts and ε-soft policies",
                    "body": (
                        "To improve a policy without a model, Monte Carlo methods estimate Q rather than V, so that the greedy improvement argmax_a Q(s, a) needs no transition probabilities. The catch is coverage. A deterministic greedy policy never tries the other actions, so their values are never estimated, and the improvement step can never discover that one of them is better."
                        "\n\n"
                        "Two classical fixes keep every state-action pair being sampled:"
                        "\n\n"
                        "- Exploring starts: begin each episode from a randomly chosen state and action. This is easy in a simulator and usually impossible in the real world."
                        "\n"
                        "- ε-soft policies: every action keeps a probability of at least ε / |A| in every state, as with ε-greedy. The method then finds the best ε-soft policy rather than the best policy."
                        "\n\n"
                        "Letting ε decay towards zero, in a way that still tries every action infinitely often, recovers the optimal policy in the limit; this condition is called greedy in the limit with infinite exploration. In practice the schedule matters. The Q-learning agent of Step 4 in the build decays ε from 1 to 0.01 over its first 250 episodes, and in the build's final experiment some of its last training episodes still end early, while the final greedy policies balance for 500 steps in every evaluation episode."
                    ),
                },
                {
                    "title": "Off-policy evaluation with importance sampling",
                    "body": (
                        "Often the episodes come from a behaviour policy b, such as a logging system, while we want the value of a different target policy π. Each episode's return is reweighted by how much more or less likely π was to produce it:"
                        "\n\n"
                        "    ρ = Π_(t=0..T−1) π(a_t | s_t) / b(a_t | s_t)"
                        "\n\n"
                        "The transition probabilities cancel in this ratio, so it needs no model, but it does need b(a | s) > 0 wherever π(a | s) > 0. Two estimators follow, ordinary importance sampling, V̂ = (1/n)·Σ_i ρ_i·G_i, and weighted importance sampling, V̂ = Σ_i ρ_i·G_i / Σ_i ρ_i."
                        "\n\n"
                        "The ordinary estimator is unbiased, but the ratio is a product over the whole episode, so its spread grows exponentially with episode length: in the five-step example below a single ratio ranges from 0.00032 to 18.9. The weighted estimator divides by the total weight, so it always lies within the range of the observed returns; it is biased for a finite number of episodes, with the bias vanishing as the number grows, and in practice its variance is far smaller. Per-decision importance sampling, which weights each reward only by the ratios of the actions taken before it, reduces the variance further."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: averaging returns, on and off policy",
                "body": (
                    "A state s is visited twice in episode 1, with returns 5 after the first visit and 2 after the second, and once in episode 2, with return 4. The first-visit estimate takes one return per episode, (5 + 4) / 2 = 4.5. The every-visit estimate takes all three, (5 + 2 + 4) / 3 = 3.667. They differ because the second visit in episode 1 is not an independent sample: it is the tail of the same trajectory."
                    "\n\n"
                    "Now an off-policy case, the one in the code below. Episodes last five steps, and at each step the agent picks a good action (reward 1) or a bad one (reward 0). The log was produced by b, which picks the good action with probability 0.5, and we want the value of π, which picks it with probability 0.9, so the true value is 5 × 0.9 = 4.5. An episode with four good actions and one bad has return 4 and ratio"
                    "\n\n"
                    "    ρ = (0.9 / 0.5)⁴ × (0.1 / 0.5) = 1.8⁴ × 0.2 = 2.0995"
                    "\n\n"
                    "so it contributes 2.0995 × 4 = 8.398 to the ordinary average. An all-good episode has ratio 1.8⁵ = 18.9 and contributes 94.5, while an all-bad one has ratio 0.2⁵ = 0.00032. A few lucky episodes dominate the ordinary estimate, which is why it varies so much from one log to the next."
                ),
            },
            "code": {
                "title": "Ordinary against weighted importance sampling",
                "source": _CODE_MC,
                "explanation": (
                    "Over 5000 independent logs of 20 episodes each, the ordinary estimator averages 4.418 against the true 4.5, within two standard errors (0.051), as an unbiased estimator should, but a single estimate has a standard deviation of 3.619, so any one log is unreliable. The weighted estimator's standard deviation is only 0.508, at the price of a clear bias: it averages 4.166. Within one five-step episode the ratio ranges from 0.00032 to 18.9."
                ),
            },
            "practice": [
                "Complete Exercise 2 of the lab notebook, first_visit_mc, then write an every_visit_mc variant and compare the two estimates on the episodes_demo data.",
                "With run_episode from Step 1 of the build, collect 200 cart-pole episodes of the random policy and estimate by first-visit Monte Carlo, with γ = 0.99, the value of the upright state's cell from Step 4. Report the estimate and its standard error.",
                "In the code above, lengthen the episodes from T = 5 to T = 10 and rerun. How do the two estimators' standard deviations change, and why?",
                "Implement per-decision importance sampling for the same problem and compare its spread with that of the ordinary estimator.",
            ],
            "build_step": 1,
        },
        # ── 6 ────────────────────────────────────────────────────────────────
        {
            "title": "Temporal-difference learning",
            "definition": "Updating a value estimate towards a bootstrapped target r + γ·V(s′) after every step, combining sampling as in Monte Carlo with backups from current estimates as in dynamic programming.",
            "application": "TD(0) learns online and from incomplete episodes; n-step and λ-returns interpolate between TD and Monte Carlo to tune the bias-variance trade-off.",
            "pitfall": "Bootstrapping from poor estimates propagates their errors, and a learning rate that is too large makes values oscillate instead of converging.",
            "objectives": [
                "Write the TD(0) update and compute the TD error of a single transition by hand, including terminal and truncated transitions.",
                "Explain the bias and variance of TD and Monte Carlo targets, and predict which learns faster on a Markov problem.",
                "Define n-step and λ-returns, and choose a step-size schedule that converges rather than oscillates.",
            ],
            "sections": [
                {
                    "title": "The TD(0) update and the TD error",
                    "body": (
                        "TD(0) updates the value of the state just left as soon as the next state is known:"
                        "\n\n"
                        "    δ_t = r_(t+1) + γ · V(s_(t+1)) − V(s_t)"
                        "\n"
                        "    V(s_t) ← V(s_t) + α · δ_t"
                        "\n\n"
                        "The TD error δ_t compares two estimates of the same quantity: the old guess V(s_t), and a new guess made one step later from the actual reward plus the estimated value of where the agent landed. If s_(t+1) is terminal its value is 0 and the target is just the reward. If the episode was only truncated by a time limit, the target keeps γ·V(s_(t+1)), because the state where the clock stopped still had a future."
                        "\n\n"
                        "Because each update needs a single transition, TD learns during an episode, works in continuing tasks that have no episodes at all, and uses memory and computation that do not grow with the length of an episode. The TD error reappears throughout the course: in Q-learning with a maximum over next actions, in the critic of actor-critic methods, and in generalised advantage estimation, where discounted sums of TD errors form the advantage."
                    ),
                },
                {
                    "title": "Bias, variance and the Markov property",
                    "body": (
                        "The Monte Carlo target G_t is an unbiased sample of V^π(s_t), but it sums many random rewards and is correspondingly noisy. The TD target r + γ·V(s′) involves one random reward and one random transition, so its variance is much lower, but it is biased whenever V(s′) is wrong, which early in learning it always is."
                        "\n\n"
                        "On Markov problems TD usually wins this trade. In the random-walk code below, TD(0) with α = 0.05 reaches an RMS error of 0.036 after 100 episodes, against 0.096 to 0.097 for Monte Carlo with either of its step sizes. The reason is that TD exploits the Markov structure. Run repeatedly over a fixed batch of experience, TD(0) converges to the values of the maximum-likelihood model of the process, the certainty-equivalence estimate, while batch Monte Carlo converges to the values that best fit the observed returns. When the state is not Markov that advantage weakens, and Monte Carlo's freedom from bootstrapping can make it the safer choice."
                        "\n\n"
                        "TD's bias also has a direction of travel: information moves backwards by one state per update. In the worked example, the first episode changes only the value of the last state before the reward."
                    ),
                },
                {
                    "title": "n-step returns and λ-returns",
                    "body": (
                        "Between one-step TD and Monte Carlo lies a family of targets. The n-step return uses n actual rewards and then bootstraps:"
                        "\n\n"
                        "    G_t^(n) = r_(t+1) + γ·r_(t+2) + … + γ^(n−1)·r_(t+n) + γ^n · V(s_(t+n))"
                        "\n\n"
                        "With n = 1 it is the TD(0) target; with n at least as long as the rest of the episode it is the Monte Carlo return. A larger n depends less on the current estimates, so it is less biased, and adds more random rewards, so it has more variance. The best n is usually an intermediate value that depends on the problem and the step size."
                        "\n\n"
                        "The λ-return averages all the n-step returns with geometrically decreasing weights:"
                        "\n\n"
                        "    G_t^λ = (1 − λ) · Σ_(n≥1) λ^(n−1) · G_t^(n)"
                        "\n\n"
                        "λ = 0 recovers TD(0) and λ = 1 recovers Monte Carlo. TD(λ) approximates this average incrementally with eligibility traces, a decaying memory of recently visited states that lets every TD error update all of them at once. The same idea applied to advantages instead of values is generalised advantage estimation, which PPO uses."
                    ),
                },
                {
                    "title": "Step sizes, oscillation and convergence",
                    "body": (
                        "With a constant step size α, a TD estimate never settles exactly: it keeps moving towards each new noisy target, and its error stops shrinking at a level that grows with α. In the random walk below, TD(0) with α = 0.15 ends at an RMS error of 0.073 after 100 episodes, twice the 0.036 reached with α = 0.05, consistent with larger steps overreacting to individual episodes."
                        "\n\n"
                        "For convergence in a stationary problem, each state's sequence of step sizes should satisfy the stochastic-approximation conditions"
                        "\n\n"
                        "    Σ_k α_k = ∞   and   Σ_k α_k² < ∞"
                        "\n\n"
                        "which α_k = 1/k satisfies and a constant does not. Tabular TD(0) then converges to V^π with probability 1. In practice a constant or slowly decaying step size is common, because it keeps tracking the targets when the policy, and with it the values, keeps changing during control. Too large a step makes values oscillate, or diverge with function approximation; too small a step makes learning needlessly slow. Plotting the values of a few states over training is the quickest diagnostic: smooth convergence, a noisy plateau and growing oscillation each call for a different fix."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one episode, two learners",
                "body": (
                    "In the five-state random walk, the states A to E all start with value estimates of 0.5, the step size is α = 0.1 and γ = 1. One episode goes C → D → E and then steps off the right end, earning +1; every other reward is 0."
                    "\n\n"
                    "TD(0) updates after each step:"
                    "\n\n"
                    "- leaving C for D, δ = 0 + 0.5 − 0.5 = 0, so V(C) stays 0.5;"
                    "\n"
                    "- leaving D for E, δ = 0 + 0.5 − 0.5 = 0, so V(D) stays 0.5;"
                    "\n"
                    "- leaving E for the terminal state, δ = 1 + 0 − 0.5 = 0.5, so V(E) becomes 0.55."
                    "\n\n"
                    "Monte Carlo waits for the end of the episode. The return from each of C, D and E is 1, so all three move a tenth of the way towards 1 and become 0.55."
                    "\n\n"
                    "After this one episode Monte Carlo has spread the news further, but with a noisier target: a single lucky episode moved three values. If the same path happened again, TD would move V(D) to 0.505 and V(E) to 0.595, the information creeping backwards one state per episode. Over many episodes the balance tips the other way, because TD's targets reuse what it has already learned about later states; the code below shows it reaching the lower error."
                ),
            },
            "code": {
                "title": "TD(0) against Monte Carlo on the random walk",
                "source": _CODE_TD,
                "explanation": (
                    "Averaged over 100 runs of 100 episodes each, TD(0) reaches an RMS error of 0.036 with α = 0.05 and 0.073 with α = 0.15. Constant-step Monte Carlo ends at 0.097 with α = 0.01 and 0.096 with α = 0.03, worse than both TD runs. Its whole-episode targets are noisy, which forces small steps: with α = 0.03 that noise already shows, while α = 0.01 is still slowly moving away from the starting values. TD's lower-variance targets tolerate a larger step."
                ),
            },
            "practice": [
                "Complete Exercise 1 of the lab notebook, td0_update, and use it to reproduce the worked example's values after one and after two identical episodes.",
                "In the code above, record the RMS error after every episode and plot it for each method. After how many episodes does TD(0) with α = 0.05 overtake Monte Carlo with α = 0.03?",
                "Add an n-step TD learner to the random-walk code and compare n = 1, 2, 4 and 8 at α = 0.1. Which n gives the lowest error after 100 episodes?",
                "Using the TD error, explain why q_learning_update in Step 4 of the build uses the reward alone as its target when terminated is true, but not when the episode is only truncated.",
            ],
            "build_step": 4,
        },
        # ── 7 ────────────────────────────────────────────────────────────────
        {
            "title": "Q-learning and SARSA",
            "definition": "Tabular control updates towards r + γ·Q(s′, a′): one uses the action the agent actually takes next (on-policy), the other the maximum over next actions (off-policy, learning the greedy policy).",
            "application": "With ε-greedy exploration near a hazard, the on-policy method learns a safer route that accounts for its own exploration, while the off-policy method learns the optimal but riskier one.",
            "pitfall": "Never decaying exploration keeps the agent acting randomly, and decaying it too fast freezes the agent on a poor early estimate.",
            "objectives": [
                "Implement the Q-learning, SARSA and Expected SARSA updates and compute all three targets for the same transition.",
                "Explain from the update rules why SARSA learns a safer route than Q-learning under ε-greedy exploration, and when each is preferable.",
                "Design an exploration schedule, and explain maximisation bias and how double Q-learning removes it.",
            ],
            "sections": [
                {
                    "title": "Three targets, one update rule",
                    "body": (
                        "All three methods keep a table Q(s, a) and, after each transition (s, a, r, s′), move one entry a step α towards a target, Q(s, a) ← Q(s, a) + α·(target − Q(s, a)). They differ only in the target:"
                        "\n\n"
                        "    Q-learning:      r + γ · max_a′ Q(s′, a′)"
                        "\n"
                        "    SARSA:           r + γ · Q(s′, a′), with a′ the action actually taken next"
                        "\n"
                        "    Expected SARSA:  r + γ · Σ_a′ π(a′ | s′) · Q(s′, a′)"
                        "\n\n"
                        "At a terminal s′ every target is just r. The name SARSA lists the five quantities its update needs: s, a, r, s′ and a′."
                        "\n\n"
                        "Q-learning ignores what the agent will actually do next and evaluates the greedy policy, which is why it is off-policy: its data can come from any sufficiently exploratory behaviour, including old experience or another agent. SARSA evaluates the policy it is following, exploration included, so it is on-policy. Expected SARSA replaces the sampled a′ by an average over the policy, which removes the variance that sampling a′ adds; with a greedy target policy it becomes Q-learning. All three share the same update and differ only in the line that computes the target, which is exactly how q_learning_update and sarsa_update, from Exercise 1, differ in the build notebook."
                    ),
                },
                {
                    "title": "Why SARSA walks further from the cliff",
                    "body": (
                        "In the cliff walk every step costs −1 and stepping into the cliff costs −100. With ε = 0.1, an agent walking along the edge has a 1-in-40 chance at every step of moving towards the cliff by accident, ε times the 1/4 chance that the random action is the bad one. Q-learning's target assumes greedy behaviour from s′ onwards, so it values the edge at its exploration-free cost and learns the shortest route, 13 steps, right next to the cliff. SARSA's target includes the exploratory actions the agent really takes, so the edge states absorb the occasional −100 into their values, and the route it learns keeps its distance."
                        "\n\n"
                        "The consequences are measurable. In the code below, averaged over five seeds, Q-learning collects −49.3 per episode while exploring and falls 0.33 times per episode; SARSA collects −25.3 and falls 0.05 times. Q-learning has learned the better policy for an agent that will stop exploring, SARSA the better policy for the agent as it actually behaves."
                        "\n\n"
                        "Which to prefer depends on whether exploration continues when it matters. In a simulator, Q-learning's answer is what you want; a robot that keeps exploring on real hardware is better served by an on-policy learner that prices in its own mistakes."
                    ),
                },
                {
                    "title": "Exploration schedules and convergence",
                    "body": (
                        "Both methods need every state-action pair to keep being tried, or the table never learns that an untried action is better. The common tools:"
                        "\n\n"
                        "- ε-greedy with a schedule: start with a high ε, such as 1, and decay it to a small floor. Step 4 of the build decays it linearly from 1 to 0.01 over the first 250 of 500 episodes, and its learning curve jumps once ε is small: block averages of 76.8 and 129.8 steps, then 472.0."
                        "\n"
                        "- Optimistic initial values: start Q above any achievable return, so that every untried action looks attractive until it has been tried. This is cheap and effective in deterministic tabular problems."
                        "\n"
                        "- Count-based bonuses: add to each value a term that shrinks with the number of times the pair has been tried."
                        "\n\n"
                        "Watkins and Dayan proved that tabular Q-learning converges to Q* with probability 1 if every pair is updated infinitely often and the step sizes satisfy the stochastic-approximation conditions. SARSA converges to the optimum under similar conditions if, in addition, its policy becomes greedy in the limit. Decaying exploration too fast breaks the first condition in practice: the agent stops trying actions whose early estimates were unlucky and settles on a poor route."
                    ),
                },
                {
                    "title": "Maximisation bias and double Q-learning",
                    "body": (
                        "Q-learning's target takes a maximum over estimates, and the maximum of noisy estimates is biased upwards even when each estimate is unbiased: if every action's true value is 0 but the estimates are noisy, the largest estimate is positive on average. The bias feeds itself, because inflated values are bootstrapped into the targets of earlier states, and it is largest where many actions have similar values and few samples, which is exactly the situation early in learning."
                        "\n\n"
                        "Double Q-learning keeps two tables, Q_A and Q_B. On each step one of them, chosen at random, is updated; it chooses the best next action, and the other table evaluates that action:"
                        "\n\n"
                        "    target for Q_A = r + γ · Q_B(s′, argmax_a′ Q_A(s′, a′))"
                        "\n\n"
                        "Because the evaluating table's errors are independent of the choice, the target is no longer systematically too high. Acting can use the sum or average of the two tables. Double DQN applies the same idea to deep Q-networks, with the online network choosing and the target network evaluating; the code in the Deep Q-networks lesson measures how large the bias is."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: the same transition, three targets",
                "body": (
                    "Near the cliff, an agent with Q(s, a) = −10 takes a step that costs r = −1 and lands in s′, whose four action values (up, right, down, left) are −12, −8, −15 and −9. Its ε-greedy policy, with ε = 0.1, happens to choose the exploratory action down, worth −15, as its next action a′. With γ = 0.95 and α = 0.5:"
                    "\n\n"
                    "- Q-learning uses the best next value, −8: the target is −1 + 0.95 × (−8) = −8.6, and Q(s, a) moves to −10 + 0.5 × (−8.6 + 10) = −9.3."
                    "\n"
                    "- SARSA uses the value of the action actually chosen, −15: the target is −1 + 0.95 × (−15) = −15.25, and Q(s, a) moves to −12.625."
                    "\n"
                    "- Expected SARSA averages over the policy: 0.9 × (−8) + 0.1 × (−12 − 8 − 15 − 9) / 4 = −8.3, so the target is −1 + 0.95 × (−8.3) = −8.885 and Q(s, a) moves to −9.4425."
                    "\n\n"
                    "Q-learning raised the estimate because it assumes the agent will act greedily next; SARSA lowered it because this time the agent did not. Averaged over many visits, SARSA's estimate settles at the value of the ε-greedy policy, which includes the occasional costly exploratory step, and Expected SARSA reaches the same expectation without the sampling noise."
                ),
            },
            "code": {
                "title": "Q-learning and SARSA on the cliff walk over five seeds",
                "source": _CODE_QSARSA,
                "explanation": (
                    "Averaged over five seeds, Q-learning collects −49.3 per episode while exploring and falls off the cliff 0.33 times per episode; SARSA collects −25.3 and falls 0.05 times. Q-learning's greedy path is the optimal 13 steps on every seed. SARSA's is 17 steps on four seeds, the route along the top row; on seed 0 its greedy policy gets stuck, a reminder that a greedy policy read from a table can fail in states it rarely visited."
                ),
            },
            "practice": [
                "In the lab notebook, rerun the training with epsilon=0.01 and compare SARSA's greedy path and both learning curves with the runs at ε = 0.1.",
                "Complete Exercise 1 of the build notebook, sarsa_update, then change train_q_learning to choose a′ before each update and use your function. Compare steps balanced over the five training seeds with Q-learning.",
                "Add Expected SARSA to the code above and report its return while exploring, its cliff falls and its greedy path lengths.",
                "Explain why Q-learning can learn from replayed old transitions while SARSA, strictly, cannot.",
            ],
            "build_step": 4,
        },
        # ── 8 ────────────────────────────────────────────────────────────────
        {
            "title": "Function approximation",
            "definition": "Representing values or policies with parameterised functions, from linear features to neural networks, so experience generalises across states too numerous to tabulate.",
            "application": "Semi-gradient TD moves the parameters towards bootstrapped targets; the features or architecture decide which states the agent treats as similar.",
            "pitfall": "Combining approximation, bootstrapping and off-policy learning, the so-called deadly triad, can make values diverge even on small problems.",
            "objectives": [
                "Write a linear value function v̂(s, w) = wᵀx(s) and apply a semi-gradient TD update to it by hand.",
                "Explain how features decide generalisation, and show that a table is linear approximation with one-hot features.",
                "Reproduce the divergence of Baird's counterexample and name the practical remedies for the deadly triad.",
            ],
            "sections": [
                {
                    "title": "From tables to features",
                    "body": (
                        "A table stores one number per state, so it learns nothing about a state it has never visited. Function approximation replaces the table with a parameterised function, most simply a linear one:"
                        "\n\n"
                        "    v̂(s, w) = wᵀ·x(s) = Σ_i w_i · x_i(s)"
                        "\n\n"
                        "where x(s) is a feature vector describing the state and w a weight vector with far fewer entries than there are states. Changing w to fix the value of one state changes the value of every state that shares its features. That is generalisation, and it is both the point and the danger."
                        "\n\n"
                        "A table is the special case of one-hot features, one feature per state. The discretised Q-table of Step 4 in the build is state aggregation, the next simplest case: each of its 18 cells is a one-hot feature shared by every continuous state that falls into it. Tile coding overlaps several such grids, offset from each other, so that nearby states share some features but not all. Radial basis functions and polynomials give smooth features, and neural networks learn their features. The linear softmax policy of Step 5 uses the raw observation (x, ẋ, θ, θ̇) as its features, which is enough for cart-pole because a linear rule already balances the pole, as the controller of Step 3 shows."
                    ),
                },
                {
                    "title": "Semi-gradient TD",
                    "body": (
                        "To fit v̂ to targets U_t one could minimise the squared error ½·(U_t − v̂(s_t, w))². Its gradient is −(U_t − v̂(s_t, w))·∇v̂(s_t, w), and for a linear v̂ the gradient ∇v̂ is simply x(s_t). With the TD target U_t = r + γ·v̂(s′, w), stochastic gradient descent gives"
                        "\n\n"
                        "    w ← w + α · [r + γ · v̂(s′, w) − v̂(s, w)] · x(s)"
                        "\n\n"
                        "The method is called semi-gradient because the target depends on w too, and that dependence is ignored: the update treats r + γ·v̂(s′, w) as a fixed label. That keeps it cheap and usually fast, but it is not the gradient of any fixed objective, and its convergence is not guaranteed in general."
                        "\n\n"
                        "For linear features and on-policy data, meaning that states are updated in proportion to how often the policy visits them, semi-gradient TD(0) does converge, to the TD fixed point, whose error is at most 1/(1 − γ) times the smallest error any weight vector can achieve. Monte Carlo targets are unbiased, so with them the update is a true stochastic gradient step and converges to that best approximation itself, at the cost of the usual higher variance."
                    ),
                },
                {
                    "title": "The deadly triad",
                    "body": (
                        "Sutton and Barto name three ingredients whose combination can make value estimates diverge: function approximation, bootstrapping and off-policy training. Any two of them can be combined safely; all three together cannot be relied upon."
                        "\n\n"
                        "Baird's counterexample, in the code below, is the classic demonstration. It has seven states, eight weights and only zero rewards, so every true value is 0 and w = 0 represents them exactly. The behaviour policy moves to every state equally often, while the target policy always moves to the seventh. Running the expected semi-gradient TD update, with states weighted as the behaviour policy visits them and next states taken from the target policy, the weight norm grows from 10.6 after 10 sweeps to 436.9 after 1000 and keeps growing. With the same features and the on-policy next states it shrinks instead. In this example, updates in the six upper states raise the shared weight w_8, which also raises the value of the seventh state that every target bootstraps from, and that state is updated too rarely, relative to how often it is used as a target, to pull its value back."
                        "\n\n"
                        "Practical remedies each weaken one ingredient: stay close to on-policy data, bootstrap from a slowly updated target network as deep Q-networks do, use multi-step returns, or use gradient-TD methods that follow a true objective."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one semi-gradient step generalises",
                "body": (
                    "Two features describe each state, a constant 1 and a second number: x(s) = (1, 0.5) for the current state and x(s′) = (1, 1.0) for the next. The weights are w = (0.2, 0.4), so v̂(s) = 0.2 + 0.2 = 0.4 and v̂(s′) = 0.2 + 0.4 = 0.6. The agent receives r = 1; with γ = 0.9 and α = 0.1,"
                    "\n\n"
                    "    δ = 1 + 0.9 × 0.6 − 0.4 = 1.14"
                    "\n"
                    "    w ← (0.2, 0.4) + 0.1 × 1.14 × (1, 0.5) = (0.314, 0.457)"
                    "\n\n"
                    "The value of s rises to 0.314 + 0.5 × 0.457 = 0.5425, as intended. But the value of s′, which was not being updated, also rises, to 0.314 + 0.457 = 0.771, because it shares both features with s. In a table only s would have changed. Here every state with a non-zero feature moved, and the next update that bootstraps from s′ will use a larger target than before."
                    "\n\n"
                    "On-policy, side effects like this are corrected as the affected states are visited in their turn. Off-policy, when s′ is bootstrapped from far more often than it is itself updated, they can accumulate, which is the mechanism behind the deadly triad."
                ),
            },
            "code": {
                "title": "Baird's counterexample: off-policy semi-gradient TD diverges",
                "source": _CODE_FA,
                "explanation": (
                    "Starting from w = (1, 1, 1, 1, 1, 1, 10, 1), the off-policy expected update grows the weight norm to 10.6 after 10 sweeps, 16.8 after 100 and 436.9 after 1000, although w = 0 represents the true values exactly. With the same features, step size and bootstrapping but on-policy next states, the norm falls to 10.249, 9.6 and then 8.71. Only the distribution of the bootstrap targets differs between the two runs."
                ),
            },
            "practice": [
                "Show that discretise from Step 4 of the build, combined with the Q-table, is linear function approximation with one-hot features: write x(s) for one observation and check that wᵀx(s) reproduces the table lookup.",
                "In the code above, reduce α to 0.001 and rerun. Does the off-policy run still diverge? What does that say about step size as a cure?",
                "Replace the TD target in Baird's example with the Monte Carlo target, which is 0 because every reward is 0, and show that the weights then converge.",
                "Add a second, offset grid to the θ bins of Step 4 in the build (tile coding with two tilings) and compare learning over the five training seeds with the single grid.",
            ],
            "build_step": 5,
        },
        # ── 9 ────────────────────────────────────────────────────────────────
        {
            "title": "Deep Q-networks",
            "definition": "Q-learning with a neural network over raw observations, stabilised by a replay buffer that breaks the correlation between consecutive samples and a target network refreshed only periodically.",
            "application": "Double Q-learning reduces the overestimation caused by the max operator; prioritised replay and dueling value and advantage heads improve sample efficiency.",
            "pitfall": "Reporting one random seed: deep RL results vary widely between seeds, so report the distribution over several runs with intervals.",
            "objectives": [
                "Write the DQN loss with a target network, and explain how experience replay and periodic target updates stabilise it.",
                "Compute DQN and Double DQN targets for the same transition, and measure the overestimation that the max operator causes.",
                "Design an evaluation protocol that reports several seeds with their spread, as Step 7 and the final experiment of the build do.",
            ],
            "sections": [
                {
                    "title": "Q-learning with a network",
                    "body": (
                        "A deep Q-network replaces the table with a neural network Q(s, a; θ). It takes the observation, for Atari games a stack of the last four preprocessed frames, and outputs one value per action, so a single forward pass scores every action. Training minimises the squared TD error over sampled transitions:"
                        "\n\n"
                        "    L(θ) = E[(r + γ · max_a′ Q(s′, a′; θ⁻) − Q(s, a; θ))²]"
                        "\n\n"
                        "The target uses a separate parameter vector θ⁻ and is treated as a constant: gradients flow only through Q(s, a; θ), the same semi-gradient as in the Function approximation lesson. Terminal transitions use the target r alone."
                        "\n\n"
                        "Because the network generalises, an update for one transition changes the values of many other states, and the targets move as the network learns. Plain online Q-learning with a network, updating on each transition as it arrives, combines all three ingredients of the deadly triad and is prone to oscillation and divergence. The two devices described next are what keep it stable enough to learn from raw pixels."
                    ),
                },
                {
                    "title": "Experience replay and target networks",
                    "body": (
                        "Two devices make the regression stable enough to work:"
                        "\n\n"
                        "- Experience replay stores recent transitions in a large buffer, up to a million in the Atari work, and trains on random minibatches drawn from it. Consecutive transitions are strongly correlated and the latest policy's data would otherwise dominate; uniform sampling from a large buffer breaks the correlation, reuses each transition many times and averages the training distribution over many past policies. Because Q-learning is off-policy, learning from old transitions is legitimate."
                        "\n"
                        "- A target network θ⁻ is a copy of the online network that is refreshed only every C steps, typically thousands of updates, or nudged slowly towards it with θ⁻ ← τ·θ + (1 − τ)·θ⁻ for a small τ. Between refreshes the regression targets stay fixed, so each phase of training is closer to an ordinary supervised problem."
                        "\n\n"
                        "Later refinements build on these. Prioritised replay samples transitions with large TD errors more often and corrects the resulting bias with importance weights. A dueling network splits the output into a state value and action advantages, Q(s, a) = V(s) + A(s, a) − mean_a′ A(s, a′), so that the value of a state is learned from every action taken in it. Multi-step targets are another common addition."
                    ),
                },
                {
                    "title": "Overestimation and Double DQN",
                    "body": (
                        "The maximum in the target picks the action whose estimate is highest, and with noisy estimates that is disproportionately often an action whose estimate is too high. Even when each estimate is unbiased, E[max_a Q̂(s′, a)] ≥ max_a E[Q̂(s′, a)], and the gap grows with the noise and with the number of actions. The inflated value then propagates backwards through bootstrapping."
                        "\n\n"
                        "Double DQN separates choosing from evaluating. The online network chooses the next action, and the target network, whose errors are largely independent of that choice, evaluates it:"
                        "\n\n"
                        "    DQN:         y = r + γ · max_a′ Q(s′, a′; θ⁻)"
                        "\n"
                        "    Double DQN:  y = r + γ · Q(s′, argmax_a′ Q(s′, a′; θ); θ⁻)"
                        "\n\n"
                        "The change costs one extra forward pass and no extra network, because the target network already exists. The code below measures the effect in the simplest setting: ten actions whose true values are all 0, each estimated from five noisy samples. The single maximum overestimates by +0.691 on average, while the double estimator is unbiased to within its standard error. Van Hasselt, Guez and Silver reported that the change reduced the overestimates and improved scores on many Atari games."
                    ),
                },
                {
                    "title": "Reporting deep RL results",
                    "body": (
                        "Deep RL results vary widely with the random seed, which fixes the network's initialisation, the exploration and the environment's randomness, and two runs of the same code can differ more than two different algorithms do. A credible report therefore:"
                        "\n\n"
                        "- trains every method with several seeds, five as a minimum and more when runs are cheap, and reports the mean with a measure of spread such as the standard deviation, the range or a bootstrap interval, never the best run alone;"
                        "\n"
                        "- evaluates the final policy on separate, fixed evaluation episodes, with exploration switched off or at a stated small ε, rather than reading performance off the training curve;"
                        "\n"
                        "- compares methods at matched environment steps or compute, with hyperparameters tuned on the same budget and on seeds that are not used for the final report."
                        "\n\n"
                        "The build's final experiment shows why. Across five fresh training seeds, REINFORCE's final policies scored 500, 500, 500, 249.6 and 500 steps: a mean of 449.9 with a sample standard deviation of 112.0 and a bootstrap interval of [349.8, 500.0]. Any one of four seeds would have reported a perfect score on its own, and the failing seed had passed the solved threshold during training before getting worse."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: DQN and Double DQN targets",
                "body": (
                    "A transition has reward r = 1, and γ = 0.99. For the next state s′ the online network gives the three actions the values (2.0, 3.1, 2.9), and the target network gives (2.2, 2.5, 3.0)."
                    "\n\n"
                    "- DQN target: the target network both chooses and evaluates, so y = 1 + 0.99 × max(2.2, 2.5, 3.0) = 1 + 0.99 × 3.0 = 3.97."
                    "\n"
                    "- Double DQN target: the online network chooses action 1, its highest at 3.1, and the target network evaluates that action, so y = 1 + 0.99 × 2.5 = 3.475."
                    "\n"
                    "- Plain Q-learning with a single network would use 1 + 0.99 × 3.1 = 4.069."
                    "\n\n"
                    "The three targets differ by up to 0.594 for a single transition. The networks disagree about which action is best, a sign that both are uncertain. DQN takes whichever estimate happens to be highest in the target network, 3.0, while Double DQN declines to trust that maximum: it asks the target network about the action the online network prefers and gets a more modest 2.5. Neither number is right on its own. The point is that the double target is not systematically too high, so errors of this kind do not accumulate through bootstrapping."
                ),
            },
            "code": {
                "title": "Measuring the max operator's overestimation",
                "source": _CODE_DQN,
                "explanation": (
                    "Every action's true value is 0, and each estimate averages five samples with standard deviation 1. Taking the maximum of the ten estimates, as the Q-learning and DQN targets do, gives +0.691 on average over 20,000 trials. Choosing with one set of estimates and evaluating with an independent set gives −0.000, unbiased to within its standard error of 0.003. The single estimator's bias is hundreds of standard errors, so it is not noise."
                ),
            },
            "practice": [
                "With evaluate_policy and bootstrap_interval from Step 7 of the build, evaluate the Q-learning agents of the final experiment with ε = 0.05 kept on during evaluation. How do the mean and the interval change compared with greedy evaluation?",
                "In the code above, vary the number of actions (2, 10, 50) and the number of samples per estimate (1, 5, 25). How does the overestimation scale with each?",
                "Sketch a DQN for cart-pole: choose a replay buffer size, minibatch size, target refresh interval and ε schedule to start from, and say which you would tune first and why.",
                "Explain why training from a replay buffer is legitimate for Q-learning but would bias a REINFORCE update like the one in Step 6 of the build.",
            ],
            "build_step": 7,
        },
        # ── 10 ───────────────────────────────────────────────────────────────
        {
            "title": "Policy gradient methods",
            "definition": "Adjusting the parameters of a stochastic action-selection rule along ∇J(θ) = E[∇ log π_θ(a|s) · G], which raises the probability of actions that were followed by high returns.",
            "application": "They handle continuous actions and stochastic policies naturally; subtracting a baseline such as V(s) reduces variance without biasing the gradient.",
            "pitfall": "Without a baseline and enough episodes per update the estimate is so noisy that learning stalls or collapses; normalise advantages and batch episodes.",
            "objectives": [
                "Derive the score-function form of the policy gradient, and the score of a linear softmax policy that Step 5 of the build checks numerically.",
                "Prove that an action-independent baseline leaves the expected gradient unchanged, and measure how much variance it removes.",
                "Implement REINFORCE with returns-to-go, a baseline and normalised advantages, and explain the job of each choice.",
            ],
            "sections": [
                {
                    "title": "The score-function gradient",
                    "body": (
                        "Let J(θ) be the expected total reward of an episode, E_τ[R(τ)], over trajectories τ = (s_0, a_0, r_1, s_1, …) produced by the policy π_θ. A trajectory's probability is a product of the start distribution, the policy's choices and the environment's transitions, and only the policy's factors depend on θ. The identity ∇p = p·∇log p, the likelihood-ratio trick, then gives"
                        "\n\n"
                        "    ∇J(θ) = E_τ[R(τ) · ∇ log p_θ(τ)] = E_τ[R(τ) · Σ_t ∇ log π_θ(a_t | s_t)]"
                        "\n\n"
                        "because the transition terms disappear from ∇log p_θ(τ). The gradient can therefore be estimated from sampled episodes, with no model of the environment and no differentiation through it. Rewards that arrive before time t cannot depend on a_t, so their terms have expectation zero and can be dropped, which leaves the returns-to-go form, E[Σ_t ∇ log π_θ(a_t | s_t)·G_t]. Using a discounted G_t, as the build does with γ = 0.99, weights distant consequences less; strictly, the gradient of the discounted objective has an extra factor γ^t on each term, which implementations usually drop."
                        "\n\n"
                        "For a linear softmax policy, π_θ(a | s) ∝ exp(sᵀθ_a), the score is ∇ log π_θ(a | s) = s·(e_a − π_θ(· | s))ᵀ, the outer product of the features with 'chosen action minus probabilities'. Step 5 of the build derives it and checks it against central differences, to a relative error of 4.5e-11."
                    ),
                },
                {
                    "title": "Why a baseline does not bias the gradient",
                    "body": (
                        "Subtracting any baseline b(s) that does not depend on the action leaves the expected gradient unchanged, because the score has mean zero under the policy:"
                        "\n\n"
                        "    E_(a∼π)[∇ log π_θ(a | s) · b(s)] = b(s) · Σ_a ∇π_θ(a | s) = b(s) · ∇ Σ_a π_θ(a | s) = b(s) · ∇1 = 0"
                        "\n\n"
                        "So E[∇ log π·(G_t − b(s_t))] = E[∇ log π·G_t] for any such b, while the variance can fall sharply. Without a baseline, every action in an episode with positive returns is pushed up, good or bad, and only their relative sizes sort them out over many samples. With b close to the expected return, actions that did better than usual are pushed up and those that did worse are pushed down, within a single sample. The state value V^π(s) is the natural choice, and G_t − V^π(s_t) is then an estimate of the advantage A^π(s_t, a_t) = Q^π(s_t, a_t) − V^π(s_t)."
                        "\n\n"
                        "The baseline must not depend on the action, and to be exactly unbiased it must not depend on the sample it is applied to either. Step 6 of the build measures both effects: a baseline from a separate batch cuts the total variance from 204.3 to 139.8 with no detectable change in the mean, while one averaged within the same batch cuts it to 91.9 but shrinks every entry of the mean gradient by 18% to 36%."
                    ),
                },
                {
                    "title": "REINFORCE, step by step",
                    "body": (
                        "The build's agent starts from θ = 0, so that both actions are equally likely, and repeats:"
                        "\n\n"
                        "1. Run N episodes with the current stochastic policy π_θ."
                        "\n"
                        "2. Compute every episode's returns-to-go G_t with discount γ."
                        "\n"
                        "3. Set the baseline b_t to the mean of G_t over the episodes that reached step t, and the advantages to A_t = G_t − b_t."
                        "\n"
                        "4. Normalise all the advantages of the batch to mean 0 and standard deviation 1."
                        "\n"
                        "5. Estimate ĝ = (1/N)·Σ_episodes Σ_t ∇ log π_θ(a_t | s_t)·A_t and step uphill, θ ← θ + η·ĝ."
                        "\n\n"
                        "With N = 10, γ = 0.99, η = 0.5 and 50 updates, the cart-pole agent's first 50 training episodes average 41.9 steps and its last 50 the full 500. Each choice has a job. Batching averages out some noise before every step. Normalising makes one step size work while returns grow from tens to hundreds as the policy improves. The update climbs J, so it is gradient ascent. And the episodes must come from the current policy: REINFORCE is on-policy, so each batch is used for one step and then discarded, which is why policy gradients need many more episodes than value methods that can replay old data."
                    ),
                },
                {
                    "title": "Variance, step size and the limits of REINFORCE",
                    "body": (
                        "REINFORCE's estimates are unbiased but noisy, and three things make the noise worse: long episodes, because each return-to-go sums many random rewards; small batches; and rewards whose scale drifts during training. The symptoms are learning curves that wander, that collapse after progress, or that differ wildly between seeds. The build's final experiment shows a collapse: on seed 103, REINFORCE passed the solved threshold at episode 415 and then fell back, averaging 179.6 steps over its last 50 training episodes."
                        "\n\n"
                        "The step size is the most dangerous setting. A policy-gradient step changes the action probabilities in every state at once, and a step that is too large can move the policy somewhere it collects poor data, from which the next gradient estimate is poor as well; there is no buffer of good experience to pull it back. Remedies include smaller steps, larger batches, a learned value baseline, gradient clipping and, most effectively, limiting how far each update may move the policy, the idea behind trust-region methods and PPO in the next lesson."
                        "\n\n"
                        "Policy gradients keep their place because they handle continuous actions naturally, for example with a Gaussian policy whose score is (a − μ_θ(s))·∇μ_θ(s) / σ², and because small parameter changes give small changes in behaviour."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: one REINFORCE step on a bandit",
                "body": (
                    "A three-armed bandit has a softmax policy with preferences θ = (0, 0, 0), so each arm is chosen with probability 1/3. The agent pulls arm 2 and receives reward 4, and its baseline, the average reward so far, is 2. The score for arm 2 is e_2 − π = (−1/3, −1/3, 2/3), so the gradient estimate is (4 − 2) × (−1/3, −1/3, 2/3) = (−0.667, −0.667, 1.333). A step of size 0.1 gives θ = (−0.0667, −0.0667, 0.1333) and new probabilities (0.3104, 0.3104, 0.3792): arm 2 has become more likely and the others less."
                    "\n\n"
                    "Without the baseline the gradient would be 4 × (−1/3, −1/3, 2/3), twice as large, and arm 2's probability would jump to 0.4272. That is fine if arm 2 really is good, but the baseline earns its keep on bad outcomes. Suppose instead the agent had pulled arm 0 and received 1, below the baseline. With the baseline the gradient is (1 − 2) × (2/3, −1/3, −1/3) = (−0.667, 0.333, 0.333), which makes arm 0 less likely, the right lesson. Without it the gradient is (0.667, −0.333, −0.333), which makes arm 0 more likely simply because its reward was positive. Only averaging over many samples would undo that, and that averaging is the variance the baseline removes."
                ),
            },
            "code": {
                "title": "A baseline keeps the mean gradient and cuts its variance",
                "source": _CODE_PG,
                "explanation": (
                    "Over 100,000 one-sample gradient estimates at θ = 0, both estimators average close to the exact gradient (−0.333, 0, 0.333): (−0.337, 0.004, 0.333) without a baseline and (−0.334, 0.001, 0.333) with b = J = 2. The total variance falls from 3.569 to 0.893, a factor of four. Every reward here is positive, so without a baseline every sampled action is pushed up, and the estimate relies on the sizes of those pushes to tell the arms apart."
                ),
            },
            "practice": [
                "In Step 5 of the build notebook, break log_policy_gradient on purpose by dropping the probabilities from it, and report the relative error that numerical_gradient now reveals.",
                "In train_reinforce (Step 6 of the build), remove the normalisation of the advantages and find a step size that still learns with seed 0. How sensitive is the result to that step size?",
                "Using a two-armed bandit, show that a baseline that depends on the action, b = Q(s, a), destroys the gradient: compute the expected update and explain the result.",
                "Add a learned linear value baseline V(s) = wᵀs + c, fitted by least squares on each batch, to train_reinforce, and compare it with the time baseline over the five training seeds of the build's final experiment.",
            ],
            "build_step": 6,
        },
        # ── 11 ───────────────────────────────────────────────────────────────
        {
            "title": "Actor-critic and PPO",
            "definition": "A policy updated with advantage estimates from a learned value function, where a clipped probability-ratio objective keeps each update close to the previous policy.",
            "application": "Generalised advantage estimation with the clipped surrogate makes PPO a robust default for simulated control and for fine-tuning language models from human feedback.",
            "pitfall": "Treating its hyperparameters as universal: the clip range, epochs per batch and normalisation details change results as much as the choice of algorithm.",
            "objectives": [
                "Compute a one-step actor-critic update from a TD error, and generalised advantage estimates for any λ.",
                "Evaluate PPO's clipped surrogate objective for given probability ratios and advantages, and explain where its gradient is zero.",
                "List the PPO implementation choices that change results, and design a fair comparison of two settings over seeds.",
            ],
            "sections": [
                {
                    "title": "From REINFORCE to actor-critic",
                    "body": (
                        "REINFORCE waits for the end of an episode and weights each action by a Monte Carlo return. An actor-critic method learns a value function, the critic, alongside the policy, the actor, and uses it to judge actions sooner and with less noise. The simplest version uses the TD error as its advantage estimate:"
                        "\n\n"
                        "    δ_t = r_(t+1) + γ · V_w(s_(t+1)) − V_w(s_t)"
                        "\n"
                        "    critic:  w ← w + α_w · δ_t · ∇V_w(s_t)"
                        "\n"
                        "    actor:   θ ← θ + α_θ · δ_t · ∇ log π_θ(a_t | s_t)"
                        "\n\n"
                        "If V_w were exactly V^π, the TD error would be an unbiased estimate of the advantage, because E[δ_t | s_t, a_t] = Q^π(s_t, a_t) − V^π(s_t). With a learned critic it is biased but has much lower variance than G_t − b, and it allows an update after every step rather than once per episode."
                        "\n\n"
                        "The time baseline of Step 6 in the build is a crude critic: it predicts the return from the time step alone. A learned V(s) also uses the state, which removes more of the variance. The price is a second set of parameters to fit, and a new source of error that misleads the actor whenever the critic is wrong."
                    ),
                },
                {
                    "title": "Generalised advantage estimation",
                    "body": (
                        "Generalised advantage estimation (GAE) interpolates between the TD-error advantage and the Monte Carlo one with a parameter λ between 0 and 1:"
                        "\n\n"
                        "    Â_t = Σ_(l≥0) (γλ)^l · δ_(t+l),   computed backwards as   Â_t = δ_t + γλ · Â_(t+1)"
                        "\n\n"
                        "With λ = 0 it is the TD error δ_t: low variance, biased by the critic. With λ = 1 the sum telescopes to G_t − V(s_t), the Monte Carlo return minus the baseline: unbiased whatever V is, but high-variance. The PPO paper's continuous-control experiments used λ = 0.95 with γ = 0.99, a common starting point."
                        "\n\n"
                        "The code below checks both ends on a four-step episode. With λ = 0 the estimates equal the TD errors (0.4, 0.08, 0.42, 0.2), and with λ = 1 they equal the returns minus the values (0.958, 0.62, 0.6, 0.2) exactly. At an episode boundary the recursion must restart: after a terminated step the bootstrap value is 0, while after a truncated step it should be the value of the last state, the same distinction as in the build's Q-learning target and in Exercise 2 of the build notebook, bootstrapped_returns."
                    ),
                },
                {
                    "title": "PPO's clipped surrogate objective",
                    "body": (
                        "Policy-gradient steps that are too large can wreck a policy. PPO limits each update through the probability ratio between the new and the old policy, r_t(θ) = π_θ(a_t | s_t) / π_old(a_t | s_t), and maximises"
                        "\n\n"
                        "    L_CLIP(θ) = E_t[ min( r_t(θ) · Â_t ,  clip(r_t(θ), 1 − ε, 1 + ε) · Â_t ) ]"
                        "\n\n"
                        "with ε = 0.2 a common default. At r_t = 1 its gradient equals the ordinary policy gradient. The minimum makes the objective pessimistic. For a positive advantage, raising the action's probability stops paying once r_t exceeds 1 + ε; for a negative advantage, lowering it stops paying below 1 − ε. In those regions the sample's gradient is zero, so once its ratio has left the clip range in the direction it favours, the sample stops pulling; a single large step, or the pull of other samples, can still carry the ratio further. Moves in the opposite direction are not clipped: if an update has made a bad action more likely, r_t > 1 + ε with Â_t < 0, the full penalty applies."
                        "\n\n"
                        "Because the objective stays sensible away from π_old, PPO can take several epochs of minibatch gradient steps on each batch of experience. That makes it far more sample-efficient than one-step REINFORCE while keeping it simple: it needs no second-order optimisation, unlike the trust-region methods it was designed to approximate."
                    ),
                },
                {
                    "title": "What actually matters in PPO",
                    "body": (
                        "PPO's results depend on implementation details that descriptions of the algorithm often mention only in passing:"
                        "\n\n"
                        "- the clip range ε and the number of epochs and minibatches per batch, which together set how far each update moves;"
                        "\n"
                        "- advantage normalisation per minibatch, and whether the value loss is clipped as well;"
                        "\n"
                        "- the learning-rate schedule and gradient-norm clipping;"
                        "\n"
                        "- observation and reward normalisation, usually with running statistics;"
                        "\n"
                        "- the entropy bonus that keeps the policy exploring, and the weight of the value loss when actor and critic share a network;"
                        "\n"
                        "- how truncated episodes are bootstrapped in GAE."
                        "\n\n"
                        "The practical consequence is the same as for seeds. When comparing two settings, change one thing at a time, keep the evaluation protocol fixed, and report several seeds per setting, with the spread."
                        "\n\n"
                        "When PPO fine-tunes a language model from human feedback, the reward comes from a learned reward model, and the objective usually adds a penalty on the divergence between the tuned model and the original one. The penalty discourages the policy from drifting into outputs that score highly with the reward model but not with people: reward hacking, as in the first lesson, in a new form."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: clipping one sample",
                "body": (
                    "A critic with V(s) = 2.0 sees a transition with reward 1 to a state with V(s′) = 1.5, and γ = 0.9, so the advantage estimate is the TD error δ = 1 + 0.9 × 1.5 − 2.0 = 0.35. The old policy gave the action probability π_old(a | s) = 0.25, and after a few gradient steps on the batch the new policy gives it 0.35, a ratio of r = 0.35 / 0.25 = 1.4."
                    "\n\n"
                    "With ε = 0.2 the unclipped term is 1.4 × 0.35 = 0.49 and the clipped term 1.2 × 0.35 = 0.42. The objective takes the minimum, 0.42, which does not change as θ moves near this point, so this sample no longer pushes the probability up: the policy has already moved as far as PPO allows in the direction the sample favours."
                    "\n\n"
                    "Now suppose the advantage were −1 and the new probability 0.2, a ratio of 0.8. The unclipped and clipped terms are both −0.8, and once the ratio falls below 0.8 the clipped term wins the minimum and the push stops. If instead an update had raised this bad action's probability to 0.3, a ratio of 1.2 with Â = −1, the objective would be −1.2, and at any higher ratio the unclipped term would win the minimum and keep pushing back. Clipping removes the incentive to overshoot, not the correction of mistakes."
                ),
            },
            "code": {
                "title": "Generalised advantages and the clipped objective",
                "source": _CODE_PPO,
                "explanation": (
                    "For the four-step episode, λ = 0 returns the TD errors (0.4, 0.08, 0.42, 0.2) and λ = 1 returns exactly the Monte Carlo returns minus the values (0.958, 0.62, 0.6, 0.2), with λ = 0.95 in between. In the clipping table a positive advantage gains nothing beyond ratio 1.2, so ratio 1.5 scores +1.20, and a negative one is floored at ratio 0.8, so ratio 0.5 scores −0.80, while ratio 1.5 with a negative advantage keeps its full penalty, −1.50."
                ),
            },
            "practice": [
                "Give train_reinforce in Step 6 of the build a learned linear critic, V(s) = wᵀs + c fitted by least squares on each batch, and use G_t − V(s_t) as the advantage. Compare the five training seeds with the time baseline.",
                "Use bootstrapped_returns from Exercise 2 of the build notebook to compute GAE with λ = 1 for a truncated episode, and check that it equals the bootstrapped returns minus the values.",
                "Plot L_CLIP against the ratio for Â = +1 and Â = −1 with ε = 0.2, and mark the ranges where its gradient is zero.",
                "Design an experiment that compares ε = 0.1 and ε = 0.3 for PPO on cart-pole fairly: fix the seeds, the evaluation protocol and the budget, and say what result would convince you that one is better.",
            ],
            "build_step": 6,
        },
        # ── 12 ───────────────────────────────────────────────────────────────
        {
            "title": "Offline and model-based RL",
            "definition": "Learning a policy from a fixed log of past decisions without new interaction, or learning a dynamics model and planning or generating simulated experience with it.",
            "application": "Offline methods suit healthcare, recommendation and robotics logs where exploration is unsafe, and conservative variants penalise actions the data never shows; learned models reduce costly real interaction.",
            "pitfall": "Applying off-policy algorithms naively to logged data overestimates actions the data never contains, and model errors compound over long planning horizons.",
            "objectives": [
                "Explain distributional shift in offline RL, and why naive Q-learning on a fixed log overestimates actions the log rarely contains.",
                "Choose an action from logged data with a pessimistic, count-based correction, and name the main families of offline methods.",
                "Fit a dynamics model from logged transitions, measure how its error compounds over a rollout, and describe how model-based methods limit that error.",
            ],
            "sections": [
                {
                    "title": "Learning from a fixed log",
                    "body": (
                        "In offline, or batch, reinforcement learning the agent receives a dataset of transitions (s, a, r, s′) collected by some behaviour policy, such as past clinical decisions or a recommender's logs, and must produce a better policy without collecting more data. That rules out the trial and error that online methods rely on to correct their mistakes."
                        "\n\n"
                        "The central difficulty is distributional shift. A learned policy that differs from the behaviour policy visits states and takes actions that the log covers thinly or not at all. Q-learning's target, r + γ·max_a′ Q(s′, a′), takes a maximum over all actions, including those never logged in s′. Their values come only from the function approximator's extrapolation, and the maximum selects precisely the ones that happen to be overestimated. Online, the agent would try those actions, be disappointed and correct the values. Offline, nothing corrects them, and the errors propagate backwards through bootstrapping. The result is a policy that looks excellent by its own estimates and performs poorly when deployed."
                        "\n\n"
                        "Evaluating an offline policy is hard for the same reason: its value must be estimated from data it did not generate, with off-policy evaluation methods such as importance sampling, whose variance grows quickly as the two policies diverge."
                    ),
                },
                {
                    "title": "Staying close to the data",
                    "body": (
                        "Offline methods counter distributional shift in a few ways, each a form of caution about what the data does not show:"
                        "\n\n"
                        "- Behaviour cloning imitates the logged actions by supervised learning. It is safe but cannot improve on the behaviour policy, although filtering or weighting the log towards high-return episodes helps."
                        "\n"
                        "- Policy constraints keep the learned policy close to the behaviour policy, for example by penalising the divergence between them, or by restricting the maximum in the target to actions the data supports."
                        "\n"
                        "- Conservative value estimates push down the values of actions the data does not support, so that unsupported actions look worse rather than better; conservative Q-learning adds such a penalty to its training loss."
                        "\n"
                        "- Uncertainty-based methods estimate how far each value can be trusted, with an ensemble of models or with visit counts, and act on a lower confidence bound."
                        "\n\n"
                        "All of these trade some potential improvement for reliability, and the right amount of caution depends on how good and how varied the log is. A log from a single deterministic policy supports little improvement; a log from many varied decision makers supports more. Always report results against the behaviour policy's own performance, which is the first baseline any offline method must beat."
                    ),
                },
                {
                    "title": "Model-based reinforcement learning",
                    "body": (
                        "A model-based agent learns the environment itself: a transition model, often a prediction s′ ≈ f̂(s, a) or a probability distribution around one, and a reward model R̂(s, a). It can then use the model in two ways:"
                        "\n\n"
                        "- Planning: at each step, search over action sequences in the model, execute the first action of the best sequence, observe the real result and plan again, as model-predictive control does."
                        "\n"
                        "- Generating experience: train a model-free learner on simulated transitions as well as real ones, the Dyna idea, so that each real interaction is used many times."
                        "\n\n"
                        "Both reduce the amount of real interaction needed, which matters when interaction is slow, costly or risky. Cart-pole in the build is the extreme case. Step 2 writes the exact model down from physics, and with an exact model an agent could plan instead of learning by trial and error. Model-based reinforcement learning starts from the other end: the equations are unknown and must be fitted to logged transitions, which also makes it a natural fit for offline settings, where the log is all there is."
                    ),
                },
                {
                    "title": "Compounding model error",
                    "body": (
                        "A model with a small one-step error can still be useless for planning, because a rollout feeds each prediction back in as the next input. Errors compound, and in unstable systems such as an inverted pendulum they grow quickly with the horizon. The rollout also drifts into states the model never saw, where its predictions are pure extrapolation."
                        "\n\n"
                        "The code below fits a linear model to 3000 random cart-pole transitions. Its one-step error is 1.0e-03, yet rolled forward with the true sequence of pushes its mean state error is 4.2e-03 after 10 steps, 1.1e-01 after 25 and 7.7 after 50, by which time the true pole has swung far outside the region the log covered."
                        "\n\n"
                        "Practical model-based methods therefore keep model rollouts short and branch them from real states instead of simulating whole episodes; replan after every real step, so that observation corrects the drift; train an ensemble of models and treat their disagreement as uncertainty, avoiding or penalising states where they disagree; and, offline, subtract an uncertainty penalty from the predicted reward so that the planner does not exploit the model's errors, the model-based counterpart of conservative value estimates."
                    ),
                },
            ],
            "example": {
                "title": "Worked example: choosing an action from a log",
                "body": (
                    "A log records two actions in the same situation. Action A was taken 1000 times with an average reward of 0.50; action B only 3 times, with an average of 0.70. Unknown to the analyst, B's true mean is 0.40: its three samples were lucky."
                    "\n\n"
                    "A naive greedy choice picks B, because 0.70 > 0.50, which is exactly the overestimation of rarely logged actions that offline methods must avoid. A pessimistic choice subtracts an uncertainty penalty that shrinks with the number of samples. If rewards have a standard deviation of about 1, the standard error of a mean of n samples is about 1/√n, so take the lower bound mean − 1/√n:"
                    "\n\n"
                    "- for A, 0.50 − 1/√1000 = 0.50 − 0.0316 = 0.468;"
                    "\n"
                    "- for B, 0.70 − 1/√3 = 0.70 − 0.577 = 0.123."
                    "\n\n"
                    "The pessimistic rule picks A. It does not claim that B is bad, only that the log cannot show B is good. If B really were better, more data would raise its lower bound, and the decision would change once the evidence justified it. Conservative offline methods apply the same principle to Q-values: the values of actions the data supports weakly are pushed down, so the maximum in the bootstrap target, and the final policy, prefer actions the log actually backs."
                ),
            },
            "code": {
                "title": "Compounding error of a learned cart-pole model",
                "source": _CODE_OFFLINE,
                "explanation": (
                    "A linear model fitted by least squares to 3000 logged transitions predicts one step ahead with an RMS error of 1.0e-03. Rolled forward from new start states with the true pushes, its mean state error is 2.1e-03 after 1 step, 4.2e-03 after 10, 1.1e-01 after 25 and 7.7e+00 after 50. By step 50 the true pole has swung far outside the logged range: its median |θ| is 2.54 rad, against at most 0.2 in the log."
                ),
            },
            "practice": [
                "Make an offline dataset with the build notebook: log 200 cart-pole episodes of the random policy with run_episode (Step 1), train a Q-table on the logged transitions only, and evaluate its greedy policy with evaluate_policy (Step 7). How does it compare with the online agent of Step 4?",
                "Repeat the worked example's decision with a penalty of 2/√n instead of 1/√n, and find how many samples of B, still averaging 0.70, it would take before the pessimistic rule picks B.",
                "In the code above, fit the model only to transitions with |θ| ≤ 0.05 and repeat the rollouts. Does the error after 10 and 25 steps grow or shrink, and why?",
                "Plan with the exact model from Step 2 of the build: at each step, simulate both pushes followed by 20 steps of the controller from Step 3, and choose the push whose simulated pole stays more upright. Measure steps balanced.",
            ],
            "build_step": 2,
        },
    ],
    "references": [
        {"title": "Sutton and Barto, Reinforcement Learning: An Introduction, 2nd edition (free book)", "url": "http://incompleteideas.net/book/the-book-2nd.html"},
        {"title": "OpenAI Spinning Up in Deep RL (free course)", "url": "https://spinningup.openai.com/en/latest/"},
        {"title": "Watkins and Dayan (1992), Q-learning", "url": "https://doi.org/10.1007/BF00992698"},
        {"title": "Mnih et al. (2013), Playing Atari with Deep Reinforcement Learning", "url": "https://arxiv.org/abs/1312.5602"},
        {"title": "van Hasselt, Guez and Silver (2015), Deep Reinforcement Learning with Double Q-learning", "url": "https://arxiv.org/abs/1509.06461"},
        {"title": "Schulman et al. (2015), High-Dimensional Continuous Control Using Generalized Advantage Estimation", "url": "https://arxiv.org/abs/1506.02438"},
        {"title": "Schulman et al. (2017), Proximal Policy Optimization Algorithms", "url": "https://arxiv.org/abs/1707.06347"},
        {"title": "Levine et al. (2020), Offline Reinforcement Learning: Tutorial, Review, and Perspectives", "url": "https://arxiv.org/abs/2005.01643"},
        {"title": "Gymnasium documentation (standard environment interface)", "url": "https://gymnasium.farama.org/"},
    ],
    "capstone": {
        "title": "An agent in a configurable environment",
        "brief": "Implement a configurable environment, such as a gridworld with stochastic moves and hazards or an inventory-control simulator, behind a reset and step interface; then compare a dynamic-programming solution, tabular Q-learning or SARSA, and a policy-gradient or DQN agent across seeds and environment settings.",
        "deliverables": [
            "An environment with documented states, actions, rewards and configuration parameters, and unit tests of its transitions",
            "Agents trained with logged hyperparameters over at least five seeds each",
            "Learning curves with confidence bands, compared with the dynamic-programming optimum wherever it is computable",
            "A reward-design analysis: a loophole you found or anticipated and how the reward or constraints close it",
        ],
        "rubric": [
            "Results are reported over seeds with uncertainty, not from a single run",
            "Agents are compared at matched environment steps or compute",
            "The environment is tested independently of the agents that learn in it",
            "Generalisation is checked on environment settings that were not used for tuning",
        ],
    },
    "ethical_note": (
        "Agents optimise exactly the reward they are given and will exploit any loophole in it. Do not deploy a "
        "learned policy that acts on people or physical systems without constraints, human oversight and "
        "extensive testing in simulation, and remember that policies learned from logs inherit the biases of "
        "the past decisions in them."
    ),
    "notebook_title": "From Bellman equations to Q-learning and policy gradients",
    "notebook_description": (
        "Solves Sutton and Barto's cliff walk exactly with policy evaluation and value iteration, then learns it with "
        "Q-learning and SARSA to show why the on-policy agent takes the safer route, and ends with a softmax policy "
        "gradient on a three-armed bandit; the exercises add TD(0) and first-visit Monte Carlo."
    ),
    "notebook_authored": True,
    "from_scratch": {
        "title": "Build a cart-pole environment and two learning agents",
        "summary": (
            "You build a complete reinforcement-learning experiment with nothing but NumPy: an environment with a Gymnasium-style reset and step, the cart-pole physics from its equations of motion, a random policy and a hand-written controller as baselines, a tabular Q-learning agent on a discretised state, a REINFORCE agent with a linear softmax policy, an evaluation over several training seeds, and a reward that an agent learns to game."
            "\n\n"
            "Writing and testing each piece yourself is how you learn where reinforcement-learning experiments go wrong: a sign error in the physics, a truncated episode treated as terminal, a gradient that was never checked, a result from one lucky seed, a reward that pays for the wrong thing. You need NumPy, the derivative of a softmax, and the lessons on returns, Q-learning and policy gradients."
        ),
        "notebook": {
            "path": "reinforcement-learning/build_from_scratch.ipynb",
            "title": "Build it from scratch: a cart-pole environment and two learning agents",
            "description": (
                "A guided NumPy notebook in eight steps with 20 functions to write, each checked against a hidden reference: "
                "the environment and its physics tests, baselines, tabular Q-learning, a numerically checked policy gradient, "
                "REINFORCE, multi-seed evaluation with bootstrap intervals and a reward-hacking experiment, ending with both "
                "agents trained on five fresh seeds."
            ),
        },
        "estimated_minutes": 180,
        "steps": [
            {
                "title": "A Gym-style environment and an episode runner",
                "goal": "Fix the interface every later piece uses, reset(seed) returning the first observation and step(action) returning observation, reward, terminated, truncated and info, and write the loop that runs and records one episode.",
                "you_write": ["run_episode(env, policy, seed)"],
                "check": "On the LineWalk test environment, always_right from seed 0 terminates after 2 steps with rewards [-1, 10] and return 9, while always_left is truncated after 10 steps with return -10.",
            },
            {
                "title": "Cart-pole physics from scratch",
                "goal": "Implement the equations of motion of Gymnasium's CartPole-v1 with Euler integration and its termination rule, wrap them in an environment class, and test the physics without any agent.",
                "you_write": [
                    "cartpole_accelerations(state, force)",
                    "euler_step(state, force, tau=TAU)",
                    "is_terminated(state)",
                ],
                "check": "Pushing right from rest gives accelerations of 9.7561 m/s² for the cart and -14.6341 rad/s² for the pole, and test_physics passes: the equilibrium stays put, the signs are right, and the mirror-symmetry error over 1000 random states is exactly 0.",
            },
            {
                "title": "Baselines: a random policy and a hand-written controller",
                "goal": "Measure what no learning and a few lines of physics intuition achieve, so that every later learning curve has a scale.",
                "you_write": ["linear_controller(observation, gains)"],
                "check": "Over the 20 evaluation episodes the random policy balances for 18.1 steps on average, the angle-only controller for 46.5, and the controller with gains (0, 0, 1, 0.5) for 500 in every episode.",
            },
            {
                "title": "Tabular Q-learning on a discretised state",
                "goal": "Cut the pole's angle and angular velocity into 18 cells and train a Q-table with ε-greedy exploration, dropping the bootstrap term only for terminated transitions.",
                "you_write": [
                    "discretise(observation, edges)",
                    "q_learning_update(q_sa, reward, q_next, terminated, alpha, gamma)",
                ],
                "check": "With seed 0, training episodes average 22.3 steps over the first 100 episodes and 500 over the last 100, and the greedy policy balances for 500 steps in all 20 evaluation episodes.",
            },
            {
                "title": "A linear softmax policy and its gradient",
                "goal": "Write a differentiable policy, derive the gradient of its log-probability, and check the derivation against central differences.",
                "you_write": [
                    "softmax_policy(theta, observation)",
                    "log_policy_gradient(theta, observation, action)",
                    "numerical_gradient(f, theta, eps=1e-6)",
                ],
                "check": "The derived and numerical gradients agree to a relative error of 4.5e-11, and a logit of 1000 gives the probabilities [0, 1] instead of nan.",
            },
            {
                "title": "REINFORCE with returns-to-go and a baseline",
                "goal": "Estimate the policy gradient from batches of episodes, measure what a baseline does to its variance, and train the policy.",
                "you_write": [
                    "returns_to_go(rewards, gamma)",
                    "time_baseline(returns_list)",
                    "reinforce_gradient(theta, episodes, advantages)",
                ],
                "check": "At θ = 0 a baseline from a separate batch cuts the total variance of the gradient estimate from 204.3 to 139.8; trained with seed 0, the first 50 episodes average 41.9 steps, the last 50 reach 500, and the greedy policy balances for 500 steps in every evaluation episode.",
            },
            {
                "title": "Evaluation over several seeds",
                "goal": "Evaluate every policy on the same fixed start states with exploration switched off, and put a bootstrap interval around each mean.",
                "you_write": [
                    "evaluate_policy(env, policy, seeds)",
                    "bootstrap_interval(values, n_resamples=10_000, seed=0)",
                ],
                "check": "The random policy scores a mean of 18.1 with a 95% interval of [15.9, 20.5]; the controller and both seed-0 agents score 500 in every episode, an interval of [500.0, 500.0].",
            },
            {
                "title": "Reward design: a reward the agent games",
                "goal": "Train on a quadratic cost that seems to describe the goal, watch the agent exploit the episode boundary, and repair the reward.",
                "you_write": [
                    "quadratic_cost(observation, terminated)",
                    "survival_reward(observation, terminated)",
                ],
                "check": "Trained on a quadratic cost with an effort charge, Q-learning drops the pole after 8.9 to 9.4 steps on its three seeds, and its discounted return of about -0.28 beats every policy that balances for 50 steps or more, since effort alone then costs 0.395, including a tuned controller at -1.025; on the repaired reward two of three seeds balance for 500 steps and seed 0 for 154.6.",
            },
        ],
        "outcome": (
            "A working cart-pole experiment written from scratch. On five fresh training seeds tabular Q-learning balanced for "
            "the full 500 steps in every evaluation episode, while REINFORCE averaged 449.9 steps (sample standard deviation "
            "112.0) because one seed collapsed to 249.6 after solving the task; trained on a quadratic cost with an effort "
            "charge, Q-learning learned to drop the pole within 10 steps on all three seeds tried."
        ),
    },
}
