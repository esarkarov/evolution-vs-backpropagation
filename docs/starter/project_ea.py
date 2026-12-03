"""NEECAI final project: train the network with an EVOLUTIONARY ALGORITHM.

Implement run_ea() below (with any helper functions you need: selection, crossover, mutation...).
Do not change the data loading, targets(), forward(), accuracy() or fitness(): they are shared with
project_mlp.py so that both methods are measured the same way.
Rules: NumPy only (no EA libraries). Never use the test set inside run_ea().
Check your work with:   python check_solution.py ea
"""
import numpy as np

d = np.load("moons_splits.npz")
X_train, y_train = d["X_train"], d["y_train"]
X_valid, y_valid = d["X_valid"], d["y_valid"]
X_test,  y_test  = d["X_test"],  d["y_test"]

train_set = (X_train, y_train)
valid_set = (X_valid, y_valid)
test_set  = (X_test,  y_test)

# ----------------------------------------------------------------

INn, HIDn, OUTn = 2, 4, 2   # topology: 2-4-2 for Parts A and B; set HIDn = 2 for Part C

individual_size = INn*HIDn + HIDn + HIDn*OUTn + OUTn   # one gene per weight and bias


def targets(y):
    """±1 one-hot targets: class 0 -> (+1, -1), class 1 -> (-1, +1)."""
    T = np.empty((len(y), 2))
    T[y == 0] = [ 1., -1.]
    T[y == 1] = [-1.,  1.]
    return T


def forward(weights, X):
    """weights: a flat genome of individual_size numbers.
    X: one point, shape (2,), or many points, shape (n, 2). Returns the outputs only, shape (2,) or (n, 2).
    Note: in project_mlp.py, forward() returns (hidden activations, outputs)."""
    i = 0
    Wih = weights[i:i + INn*HIDn].reshape(INn, HIDn);   i += INn*HIDn
    bh  = weights[i:i + HIDn];                          i += HIDn
    Who = weights[i:i + HIDn*OUTn].reshape(HIDn, OUTn); i += HIDn*OUTn
    bo  = weights[i:i + OUTn]
    return np.tanh(np.tanh(X @ Wih + bh) @ Who + bo)   # outputs


def accuracy(individual, data):
    """Both outputs on the correct side of zero (matches the ±1 targets)."""
    X_, y_ = data
    out = forward(individual, X_)
    sign_target = np.where(y_[:, None] == np.array([0, 1]), 1, -1)   # class 0 -> (+1,-1), class 1 -> (-1,+1)
    return np.mean(np.all(np.sign(out) == sign_target, axis=1))


def fitness(individual, data):
    """RMSE between the network's outputs and the ±1 one-hot targets. Lower is better.
    One call on train_set = one network evaluation = 1 unit of cost."""
    X_, y_ = data
    reference = targets(y_)
    outputs = forward(individual, X_)
    return np.sqrt(np.mean((outputs - reference)**2))   # RMSE

# ----------------------------------------------------------------
# IMPLEMENT HERE YOUR EVOLUTIONARY ALGORITHM


def run_ea(seed=0):
    """Evolve one network from a random population. Choose your own representation details and operators
    (selection, crossover, mutation, replacement, population size, stopping rule). Selection must use
    fitness() on the TRAINING set only; use the VALIDATION set to stop and to choose which individual to return.
    Returns (best, history):
      best    : the genome you keep, a NumPy array of individual_size numbers;
      history : array with one row per generation and three columns
                [cost so far, best train RMSE, valid accuracy of the individual you would keep now],
                where cost = number of fitness() evaluations on the training set so far.
    Use np.random.default_rng(seed) for ALL randomness, so the same seed gives the same result."""
    raise NotImplementedError("run_ea() is not implemented yet")


if __name__ == "__main__":
    # Your experiments go here, so that importing this file (as check_solution.py does) runs nothing.
    best, history = run_ea(seed=0)
    print(f"train {accuracy(best, train_set):.3f}  valid {accuracy(best, valid_set):.3f}")
