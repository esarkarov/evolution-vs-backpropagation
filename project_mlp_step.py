"""NEECAI final project: train the network with BACKPROPAGATION.

Implement gradients() and train() below. Do not change the data loading, targets(), forward(),
rmse() or accuracy(): they are shared with project_ea.py so that both methods are measured the same way.
Rules: NumPy only (no scikit-learn models, PyTorch, TensorFlow...). Never use the test set inside train().
Check your work with:   python check_solution.py mlp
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

step = lambda z: np.where(z > 0, 1.0, -1.0)
step_derivative = lambda z: np.zeros_like(z)


def targets(y):
    """±1 one-hot targets: class 0 -> (+1, -1), class 1 -> (-1, +1)."""
    T = np.empty((len(y), 2))
    T[y == 0] = [ 1., -1.]
    T[y == 1] = [-1.,  1.]
    return T


def init_params(rng):
    """The network's parameters, as a dict of arrays:
       Wih (INn, HIDn), bh (HIDn,), Who (HIDn, OUTn), bo (OUTn,).
    Weights scaled by 1/sqrt(fan-in) so tanh does not saturate at the start; biases start at zero."""
    return dict(Wih=rng.normal(0, 1 / np.sqrt(INn), (INn, HIDn)), bh=np.zeros(HIDn),
                Who=rng.normal(0, 1 / np.sqrt(HIDn), (HIDn, OUTn)), bo=np.zeros(OUTn))


def forward(P, X):
    """Returns the hidden activations (needed by backprop) AND the outputs: (H, O).
    Note: in project_ea.py, forward() returns only the outputs."""
    H = step(X @ P["Wih"] + P["bh"])          # (n, HIDn)
    O = np.tanh(H @ P["Who"] + P["bo"])          # (n, OUTn)
    return H, O


def rmse(P, data):
    X_, y_ = data
    return np.sqrt(np.mean((forward(P, X_)[1] - targets(y_)) ** 2))


def accuracy(P, data):
    """Both outputs on the correct side of zero (matches the ±1 targets)."""
    X_, y_ = data
    _, out = forward(P, X_)
    sign_target = np.where(y_[:, None] == np.array([0, 1]), 1, -1)   # class 0 -> (+1,-1), class 1 -> (-1,+1)
    return np.mean(np.all(np.sign(out) == sign_target, axis=1))

# ----------------------------------------------------------------
# IMPLEMENT HERE YOUR MLP WITH BACKPROPAGATION TRAINING


def gradients(P, X, T):
    """Gradient of the loss  L = mean over ALL entries of (O - T)^2  with respect to every parameter.
    X: inputs (n, 2); T: targets (n, 2), e.g. targets(y).
    Returns a dict with the same keys and shapes as P: Wih, bh, Who, bo.
    Hint: tanh'(z) = 1 - tanh(z)^2. check_solution.py compares your result with finite differences."""
    H, O = forward(P, X)
    delta_o = 2 * (O - T) / T.size * (1 - O ** 2)
    delta_h = (delta_o @ P["Who"].T) * step_derivative(X @ P["Wih"] + P["bh"])
    return dict(Wih=X.T @ delta_h, bh=delta_h.sum(axis=0),
                Who=H.T @ delta_o, bo=delta_o.sum(axis=0))


def train(seed=0, *, lr=0.3, momentum=0.9, batch_size=16, target_acc=0.99,
          max_cost=150_000, patience_cost=30_000, min_delta=1e-4):
    """Train one network from random weights. Choose your own optimiser settings (learning rate, batch size,
    momentum, epochs, stopping rule); use the VALIDATION set to stop and to choose which network to return.
    Returns (P_best, history):
      P_best  : the parameter dict you keep;
      history : array with one row per epoch and three columns
                [cost so far, train RMSE, valid accuracy],
                where cost = passes over the training set, counting 3 per epoch (forward + backward).
    Use np.random.default_rng(seed) for ALL randomness, so the same seed gives the same result."""
    rng = np.random.default_rng(seed)
    P = init_params(rng)
    velocity = {k: np.zeros_like(v) for k, v in P.items()}
    T_train = targets(y_train)

    P_best, best_acc, best_acc_rmse = None, -1.0, np.inf
    progress_rmse, progress_cost = np.inf, 0
    cost, history = 0, []

    while cost + 3 <= max_cost:
        order = rng.permutation(len(X_train))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            G = gradients(P, X_train[batch], T_train[batch])
            for k in P:
                velocity[k] = momentum * velocity[k] - lr * G[k]
                P[k] += velocity[k]
        cost += 3

        train_rmse = rmse(P, train_set)
        valid_acc = accuracy(P, valid_set)
        if valid_acc > best_acc:
            progress_cost = cost
        if train_rmse < progress_rmse - min_delta:
            progress_rmse, progress_cost = train_rmse, cost
        if valid_acc > best_acc or (valid_acc == best_acc and train_rmse < best_acc_rmse):
            P_best = {k: v.copy() for k, v in P.items()}
            best_acc, best_acc_rmse = valid_acc, train_rmse
        history.append((cost, train_rmse, best_acc))

        if best_acc >= target_acc or cost - progress_cost >= patience_cost:
            break

    return P_best, np.array(history)

if __name__ == "__main__":
    # Your experiments go here, so that importing this file (as check_solution.py does) runs nothing.
    P, history = train(seed=0)
    print(f"train {accuracy(P, train_set):.3f}  valid {accuracy(P, valid_set):.3f}")
