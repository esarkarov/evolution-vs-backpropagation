import numpy as np


def straight_through(original):
    def gradients(P, X, T):
        module = original.__globals__
        H, O = module["forward"](P, X)
        delta_o = 2 * (O - T) / T.size * (1 - O ** 2)
        delta_h = delta_o @ P["Who"].T
        return dict(Wih=X.T @ delta_h, bh=delta_h.sum(axis=0), Who=H.T @ delta_o, bo=delta_o.sum(axis=0))
    return gradients


def frozen_hidden(original):
    def gradients(P, X, T):
        G = original(P, X, T)
        G["Wih"] = np.zeros_like(G["Wih"])
        G["bh"] = np.zeros_like(G["bh"])
        return G
    return gradients


VARIANTS = {"true": lambda original: original, "ste": straight_through, "frozen": frozen_hidden}


def apply(module, variant):
    if not hasattr(module, "gradients"):
        return
    if not hasattr(module, "original_gradients"):
        module.original_gradients = module.gradients
    module.gradients = VARIANTS[variant](module.original_gradients)
