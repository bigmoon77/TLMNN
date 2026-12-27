"""Commander imitation prototype.

Learns the rule commander's per-maid destination offset from squad
features. Synthetic teacher data replicates RuleCommander.java exactly
(engage ring / retreat / rally); real trajectory JSONL from the server
can be loaded with load_trajectory() for inspection. Numpy only.
"""
import json, math
import numpy as np

ROLES = ["rally", "engage", "retreat"]

def teacher(squad_size, index, maid_pos, centroid, health_frac, target_pos):
    """Return (role, destination) matching RuleCommander.java."""
    if target_pos is not None and health_frac < 0.35:
        away = maid_pos - target_pos; away[1] = 0
        if np.dot(away, away) < 0.01: away = np.array([1.0, 0, 0])
        return "retreat", maid_pos + away / np.linalg.norm(away) * 10.0
    angle = 2 * math.pi * index / squad_size
    if target_pos is not None:
        return "engage", target_pos + np.array([math.cos(angle) * 4, 0, math.sin(angle) * 4])
    return "rally", centroid + np.array([math.cos(angle) * 2, 0, math.sin(angle) * 2])

def features(squad_size, index, maid_pos, centroid, health_frac, target_pos):
    rel = maid_pos - centroid
    trel = (target_pos - centroid) if target_pos is not None else np.zeros(3)
    angle = 2 * math.pi * index / squad_size
    return np.array([rel[0] / 16, rel[2] / 16, health_frac,
                     1.0 if target_pos is not None else 0.0,
                     trel[0] / 16, trel[2] / 16,
                     math.sin(angle), math.cos(angle)])

def make_dataset(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    X, Y, R = [], [], []
    for _ in range(n):
        squad = int(rng.integers(1, 7)); index = int(rng.integers(0, squad))
        centroid = rng.normal(0, 8, 3); centroid[1] = -60
        maid = centroid + rng.normal(0, 4, 3); maid[1] = -60
        health = float(rng.uniform(0.05, 1.0))
        target = None
        if rng.random() < 0.7:
            target = centroid + rng.normal(0, 10, 3); target[1] = -60
        role, dest = teacher(squad, index, maid, centroid, health, target)
        X.append(features(squad, index, maid, centroid, health, target))
        Y.append((dest - centroid)[[0, 2]] / 16.0)
        R.append(ROLES.index(role))
    return np.array(X), np.array(Y), np.array(R)

class MLP:
    def __init__(self, din=8, hidden=128, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.3, (din, hidden)); self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.3, (hidden, 6)); self.b2 = np.zeros(6)  # one dest head per role
        self.Wr = rng.normal(0, 0.3, (hidden, 3)); self.br = np.zeros(3)
    def forward(self, X):
        H = np.tanh(X @ self.W1 + self.b1)
        return H, (H @ self.W2 + self.b2).reshape(-1, 3, 2), H @ self.Wr + self.br
    def train(self, X, Y, R, epochs=60, lr=0.02, batch=256, seed=1):
        rng = np.random.default_rng(seed)
        params = [self.W1, self.b1, self.W2, self.b2, self.Wr, self.br]
        m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for i in range(0, len(X), batch):
                idx = perm[i:i + batch]; xb, yb, rb = X[idx], Y[idx], R[idx]
                H, pred, logits = self.forward(xb)
                n = len(idx)
                dpred = np.zeros_like(pred)
                dpred[np.arange(n), rb] = 2 * (pred[np.arange(n), rb] - yb) / n
                probs = np.exp(logits - logits.max(1, keepdims=True))
                probs /= probs.sum(1, keepdims=True)
                dlogits = probs.copy(); dlogits[np.arange(n), rb] -= 1; dlogits /= n
                dH = dpred.reshape(n, 6) @ self.W2.T + dlogits @ self.Wr.T
                dZ = dH * (1 - H ** 2)
                grads = [xb.T @ dZ, dZ.sum(0), H.T @ dpred.reshape(n, 6), dpred.reshape(n, 6).sum(0),
                         H.T @ dlogits, dlogits.sum(0)]
                step += 1
                for j, (p, g) in enumerate(zip(params, grads)):
                    m[j] = 0.9 * m[j] + 0.1 * g
                    v[j] = 0.999 * v[j] + 0.001 * g * g
                    p -= lr * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
        return self
    def evaluate(self, X, Y, R):
        _, pred, logits = self.forward(X)
        chosen = pred[np.arange(len(X)), logits.argmax(1)]
        dest_err = np.linalg.norm((chosen - Y) * 16.0, axis=1)
        role_acc = float((logits.argmax(1) == R).mean())
        return float(dest_err.mean()), float(np.percentile(dest_err, 95)), role_acc

def load_trajectory(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line: rows.append(json.loads(line))
    return rows

if __name__ == "__main__":
    X, Y, R = make_dataset()
    split = int(len(X) * 0.9)
    model = MLP().train(X[:split], Y[:split], R[:split])
    mean_err, p95_err, role_acc = model.evaluate(X[split:], Y[split:], R[split:])
    print(f"dest_err_mean={mean_err:.3f} blocks dest_err_p95={p95_err:.3f} role_acc={role_acc:.3f}")

def export_weights(model, path):
    data = {k: getattr(model, k).tolist() for k in ["W1", "b1", "W2", "b2", "Wr", "br"]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
