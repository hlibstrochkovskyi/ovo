"""Small numpy MLP that exports to the simulator's `MlpModel` JSON format.

Hidden layers and the output use tanh, so pilot actions stay in [-1, 1] exactly
as the Rust `NeuralPilot` expects. Input standardization is learned from data and
folded into the first dense layer on export, so the simulator needs no extra
preprocessing.
"""

import numpy as np


class Mlp:
    def __init__(self, sizes, seed=0, linear_output=False):
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(rng.uniform(-limit, limit, (fan_out, fan_in)))
            self.biases.append(np.zeros(fan_out))
        self.linear_output = linear_output
        self.mean = np.zeros(sizes[0])
        self.std = np.ones(sizes[0])
        self._adam = None

    @property
    def params(self):
        return self.weights + self.biases

    def fit_normalizer(self, x):
        self.mean = x.mean(0)
        std = x.std(0)
        self.std = np.where(std > 1e-4, std, 1.0)

    def _forward(self, x):
        h = (x - self.mean) / self.std
        acts = [h]
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.T + b
            if i < last or not self.linear_output:
                h = np.tanh(h)
            acts.append(h)
        return acts

    def predict(self, x):
        return self._forward(np.asarray(x, dtype=np.float64))[-1]

    def step(self, x, loss_grad, lr, max_grad_norm=None):
        """One Adam step; `loss_grad(out)` returns the loss and dloss/dout."""
        acts = self._forward(x)
        loss, grad = loss_grad(acts[-1])
        last = len(self.weights) - 1
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)
        for i in reversed(range(len(self.weights))):
            if i < last or not self.linear_output:
                grad = grad * (1.0 - acts[i + 1] ** 2)
            grads_w[i] = grad.T @ acts[i]
            grads_b[i] = grad.sum(0)
            if i:
                grad = grad @ self.weights[i]
        grads = grads_w + grads_b
        if max_grad_norm is not None:
            norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
            if norm > max_grad_norm:
                grads = [g * (max_grad_norm / norm) for g in grads]
        self._adam_update(grads, lr)
        return loss

    def train_step(self, x, y, lr, sample_weight=None):
        def mse(out):
            err = out - y
            if sample_weight is not None:
                err = err * sample_weight[:, None]
            return float(np.mean(err * (out - y))), 2.0 * err / err.size

        return self.step(x, mse, lr)

    def _adam_update(self, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        if self._adam is None:
            self._adam = [0, [np.zeros_like(p) for p in self.params], [np.zeros_like(p) for p in self.params]]
        self._adam[0] += 1
        t, m, v = self._adam
        for p, g, mi, vi in zip(self.params, grads, m, v):
            mi *= beta1
            mi += (1 - beta1) * g
            vi *= beta2
            vi += (1 - beta2) * g * g
            p -= lr * (mi / (1 - beta1**t)) / (np.sqrt(vi / (1 - beta2**t)) + eps)

    def fit(self, x, y, epochs, lr, batch, rng, sample_weight=None, augment=None):
        n = len(x)
        loss = 0.0
        for _ in range(epochs):
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, batch):
                idx = order[start : start + batch]
                w = None if sample_weight is None else sample_weight[idx]
                xb = x[idx] if augment is None else augment(x[idx].copy(), rng)
                total += self.train_step(xb, y[idx], lr, w) * len(idx)
            loss = total / n
        return loss

    def export(self, name, version):
        layers = []
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            if i == 0:
                w = w / self.std
                b = b - w @ self.mean
            layers.append({
                "in_dim": w.shape[1],
                "out_dim": w.shape[0],
                "weights": w.astype(np.float32).ravel().tolist(),
                "bias": b.astype(np.float32).tolist(),
                "layer_norm_gamma": None,
                "layer_norm_beta": None,
                "activation": "linear" if self.linear_output and i == len(self.weights) - 1 else "tanh",
            })
        return {"name": name, "version": version, "layers": layers}

    @classmethod
    def from_export(cls, model):
        layers = model["layers"]
        if any(layer["activation"] != "tanh" or layer["layer_norm_gamma"] is not None for layer in layers):
            raise ValueError("only tanh layers without normalization can be fine-tuned")
        net = cls([layers[0]["in_dim"]] + [layer["out_dim"] for layer in layers])
        net.weights = [
            np.asarray(layer["weights"], dtype=np.float64).reshape(layer["out_dim"], layer["in_dim"])
            for layer in layers
        ]
        net.biases = [np.asarray(layer["bias"], dtype=np.float64) for layer in layers]
        return net
