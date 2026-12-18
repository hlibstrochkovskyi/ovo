import numpy as np


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    pos = x >= 0.0
    out = np.empty_like(x)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(np.where(pos, 0.0, np.maximum(x, -700.0)))
    out[~pos] = exp_x[~pos] / (1.0 + exp_x[~pos])
    return out


def _activate(y, kind):
    if kind == "linear":
        return y
    if kind == "tanh":
        return np.tanh(y)
    if kind == "relu":
        return np.maximum(0.0, y)
    if kind == "silu":
        y = np.asarray(y, dtype=np.float64)
        return np.where(y < -80.0, 0.0, y * _sigmoid(y))
    raise ValueError(f"unsupported activation: {kind}")


def _activate_grad(grad, y, a, kind):
    if kind == "linear":
        return grad
    if kind == "tanh":
        return grad * (1.0 - a * a)
    if kind == "relu":
        return grad * (y > 0.0)
    if kind == "silu":
        y = np.asarray(y, dtype=np.float64)
        sig = _sigmoid(y)
        ds = np.where(y < -80.0, 0.0, sig * (1.0 + y * (1.0 - sig)))
        return grad * ds
    raise ValueError(f"unsupported activation: {kind}")


def cosine_lr(base_lr, step, total_steps, min_ratio=0.05):
    if total_steps <= 1:
        return base_lr
    frac = min(1.0, max(0.0, step / (total_steps - 1)))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + np.cos(np.pi * frac)))


def huber_loss_grad(err, delta=1.0):
    abs_e = np.abs(err)
    quad = abs_e <= delta
    loss = np.where(quad, 0.5 * err * err, delta * (abs_e - 0.5 * delta))
    grad = np.where(quad, err, delta * np.sign(err))
    return float(np.mean(loss)), grad / err.size


def _ortho_matrix(rng, fan_out, fan_in, gain):
    flat = rng.standard_normal((fan_out, fan_in))
    u, _, vt = np.linalg.svd(flat, full_matrices=False)
    q = u if u.shape == (fan_out, fan_in) else vt
    return gain * q[:fan_out, :fan_in]


class Mlp:
    def __init__(
        self,
        sizes,
        seed=0,
        linear_output=False,
        activation="tanh",
        layer_norm=False,
        residual_scale=None,
        orthogonal=False,
    ):
        if activation not in ("tanh", "silu", "relu"):
            raise ValueError(f"unsupported activation: {activation}")
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        self.gammas = []
        self.betas = []
        last = len(sizes) - 2
        gain = np.sqrt(2.0) if activation in ("silu", "relu") else 1.0
        for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            if orthogonal:
                w = _ortho_matrix(rng, fan_out, fan_in, 0.01 if i == last else gain)
            else:
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                w = rng.uniform(-limit, limit, (fan_out, fan_in))
            self.weights.append(w)
            self.biases.append(np.zeros(fan_out))
            if layer_norm and i < last:
                self.gammas.append(np.ones(fan_out))
                self.betas.append(np.zeros(fan_out))
            else:
                self.gammas.append(None)
                self.betas.append(None)
        self.linear_output = linear_output
        self.activation = activation
        self.layer_norm = layer_norm
        self.residual_scale = residual_scale
        self.mean = np.zeros(sizes[0])
        self.std = np.ones(sizes[0])
        self._adam = None

    @property
    def params(self):
        ln_g = [g for g in self.gammas if g is not None]
        ln_b = [b for b in self.betas if b is not None]
        return self.weights + self.biases + ln_g + ln_b

    def zero_output(self):
        self.weights[-1][:] = 0.0
        self.biases[-1][:] = 0.0

    def _layer_activation(self, idx):
        if idx == len(self.weights) - 1 and self.linear_output:
            return "linear"
        if idx == len(self.weights) - 1 and not self.linear_output:
            return "tanh"
        return self.activation

    def fit_normalizer(self, x):
        self.mean = x.mean(0)
        std = x.std(0)
        varies = std > 1e-4
        self.std = np.where(varies, std, 1.0)
        self.weights[0][:, ~varies] = 0.0

    def _forward_cache(self, x):
        h = (x - self.mean) / self.std
        acts = [h]
        ln_cache = []
        pre_act = []
        for i, (w, b, g, bt) in enumerate(zip(self.weights, self.biases, self.gammas, self.betas)):
            z = h @ w.T + b
            if g is not None:
                mean = z.mean(axis=-1, keepdims=True)
                var = ((z - mean) ** 2).mean(axis=-1, keepdims=True)
                inv_std = 1.0 / np.sqrt(var + 1e-5)
                z_hat = (z - mean) * inv_std
                y = z_hat * g + bt
                ln_cache.append((z_hat, inv_std))
            else:
                y = z
                ln_cache.append(None)
            pre_act.append(y)
            h = _activate(y, self._layer_activation(i))
            acts.append(h)
        return acts, ln_cache, pre_act

    def predict(self, x):
        return self._forward_cache(np.asarray(x, dtype=np.float64))[0][-1]

    def step(self, x, loss_grad, lr, max_grad_norm=None, weight_decay=0.0):
        acts, ln_cache, pre_act = self._forward_cache(x)
        loss, grad = loss_grad(acts[-1])
        n_layers = len(self.weights)
        grads_w = [None] * n_layers
        grads_b = [None] * n_layers
        grads_g = []
        grads_bt = []
        for i in reversed(range(n_layers)):
            grad = _activate_grad(grad, pre_act[i], acts[i + 1], self._layer_activation(i))
            if ln_cache[i] is not None:
                z_hat, inv_std = ln_cache[i]
                g = self.gammas[i]
                grads_g.append((grad * z_hat).sum(0))
                grads_bt.append(grad.sum(0))
                dxhat = grad * g
                grad = inv_std * (
                    dxhat
                    - dxhat.mean(axis=1, keepdims=True)
                    - z_hat * (dxhat * z_hat).mean(axis=1, keepdims=True)
                )
            grads_w[i] = grad.T @ acts[i]
            grads_b[i] = grad.sum(0)
            if i:
                grad = grad @ self.weights[i]
        grads_g.reverse()
        grads_bt.reverse()
        grads = grads_w + grads_b + grads_g + grads_bt
        if max_grad_norm is not None:
            norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
            if norm > max_grad_norm:
                grads = [g * (max_grad_norm / norm) for g in grads]
        if weight_decay > 0.0:
            for w in self.weights:
                w -= lr * weight_decay * w
        self._adam_update(grads, lr)
        return loss

    def train_step(self, x, y, lr, weight_decay=0.0):
        def mse(out):
            err = out - y
            return float(np.mean(err * err)), 2.0 * err / err.size

        return self.step(x, mse, lr, weight_decay=weight_decay)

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

    def fit(self, x, y, epochs, lr, batch, rng, augment=None, weight_decay=0.0):
        n = len(x)
        loss = 0.0
        for _ in range(epochs):
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, batch):
                idx = order[start : start + batch]
                xb = x[idx] if augment is None else augment(x[idx], rng)
                total += self.train_step(xb, y[idx], lr, weight_decay=weight_decay) * len(idx)
            loss = total / n
        return loss

    def export(self, name, version):
        layers = []
        for i, (w, b, g, bt) in enumerate(zip(self.weights, self.biases, self.gammas, self.betas)):
            if i == 0:
                w = w / self.std
                b = b - w @ self.mean
            layers.append({
                "in_dim": w.shape[1],
                "out_dim": w.shape[0],
                "weights": w.astype(np.float32).ravel().tolist(),
                "bias": b.astype(np.float32).tolist(),
                "layer_norm_gamma": None if g is None else g.astype(np.float32).tolist(),
                "layer_norm_beta": None if bt is None else bt.astype(np.float32).tolist(),
                "activation": self._layer_activation(i),
            })
        out = {"name": name, "version": version, "layers": layers}
        if self.residual_scale is not None:
            out["residual_scale"] = float(self.residual_scale)
        return out

    @classmethod
    def from_export(cls, model):
        layers = model["layers"]
        if not layers:
            raise ValueError("model has no layers")
        out_act = layers[-1]["activation"]
        if out_act not in ("linear", "tanh"):
            raise ValueError(f"unsupported output activation: {out_act}")
        hidden_acts = {layer["activation"] for layer in layers[:-1]}
        if len(hidden_acts) > 1:
            raise ValueError("mixed hidden activations are not supported")
        hidden_act = next(iter(hidden_acts), "tanh")
        if hidden_act not in ("tanh", "silu", "relu"):
            raise ValueError(f"unsupported hidden activation: {hidden_act}")
        if layers[-1]["layer_norm_gamma"] is not None or layers[-1]["layer_norm_beta"] is not None:
            raise ValueError("layer normalization on output layer is not supported")
        has_ln = any(layer["layer_norm_gamma"] is not None for layer in layers[:-1])
        if has_ln and not all(
            layer["layer_norm_gamma"] is not None and layer["layer_norm_beta"] is not None
            for layer in layers[:-1]
        ):
            raise ValueError("inconsistent layer normalization across hidden layers")
        sizes = [layers[0]["in_dim"]] + [layer["out_dim"] for layer in layers]
        net = cls(
            sizes,
            linear_output=(out_act == "linear"),
            activation=hidden_act,
            layer_norm=has_ln,
            residual_scale=model.get("residual_scale"),
        )
        net.weights = [
            np.asarray(layer["weights"], dtype=np.float64).reshape(layer["out_dim"], layer["in_dim"])
            for layer in layers
        ]
        net.biases = [np.asarray(layer["bias"], dtype=np.float64) for layer in layers]
        net.gammas = [
            None if layer["layer_norm_gamma"] is None else np.asarray(layer["layer_norm_gamma"], dtype=np.float64)
            for layer in layers
        ]
        net.betas = [
            None if layer["layer_norm_beta"] is None else np.asarray(layer["layer_norm_beta"], dtype=np.float64)
            for layer in layers
        ]
        return net
