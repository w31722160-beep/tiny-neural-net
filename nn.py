"""A small fully connected neural network written from scratch."""
import json
import math
import random


def sigmoid(x):
    if x < 0:
        e = math.exp(x)
        return e / (1 + e)
    return 1 / (1 + math.exp(-x))


class Network:
    def __init__(self, sizes, seed=0):
        rng = random.Random(seed)
        # Each neuron is a list of weights with its bias stored last.
        self.layers = [[[rng.uniform(-1, 1) for _ in range(n_in + 1)] for _ in range(n_out)]
                       for n_in, n_out in zip(sizes, sizes[1:])]

    def activations(self, x):
        out = [list(x)]
        for layer in self.layers:
            prev = out[-1]
            out.append([sigmoid(sum(w * v for w, v in zip(n, prev)) + n[-1]) for n in layer])
        return out

    def predict(self, x):
        return self.activations(x)[-1]

    def gradients(self, x, y):
        """Backpropagation for the loss 0.5 * sum((output - y) ** 2)."""
        acts = self.activations(x)
        delta = [(a - t) * a * (1 - a) for a, t in zip(acts[-1], y)]
        grads = [None] * len(self.layers)
        for i in reversed(range(len(self.layers))):
            grads[i] = [[d * v for v in acts[i]] + [d] for d in delta]
            if i:
                delta = [a * (1 - a) * sum(d * n[j] for d, n in zip(delta, self.layers[i]))
                         for j, a in enumerate(acts[i])]
        return grads

    def loss(self, data):
        return sum(0.5 * sum((a - t) ** 2 for a, t in zip(self.predict(x), y))
                   for x, y in data) / len(data)

    def train(self, data, epochs=5000, rate=0.5):
        for _ in range(epochs):
            for x, y in data:
                for layer, grad in zip(self.layers, self.gradients(x, y)):
                    for neuron, g in zip(layer, grad):
                        for j, gj in enumerate(g):
                            neuron[j] -= rate * gj

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.layers, f)

    @classmethod
    def load(cls, path):
        net = cls([1, 1])
        with open(path) as f:
            net.layers = json.load(f)
        return net
