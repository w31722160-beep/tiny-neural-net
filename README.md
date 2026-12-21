# tiny-neural-net

A fully connected neural network with backpropagation in plain Python. No NumPy, no frameworks.

```bash
python3 xor.py
python3 -m unittest
```

```python
from nn import Network
net = Network([2, 4, 1], seed=1)
net.train([([0, 0], [0]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [0])])
net.predict([1, 0])
```

The tests check the analytic gradients against numerical estimates.
Sigmoid activations, squared-error loss, per-example gradient descent. Built for learning, not speed.
