# tiny-neural-net

By William Lovequist

A neural network with backpropagation in under 70 lines of plain Python. No NumPy, no frameworks, nothing hidden.

## See it learn

XOR is the classic problem a single-layer network cannot solve. With one hidden layer of 4 neurons:

```console
$ python3 xor.py
loss before: 0.1322
loss after:  0.0003
[0, 0] -> 0.015 expected 0
[0, 1] -> 0.977 expected 1
[1, 0] -> 0.974 expected 1
[1, 1] -> 0.03 expected 0
```

## Quick start

Needs Python 3.8+ and no packages.

```bash
git clone https://github.com/w31722160-beep/tiny-neural-net
cd tiny-neural-net
python3 xor.py
python3 -m unittest
```

## How it learns

All the code is in [nn.py](nn.py).

**1. Structure.** Each neuron is a list of weights, with its bias stored last. A layer is a list of neurons.

**2. Forward pass** (`activations`). Each neuron takes a weighted sum of the previous layer, adds its bias and applies the sigmoid function, which squashes the result to between 0 and 1. Every layer's output is kept for the next step.

**3. Measure the error** (`loss`). Half the squared difference between output and target, averaged over the examples.

**4. Backpropagation** (`gradients`). Work out how much each weight contributed to the error. For an output neuron:

```
delta = (output - target) * output * (1 - output)
```

`output * (1 - output)` is the slope of the sigmoid. A hidden neuron's delta is its slope times the sum of the next layer's deltas, each weighted by the connection to it. The gradient of a weight is its neuron's delta times the input that came through that weight.

**5. Update** (`train`). Nudge every weight against its gradient, scaled by the learning rate, one example at a time.

## Is the math right?

[test_nn.py](test_nn.py) checks every gradient against a numerical estimate: change one weight slightly, see how the loss moves, and compare.

## Use it on your own data

```python
from nn import Network

net = Network([2, 4, 1], seed=1)   # inputs, hidden, outputs
net.train([([0, 0], [0]), ([1, 1], [1])], epochs=2000, rate=0.5)
net.predict([1, 0])
net.save("model.json")
```

Targets must be between 0 and 1. It is built for learning, not speed.

## License

[MIT](LICENSE)
