import os
import tempfile
import unittest

from nn import Network, sigmoid
from xor import XOR


class NetworkTest(unittest.TestCase):
    def test_gradients_match_numerical_estimate(self):
        net, data, h = Network([2, 3, 2], seed=3), [([0.3, -0.7], [1, 0])], 1e-6
        grads = net.gradients(*data[0])
        for i, layer in enumerate(net.layers):
            for j, neuron in enumerate(layer):
                for k in range(len(neuron)):
                    old = neuron[k]
                    neuron[k] = old + h
                    up = net.loss(data)
                    neuron[k] = old - h
                    down = net.loss(data)
                    neuron[k] = old
                    self.assertAlmostEqual(grads[i][j][k], (up - down) / (2 * h), places=6)

    def test_learns_xor(self):
        net = Network([2, 4, 1], seed=1)
        net.train(XOR)
        for x, y in XOR:
            self.assertEqual(round(net.predict(x)[0]), y[0])

    def test_save_and_load(self):
        net = Network([2, 3, 1], seed=5)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.json")
            net.save(path)
            self.assertEqual(Network.load(path).predict([1, 0]), net.predict([1, 0]))

    def test_sigmoid_extremes(self):
        self.assertEqual((sigmoid(-1000), sigmoid(1000)), (0, 1))


if __name__ == "__main__":
    unittest.main()
