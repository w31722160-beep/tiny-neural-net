"""Train the network on XOR, which a single layer cannot learn."""
from nn import Network

XOR = [([0, 0], [0]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [0])]

if __name__ == "__main__":
    net = Network([2, 4, 1], seed=1)
    print(f"loss before: {net.loss(XOR):.4f}")
    net.train(XOR)
    print(f"loss after:  {net.loss(XOR):.4f}")
    for x, y in XOR:
        print(x, "->", round(net.predict(x)[0], 3), "expected", y[0])
