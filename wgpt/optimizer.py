"""The optimizer: moves every number of the model a small step, the way that lowers the loss."""


class SGD:
    def __init__(self, parameters, learning_rate):
        self.parameters = parameters            # which tables to move: (layer, name) pairs, see GPT.parameters
        self.learning_rate = learning_rate      # the size of a step

    def step(self):
        """Every number takes one step against its blame. Call it after backward."""
        for layer, name in self.parameters:
            numbers = getattr(layer, name)                                      # the layer's own array: changing it changes the model
            numbers -= self.learning_rate * getattr(layer, name + "_grad")      # against the blame, because that way the loss goes down
