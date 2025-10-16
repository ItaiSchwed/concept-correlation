from torch import nn


class LinearClassifier(nn.Module):
    """
    A Linear Classifier
    """

    def __init__(self, input_dim, output_dim):
        super(LinearClassifier, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

        self.fc.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)

    def forward(self, inputs):
        return self.fc(inputs)
