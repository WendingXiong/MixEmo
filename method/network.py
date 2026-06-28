from argparse import Namespace

from torch import nn
import torch.nn.functional as F


class BaseModel(nn.Module):
    def __init__(self, args: Namespace):
        super(BaseModel, self).__init__()

        self.args = args
        self.net = nn.Sequential(
            nn.Linear(self.args.n_feature, self.args.n_feature), nn.ReLU(),
            nn.Linear(self.args.n_feature, self.args.n_feature), nn.ReLU(),
            nn.Linear(self.args.n_feature, self.args.n_feature), nn.ReLU(),
            nn.Linear(self.args.n_feature, self.args.n_feature), nn.ReLU(),
            nn.Linear(self.args.n_feature, self.args.n_classes)
        )

        # self.apply(BaseModel._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, params=None):
        if params is None:
            x = self.net(x)
        else:
            x = F.linear(x, params['net.0.weight'], params['net.0.bias'])
            x = F.relu(x)

            x = F.linear(x, params['net.2.weight'], params['net.2.bias'])
            x = F.relu(x)

            x = F.linear(x, params['net.4.weight'], params['net.4.bias'])
            x = F.relu(x)

            x = F.linear(x, params['net.6.weight'], params['net.6.bias'])
            x = F.relu(x)

            x = F.linear(x, params['net.8.weight'], params['net.8.bias'])

        return x
