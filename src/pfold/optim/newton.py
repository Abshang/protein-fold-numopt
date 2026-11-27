from .base import Optimizer


class Newton(Optimizer):
    def run(self, fun, x0):
        raise NotImplementedError
