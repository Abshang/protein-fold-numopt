from .base import Optimizer


class LBFGS(Optimizer):
    def run(self, fun, x0):
        raise NotImplementedError
