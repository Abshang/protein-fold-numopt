from .base import Optimizer


class BFGS(Optimizer):
    def run(self, fun, x0):
        raise NotImplementedError
