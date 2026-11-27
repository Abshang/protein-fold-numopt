from .base import Optimizer


class CG(Optimizer):
    def run(self, fun, x0):
        raise NotImplementedError
