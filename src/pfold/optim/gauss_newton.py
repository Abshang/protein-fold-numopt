from .base import Optimizer


class GaussNewton(Optimizer):
    def run(self, fun, x0):
        raise NotImplementedError
