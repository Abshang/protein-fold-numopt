from .base import Optimizer


class LM(Optimizer):
    def run(self, fun, x0):
        raise NotImplementedError
