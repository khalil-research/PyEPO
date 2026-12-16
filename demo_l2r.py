import numpy as np

from pyepo.model.l2r import L2RVRPModel


class TestModel(L2RVRPModel):

    def _run_l2r(self):
        return [
            [0, 1, 2, 0],
            [0, 3, 4, 0]
        ]


model = TestModel(
    num_nodes=5,
    demands=[2, 2, 2, 2],
    capacity=4,
    num_vehicle=2
)

c = np.arange(1, 11, dtype=float)

model.setObj(c)

x, obj = model.solve()

print("Edges:", model.edges)
print("Solution:", x)
print("Objective:", obj)

assert x.shape == (10,)
assert x.sum() == 6
assert np.isclose(obj, 25)

print("All tests passed.")