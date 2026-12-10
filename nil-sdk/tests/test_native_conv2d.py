"""Native convolution layout, differentiation, checkpointing and dispatch."""

import json
import math
from random import Random
import shutil
import sys

import pytest

from nil import native as n
from nil._native_tensor import unpack


def flat(tensor):
    return unpack(tensor.data)[1]


@pytest.mark.parametrize('input_shape,weight_shape,groups,stride,padding,dilation', [
    ((2, 2, 5, 6), (3, 2, 3, 2), 1, 1, 0, 1),
    ((2, 4, 6, 7), (6, 2, 2, 3), 2, (2, 3), (2, 1), (2, 1)),
    ((3, 5, 5), (6, 1, 2, 2), 3, (1, 2), (1, 2), (2, 1)),
])
def test_convolution_matches_torch(input_shape, weight_shape, groups, stride, padding, dilation):
    torch = pytest.importorskip('torch')
    rng = Random(1931)
    shapes = (input_shape, weight_shape, (weight_shape[0],))
    samples = [[rng.uniform(-1, 1) for _ in range(math.prod(shape))] for shape in shapes]
    directions = [[rng.uniform(-1, 1) for _ in range(math.prod(shape))] for shape in shapes]
    inputs = tuple(n.Tensor(value, shape=shape, requires_grad=True) for value, shape in zip(samples, shapes))
    tangents = tuple(n.Tensor(value, shape=shape) for value, shape in zip(directions, shapes))
    reference = tuple(torch.tensor(value, dtype=torch.float64).reshape(shape).requires_grad_()
                      for value, shape in zip(samples, shapes))
    ref_tangents = tuple(torch.tensor(value, dtype=torch.float64).reshape(shape)
                         for value, shape in zip(directions, shapes))
    options = dict(groups=groups, stride=stride, padding=padding, dilation=dilation)

    def candidate(*args):
        return n.conv2d(*args, **options)

    def oracle(*args):
        return torch.nn.functional.conv2d(*args, **options)

    expected, expected_jvp = torch.func.jvp(oracle, reference, ref_tangents)
    actual, actual_jvp = n.jvp(candidate, inputs, tangents)
    assert actual.shape == tuple(expected.shape)
    assert flat(actual) == pytest.approx(expected.flatten().tolist(), rel=1e-12, abs=1e-12)
    assert flat(actual_jvp) == pytest.approx(expected_jvp.flatten().tolist(), rel=1e-12, abs=1e-12)
    native_out = candidate(*inputs)
    seed = [rng.uniform(-1, 1) for _ in range(native_out.numel())]
    native_out.backward(n.Tensor(seed, shape=native_out.shape).data)
    expected.backward(torch.tensor(seed, dtype=torch.float64).reshape(expected.shape))
    for native, external in zip(inputs, reference):
        assert unpack(native.grad)[1] == pytest.approx(external.grad.flatten().tolist(), rel=1e-12, abs=1e-12)


def test_padding_overlap_and_stale_graph():
    inputs = n.Tensor([2.], shape=(1, 1, 1), requires_grad=True)
    weight = n.Tensor([1., 2., 3., 4.], shape=(1, 1, 2, 2), requires_grad=True)
    output = n.conv2d(inputs, weight, padding=1)
    assert output.data == (((8., 6.), (4., 2.)),)
    output.sum().backward()
    assert inputs.grad == (((10.,),),)
    assert weight.grad == ((((2., 2.), (2., 2.)),),)
    weight.assign([[[[0., 2.], [3., 4.]]]])
    with pytest.raises(RuntimeError, match='changed'):
        output.sum().backward()


def test_convolution_checks_shape_and_workspace_before_lowering():
    inputs = n.Tensor([1.] * 9, shape=(1, 1, 3, 3))
    weight = n.Tensor([1.] * 4, shape=(1, 1, 2, 2))
    with pytest.raises(ValueError, match='input'):
        n.conv2d(inputs.reshape(3, 3), weight)
    with pytest.raises(ValueError, match='groups'):
        n.conv2d(inputs, weight, groups=2)
    with pytest.raises(ValueError, match='bias'):
        n.conv2d(inputs, weight, n.Tensor([1.]))
    with pytest.raises(ValueError, match='effective kernel'):
        n.conv2d(inputs, weight, dilation=4)
    with pytest.raises(ValueError, match='stride'):
        n.conv2d(inputs, weight, stride=(True, 1))
    with pytest.raises(ValueError, match='100,000-element native limit'):
        n.conv2d(inputs, weight, padding=100)


@pytest.mark.parametrize('optimizer', [n.SGD, n.Adam])
def test_train_and_resume_convolution_inside_sequential(tmp_path, optimizer):
    model = n.Sequential(n.Conv2d(1, 2, 2, bias=False, seed=2), n.Tanh(), n.Conv2d(2, 1, 1, seed=3))
    solver = optimizer(model.parameters(), lr=.04)
    inputs = n.Tensor([1., -.5, 0., 2., .5, 1., .4, -.5, 1.], shape=(1, 1, 3, 3))
    labels = n.Tensor([1., 0., .5, -1.], shape=(1, 1, 2, 2))

    def step(network, opt):
        opt.zero_grad()
        loss = n.mse(network(inputs), labels)
        loss.backward(retain_graph=False)
        opt.step()
        return loss.item()

    initial = step(model, solver)
    path = n.save(model, tmp_path / 'conv.json', optimizer=solver)
    restored, resumed = n.load(path)
    for _ in range(29):
        current = step(model, solver)
        assert current == step(restored, resumed)
    assert current < .65 * initial
    assert restored.state_dict() == model.state_dict()
    assert resumed.state_dict() == solver.state_dict()
    target = n.Sequential(n.Conv2d(1, 2, 2, stride=2, bias=False), n.Tanh(), n.Conv2d(2, 1, 1))
    before = target.state_dict()
    with pytest.raises(ValueError, match='Conv2d configuration'):
        target.load_state_dict(restored.state_dict())
    assert before == target.state_dict()

    malformed = json.loads(path.read_text())
    malformed['model']['layers'][0]['config']['stride'][0] = True
    bad = tmp_path / 'invalid.json'
    bad.write_text(json.dumps(malformed))
    with pytest.raises(ValueError, match='stride'):
        n.load(bad)


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')),
                    reason='requires a supported native C compiler')
def test_convolution_explicit_c_matmul(tmp_path):
    kernel = n.load_cpu_kernel(n.build_cpu_kernel(tmp_path / 'kernel'))

    class RecordedKernel:
        def __init__(self):
            self.calls = 0

        def matmul(self, *args):
            self.calls += 1
            return kernel.matmul(*args)

    explicit = RecordedKernel()
    layer = n.Conv2d(2, 4, (2, 1), groups=2, padding=1, seed=4)
    inputs = n.Tensor([index / 10 for index in range(24)], shape=(1, 2, 3, 4), requires_grad=True)
    actual = layer(inputs, kernel=explicit)
    expected = layer(inputs)
    assert explicit.calls == 2
    assert flat(actual) == pytest.approx(flat(expected), abs=1e-13)
    (actual**2).sum().backward()
    assert explicit.calls == 6
    parameters = [inputs, *layer.parameters()]
    compiled = [unpack(parameter.grad)[1] for parameter in parameters]
    for parameter in parameters:
        parameter.zero_grad()
    (expected**2).sum().backward()
    for result, parameter in zip(compiled, parameters):
        assert result == pytest.approx(unpack(parameter.grad)[1], rel=1e-12, abs=1e-12)
