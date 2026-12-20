"""Actual local compilation and independent matmul/VJP parity, no numerical runtime."""
from array import array
import concurrent.futures
import math
import random
import shutil
import struct
import sys
import pytest
from nil import native as n
from nil._native_tensor import unpack


@pytest.fixture(scope='module')
def kernel(tmp_path_factory):
    if sys.platform not in ('linux', 'darwin') or not (shutil.which('cc') or shutil.which('clang')):
        pytest.skip('Explicit Linux/macOS C compiler acceptance target required')
    directory=tmp_path_factory.mktemp('nil-compiled-kernel')
    binary=n.build_cpu_kernel(directory)
    with pytest.raises(FileExistsError):n.build_cpu_kernel(directory)
    return n.load_cpu_kernel(binary)


@pytest.mark.parametrize('shape',[(3,4,2),(1,7,1),(5,1,3)])
def test_actual_compiled_forward_backward_matches_python_float64(kernel,shape):
    m,k,columns=shape;rng=random.Random(7)
    av=[rng.uniform(-1,1) for _ in range(m*k)];bv=[rng.uniform(-1,1) for _ in range(k*columns)]
    left=n.Tensor(av,shape=(m,k),requires_grad=True);right=n.Tensor(bv,shape=(k,columns),requires_grad=True)
    a=n.Tensor(av,shape=(m,k),requires_grad=True);b=n.Tensor(bv,shape=(k,columns),requires_grad=True)
    result=left.matmul(right,kernel=kernel);expected=a@b
    assert result._flat==pytest.approx(expected._flat,rel=1e-12,abs=1e-12)
    (result**2).mean().backward();(expected**2).mean().backward()
    assert unpack(left.grad)[1]==pytest.approx(unpack(a.grad)[1],rel=1e-12,abs=1e-12)
    assert unpack(right.grad)[1]==pytest.approx(unpack(b.grad)[1],rel=1e-12,abs=1e-12)


def test_compiled_batched_matmul_and_concurrent_calls(kernel):
    a=n.Tensor(list(range(24)),shape=(2,3,4),requires_grad=True);b=n.Tensor([.1]*8,shape=(4,2),requires_grad=True)
    assert a.matmul(b,kernel=kernel)._flat==pytest.approx((a@b)._flat,rel=1e-12,abs=1e-12)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        outputs=list(pool.map(lambda _:kernel.matmul([1.,2.],[3.,4.],1,2,1),range(16)))
    assert outputs==[[11.]]*16


@pytest.mark.parametrize('shape', [(3, 16, 8), (4, 15, 8), (4, 16, 7), (4, 16, 8), (9, 37, 17)])
def test_compiled_tiles_and_tails_keep_serial_float64_order(kernel, shape):
    rows, inner, columns = shape
    rng = random.Random(237)
    left = [math.ldexp(rng.uniform(-1., 1.), rng.randrange(-500, 501)) for _ in range(rows * inner)]
    right = [math.ldexp(rng.uniform(-1., 1.), rng.randrange(-500, 501)) for _ in range(inner * columns)]
    reference = []
    for row in range(rows):
        for column in range(columns):
            total = 0.
            for index in range(inner):
                total += left[row * inner + index] * right[index * columns + column]
            reference.append(total)
    result = kernel.matmul(tuple(left), iter(right), rows, inner, columns)
    encoding = f'<{rows * columns}d'
    assert struct.pack(encoding, *result) == struct.pack(encoding, *reference)


def test_compiled_operand_is_stable_during_python_number_conversion(kernel):
    class Number:
        def __float__(self):
            values[1] = 50.
            return 1.

    values = [Number(), 2.]
    assert kernel.matmul(values, [3., 4.], 1, 2, 1) == [11.]
    assert values[1] == 50.


@pytest.mark.parametrize("train_left", [True, False])
def test_compiled_vjp_does_not_compute_overflowing_constant_gradient(kernel, train_left):
    leaf = n.Tensor([[1e308]], requires_grad=True)
    constant = n.Tensor([[0.]])
    left, right = (leaf, constant) if train_left else (constant, leaf)
    output = left.matmul(right, kernel=kernel)
    assert output.item() == 0.
    output.backward(2.)
    assert leaf.grad == ((0.,),)
    assert constant.grad is None


@pytest.mark.parametrize('a,b,m,k,columns',[
    ([1.],[1.],0,1,1),([1.],[1.],1,100001,1),([1.],[1.],True,1,1),
    ([1.],[1.],2,2,2),([float('nan')],[1.],1,1,1),([1e308],[1e308],1,1,1),
])
def test_native_kernel_refuses_invalid_dimensions_values_and_overflow(kernel,a,b,m,k,columns):
    with pytest.raises((ValueError,OverflowError)):kernel.matmul(a,b,m,k,columns)


def test_kernel_loader_refuses_foreign_abi_or_changed_binary_metadata(kernel,tmp_path):
    from pathlib import Path
    import json
    source=Path(kernel.__file__);target=tmp_path/source.name
    shutil.copy2(source,target)
    metadata=json.loads(source.with_suffix(source.suffix+'.json').read_text())
    sidecar=target.with_suffix(target.suffix+'.json')
    sidecar.write_text(json.dumps({**metadata,'abi':'foreign-python-abi'}))
    with pytest.raises(ValueError,match='ABI'):n.load_cpu_kernel(target)
    sidecar.write_text(json.dumps({**metadata,'binary_sha256':'0'*64}))
    with pytest.raises(ValueError,match='digest'):n.load_cpu_kernel(target)
    sidecar.write_text(json.dumps({**metadata,'machine':'foreign-machine'}))
    with pytest.raises(ValueError,match='architecture'):n.load_cpu_kernel(target)
    # Old same-platform Linux manifests did not record the machine field.
    if sys.platform == 'linux':
        sidecar.write_text(json.dumps({key: value for key, value in metadata.items() if key != 'machine'}))
        assert n.load_cpu_kernel(target).matmul([2.], [3.], 1, 1, 1) == [6.]


def test_float32_owned_storage_round_trip(tmp_path):
    source = array('f', [1, .1, -2, 4])
    tensor = n.Tensor(memoryview(source), shape=(2, 2), dtype='float32', requires_grad=True)
    expected = [[1., source[1]], [-2., 4.]]
    source[0] = 99
    returned = tensor.tolist()
    returned[0][0] = 99
    assert tensor.tolist() == expected
    assert tensor._flat.itemsize * tensor.numel() == 16
    detached = tensor.detach()
    path = n.save_tensor(tensor, tmp_path / 'fp32.json')
    restored = n.load_tensor(path)
    assert restored.dtype == 'float32' and restored.requires_grad and restored.tolist() == expected
    tensor.assign([[5, 6], [7, 8]])
    assert detached.dtype == 'float32' and not detached.requires_grad and detached.tolist() == expected
    with pytest.raises((ValueError, OverflowError)):
        tensor.assign([[1e39, 6], [7, 8]])
    assert tensor.tolist() == [[5., 6.], [7., 8.]]


@pytest.mark.parametrize('shape', [(3, 4, 2), (1, 13, 1), (9, 37, 17)])
def test_float32_compiled_forward_and_both_gradients(kernel, shape):
    rows, inner, columns = shape
    rng = random.Random(7)
    a = n.Tensor(array('f', (rng.uniform(-1, 1) for _ in range(rows * inner))),
                 shape=(rows, inner), dtype='float32', requires_grad=True)
    b = n.Tensor(array('f', (rng.uniform(-1, 1) for _ in range(inner * columns))),
                 shape=(inner, columns), dtype='float32', requires_grad=True)
    seed = n.Tensor(array('f', (rng.uniform(-1, 1) for _ in range(rows * columns))),
                    shape=(rows, columns), dtype='float32')
    ref_a = n.Tensor(a.tolist(), requires_grad=True)
    ref_b = n.Tensor(b.tolist(), requires_grad=True)
    expected = ref_a @ ref_b
    expected.backward(seed.tolist())
    actual = a.matmul(b, kernel=kernel)
    actual.backward(seed)
    assert actual.dtype == 'float32'
    assert actual._flat.tolist() == pytest.approx(expected._flat, rel=2e-5, abs=2e-6)
    for tensor, reference in ((a, ref_a), (b, ref_b)):
        assert isinstance(tensor._grad, array)
        assert unpack(tensor.grad)[1] == pytest.approx(unpack(reference.grad)[1], rel=2e-5, abs=2e-6)


def test_float32_shared_leaf_accumulation_and_graph_lifetime(kernel):
    leaf = n.Tensor([[2.]], dtype='float32', requires_grad=True)
    squared = leaf.matmul(leaf, kernel=kernel)
    output = squared.matmul(leaf, kernel=kernel)
    output.backward()
    assert leaf.grad == ((12.,),)
    output.backward(retain_graph=False)
    assert leaf.grad == ((24.,),)
    with pytest.raises(RuntimeError, match='released'):
        output.backward()
    leaf.zero_grad()
    output = leaf.matmul(leaf, kernel=kernel)
    leaf.assign([[3.]])
    with pytest.raises(RuntimeError, match='changed'):
        output.backward()
    assert leaf.grad is None


def test_float32_accumulates_in_fp32(kernel):
    left = n.Tensor([[2**24, 1, -(2**24)]], dtype='float32', requires_grad=True)
    right = n.Tensor([[1], [1], [1]], dtype='float32', requires_grad=True)
    output = left.matmul(right, kernel=kernel)
    assert output.item() == 0.
    output.backward()
    assert left.grad == ((1., 1., 1.),)
    assert right.grad == ((2**24,), (1.,), (-(2**24),))


def test_float32_backward_failure_preserves_all_leaf_gradients(kernel):
    a = n.Tensor([[1e38]], dtype='float32', requires_grad=True)
    b = n.Tensor([[0.]], dtype='float32', requires_grad=True)
    a.grad = [[3.]]
    with pytest.raises(ValueError, match='Nonfinite'):
        a.matmul(b, kernel=kernel).backward(4.)
    assert a.grad == ((3.,),) and b.grad is None
    a.matmul(b.detach(), kernel=kernel).backward(4.)
    assert a.grad == ((3.,),)


def test_float32_refuses_unsupported_dispatch_and_buffers(kernel):
    operand = n.Tensor([[1.]], dtype='float32', requires_grad=True)
    with pytest.raises(ValueError, match='newly built'):
        operand.matmul(operand)
    with pytest.raises(ValueError, match='matching'):
        operand.matmul(n.Tensor([[1.]]), kernel=kernel)
    with pytest.raises(NotImplementedError, match='does not support float32'):
        operand.sum()
    assert n.Adam([operand]).steps == 0
    with pytest.raises(ValueError, match='contiguous'):
        n.Tensor(memoryview(array('f', [1, 2, 3, 4]))[::2], dtype='float32')
    a, b, output = (array('f', [value]) for value in (1, 2, 0))
    with pytest.raises(ValueError, match='overlaps'):
        kernel.matmul_f32(a, b, a, 1, 1, 1, False, False)
    with pytest.raises(ValueError, match='FP32 buffer'):
        kernel.matmul_f32(array('d', [1]), b, output, 1, 1, 1, False, False)
    with pytest.raises(ValueError, match='aligned'):
        unaligned = memoryview(bytearray(5))[1:].cast('f')
        kernel.matmul_f32(unaligned, b, output, 1, 1, 1, False, False)
    with pytest.raises(ValueError, match='Nonfinite'):
        kernel.matmul_f32(array('f', [float('nan')]), b, output, 1, 1, 1, False, False)


def test_float32_gather_scatter_layout_and_broadcast():
    source = n.Tensor([[1, 2], [3, 4], [5, 6]], dtype='float32', requires_grad=True)
    bias = n.Tensor([10, 20, 30], shape=(3,), dtype='float32', requires_grad=True)
    gathered = source.take([2, 0, 2]).T
    result = gathered + bias
    assert result.dtype == 'float32'
    assert result.tolist() == [[15., 21., 35.], [16., 22., 36.]]
    result.backward([[1, 2, 3], [4, 5, 6]])
    assert source.grad == ((2., 5.), (0., 0.), (4., 10.))
    assert bias.grad == (5., 7., 9.)


def test_float32_masked_softmax_excludes_masked_columns_and_rejects_empty_rows():
    logits = n.Tensor([[1000., -1000.], [2., 3.]], dtype='float32', requires_grad=True)
    with pytest.raises(ValueError, match='must retain'):
        logits.softmax(mask=[False, True, False, False])
    probabilities = logits.softmax(mask=[False, True, True, True])
    assert probabilities.dtype == 'float32'
    assert probabilities.tolist()[0] == [0., 1.]
    probabilities.backward([[5., 4.], [1., 0.]])
    assert logits.grad[0] == (0., 0.)
    assert logits.grad[1] == pytest.approx((0.19661193, -0.19661193), rel=1e-6)
