"""Opt-in graph release and independence of native reverse branches."""

import gc
import weakref

import pytest

from nil import native as n


def test_backward_retains_by_default_and_releases_only_on_request():
    x = n.Tensor(2., shape=(), requires_grad=True)
    result = x**3
    result.backward()
    result.backward(retain_graph=False)
    assert x.grad == 24.
    assert result.item() == result.detach().item() == 8.
    with pytest.raises(RuntimeError, match='released its backward history'):
        result.backward()
    assert x.grad == 24.
    (x + 1).backward()
    assert x.grad == 25.


def test_release_drops_exclusive_intermediates_even_while_result_is_held():
    x = n.Tensor(2., shape=(), requires_grad=True)
    middle = x.exp()
    reference = weakref.ref(middle)
    root = middle.tanh()
    del middle
    gc.collect()
    assert reference() is not None
    root.release_graph()
    root.release_graph()
    gc.collect()
    assert reference() is None and root.item() > .9
    assert x.grad is None


def test_independently_retained_siblings_can_backpropagate_after_root_release():
    x = n.Tensor(3., shape=(), requires_grad=True)
    shared = x * 2
    left = shared**2
    right = shared + 1
    left.backward(retain_graph=False)
    assert x.grad == 24.
    right.backward()
    assert x.grad == 26.
    shared.backward(retain_graph=False)
    assert x.grad == 28.
    with pytest.raises(RuntimeError, match='released its backward history'):
        right.backward()
    assert x.grad == 28.


def test_explicit_release_invalidates_old_and_new_dependent_graphs():
    x = n.Tensor(2., shape=(), requires_grad=True)
    shared = x * 2
    old = shared ** 2
    shared.release_graph()
    new = shared * x
    for output in (old, new):
        with pytest.raises(RuntimeError, match='released its backward history'):
            output.backward()
    assert x.grad is None
    (shared.detach() * x).backward()
    assert x.grad == 4.


def test_released_intermediate_cannot_be_assigned_or_optimized_as_a_leaf():
    x = n.Tensor(2., shape=(), requires_grad=True)
    intermediate = x**2
    intermediate.release_graph()
    with pytest.raises(RuntimeError, match='Assign requires a leaf'):
        intermediate.assign(3.)
    for optimizer in (n.SGD, n.Adam):
        with pytest.raises(ValueError, match='leaf tensors'):
            optimizer([intermediate])
    x.backward(retain_graph=False)
    x.backward()
    assert x.grad == 2.


def test_failed_gradient_accumulation_keeps_graph_available_for_retry():
    x = n.Tensor(1., shape=(), requires_grad=True)
    x.backward(3.)
    output = x * 1e308
    with pytest.raises(ValueError, match='finite'):
        output.backward(2., retain_graph=False)
    assert x.grad == 3.
    output.backward(1e-308, retain_graph=False)
    assert x.grad == pytest.approx(4.)
    with pytest.raises(RuntimeError, match='released its backward history'):
        output.backward(1e-308)


def test_release_refuses_graph_mutation_inside_functional_transforms():
    x = n.Tensor(2., shape=(), requires_grad=True)
    outside = x**2

    def mutate(a):
        outside.release_graph()
        return a

    with pytest.raises(RuntimeError, match='without graph mutations'):
        n.vjp(mutate, (x,), 1.)
    with pytest.raises(RuntimeError, match='without graph mutations'):
        n.jvp(mutate, (x,), (1.,))
    with pytest.raises(TypeError, match='retain_graph must be boolean'):
        outside.backward(retain_graph=0)
    outside.backward()
    assert x.grad == 4.
