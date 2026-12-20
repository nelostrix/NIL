"""Explicit parameter ownership for dependency-free native models."""

from ._native_tensor import Tensor, _float32, unpack


class Module:
    """A native layer with explicitly named trainable leaves and child modules."""

    def __init__(self):
        self._members = {}

    def _register(self, name, member, *, child):
        if not isinstance(name, str) or not name.isidentifier() or name.startswith('_'):
            raise ValueError('Module member names must be public identifiers')
        if hasattr(self, name):
            raise ValueError(f'Module member already exists: {name}')
        self._members[name] = child
        setattr(self, name, member)

    def register_parameter(self, name, tensor):
        if not isinstance(tensor, Tensor) or not tensor.requires_grad or not tensor._is_leaf():
            raise ValueError('Module parameters must be differentiable native leaves')
        self._register(name, tensor, child=False)

    def register_module(self, name, module):
        if not isinstance(module, Module):
            raise TypeError('Child must be a native Module')
        self._register(name, module, child=True)
        try:
            self.named_parameters()
        except (ValueError, TypeError):
            del self._members[name]
            delattr(self, name)
            raise

    def named_parameters(self):
        """Return unique parameters in registration order with stable dotted names."""
        named, seen, visited, ancestors = [], set(), set(), set()

        def visit(module, prefix):
            if id(module) in ancestors:
                raise ValueError('Native module graph contains a cycle')
            if id(module) in visited:
                return
            ancestors.add(id(module))
            for name, child in module._members.items():
                member = getattr(module, name)
                qualified = prefix + name
                if child:
                    if not isinstance(member, Module):
                        raise TypeError(f'Expected a native Module at {qualified}')
                    visit(member, qualified + '.')
                else:
                    if not isinstance(member, Tensor) or not member._is_leaf():
                        raise ValueError(f'Expected a native leaf at {qualified}')
                    if id(member) not in seen:
                        named.append((qualified, member))
                        seen.add(id(member))
            ancestors.remove(id(module))
            visited.add(id(module))

        visit(self, '')
        return named

    def parameters(self):
        return [parameter for _, parameter in self.named_parameters()]

    def parameter_state_dict(self):
        return {name: parameter.tolist() for name, parameter in self.named_parameters()}

    def load_parameter_state_dict(self, state):
        named = dict(self.named_parameters())
        if not isinstance(state, dict) or state.keys() != named.keys():
            raise ValueError('Native module parameter names differ')
        for name, parameter in named.items():
            shape, flat = unpack(state[name])
            if shape != parameter.shape:
                raise ValueError(f'Native module parameter shape differs at {name}')
            if parameter.dtype == 'float32':
                _float32(flat)
        for name, parameter in named.items():
            parameter.assign(state[name])
