"""Dependency-free native CPU tensors and autodiff; no numerical backend imports."""
import json
import math
from array import array
from pathlib import Path
import random
from sys import float_info
from weakref import ref

from ._native_artifact import load_json as _load_json, save_json as _save_json
from ._native_offload import plan_capacity
from ._native_attention import _check_attention_work, _check_tile_rows, tiled_grouped_attention as _tiled_grouped_attention
from ._native_sequence import SequenceTrainer
from ._native_autodiff import jacobian, vjp
from ._native_decode import _append_pages, _DecoderCache, _inference, _paged_attention
from ._native_convolution import Conv2d, conv2d
from ._native_einsum import einsum
from ._native_module import Module
from ._native_normalization import _normalization_config, layer_norm
from ._native_recurrent import GRUCell, LSTMCell
from ._native_tensor import (
    Tensor, _has_tangent, _log_normalizer, _mean_values, _require_fp32_kernel, _tracks_grad, _weighted_exp,
    broadcast_map, broadcast_shape,
    custom_vjp, jvp, nest, same_shape_values, unpack,
)

_MAX_ELEMENTS=100000


def _matrix(data):
    if type(data) in (int,float): data=[[data]]
    if not isinstance(data,(list,tuple)) or not data: raise ValueError('Use a nonempty scalar/list/tuple, not a sparse/external tensor')
    if type(data[0]) in (int,float): data=[data]
    if not all(isinstance(row,(list,tuple)) for row in data): raise ValueError('Tensor requires a rectangular 2D array')
    columns=len(data[0])
    if not columns or len(data)*columns>_MAX_ELEMENTS or any(len(row)!=columns for row in data): raise ValueError('Invalid shape or 100,000-element reference limit exceeded')
    if any(type(value) not in (int,float) or not math.isfinite(value) for row in data for value in row): raise ValueError('Tensor values must be finite numbers')
    return tuple(tuple(float(value) for value in row) for row in data)


def _lists(value): return [_lists(child) for child in value] if isinstance(value,(tuple,list)) else value
def _zeros(shape): return _lists(nest([0.]*math.prod(shape),shape))
def tensor(data,**options): return Tensor(data,**options)
def mse(prediction,target): return ((prediction-target)**2).mean()


def scaled_dot_product_attention(query, key, value, *, causal=False, kernel=None):
    """Native CPU attention over the last two axes with broadcast leading dimensions."""
    if not all(isinstance(tensor, Tensor) and tensor.ndim >= 2 for tensor in (query, key, value)):
        raise ValueError('Attention needs native tensors with sequence and feature axes')
    if type(causal) is not bool:
        raise TypeError('causal must be boolean')
    if query.shape[-1] != key.shape[-1] or key.shape[-2] != value.shape[-2]:
        raise ValueError('Attention query/key depth and key/value length must match')
    if causal and query.shape[-2] != key.shape[-2]:
        raise ValueError('Native causal attention requires equal query and key lengths')
    scores = query.matmul(key.transpose(-2, -1), kernel=kernel) / math.sqrt(query.shape[-1])
    mask = None
    if causal:
        mask = [key_index <= query_index for query_index in range(query.shape[-2])
                for key_index in range(key.shape[-2])] * math.prod(scores.shape[:-2])
    return scores.softmax(mask=mask).matmul(value, kernel=kernel)


def grouped_query_attention(query, key, value, *, causal=False, kernel=None, tile_rows=None):
    """Attention over contiguous groups of query heads sharing one key/value head."""
    if not all(isinstance(tensor, Tensor) and tensor.ndim >= 3 for tensor in (query, key, value)):
        raise ValueError('Grouped attention needs native tensors with head, sequence and feature axes')
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError('Grouped attention requires matching tensor dtypes')
    heads, kv_heads = query.shape[-3], key.shape[-3]
    if kv_heads != value.shape[-3] or heads % kv_heads:
        raise ValueError('Grouped attention needs matching key/value heads that divide the query heads')
    if tile_rows is not None:
        return _tiled_grouped_attention(query, key, value, causal=causal, kernel=kernel, tile_rows=tile_rows)
    if heads == kv_heads:
        return scaled_dot_product_attention(query, key, value, causal=causal, kernel=kernel)

    leading = broadcast_shape(broadcast_shape(query.shape[:-3], key.shape[:-3]), value.shape[:-3])
    if len(leading) + 4 > 8:
        # Fit the additional group axis inside the native rank cap.
        def collapse(tensor):
            batch = tensor.shape[:-3]
            flat = tensor.reshape(math.prod(batch), *tensor.shape[-3:])
            return flat if batch == leading else flat.take(broadcast_map(batch, leading))

        query, key, value = (collapse(tensor) for tensor in (query, key, value))

    q = query.reshape(*query.shape[:-3], kv_heads, heads // kv_heads, *query.shape[-2:])
    k = key.reshape(*key.shape[:-2], 1, *key.shape[-2:])
    v = value.reshape(*value.shape[:-2], 1, *value.shape[-2:])
    attended = scaled_dot_product_attention(q, k, v, causal=causal, kernel=kernel)
    return attended.reshape(*leading, heads, *attended.shape[-2:])


def _binary_loss_vjp(logit, label, seed, count):
    magnitude = abs(logit)
    if magnitude <= 1.:
        # Center at 1/2 so nearby soft targets retain the small residual.
        offset = -math.expm1(-magnitude)
        denominator = 4 - 2 * offset
        if label == .5 and offset < float_info.min * denominator * count:
            return (seed / (denominator * count)) * math.copysign(offset, logit)
        slope = (.5 - label) + math.copysign(offset / denominator, logit)
        return seed * (slope / count)
    base = 1 - label if logit > 0 else -label
    if magnitude > 700.:
        # Here the logistic denominator rounds to one.
        correction = _weighted_exp(seed, -magnitude, 1 / count)
        return (seed / count) * base - math.copysign(1., logit) * correction
    tail = math.exp(-magnitude)
    return seed * ((base - math.copysign(tail / (1 + tail), logit)) / count)


def binary_cross_entropy(logits, target):
    """Mean binary cross-entropy with logits and constant labels in [0, 1]."""
    if not isinstance(logits, Tensor):
        raise TypeError('BCE logits must be a native Tensor')
    if not isinstance(target, Tensor):
        target = Tensor(same_shape_values(target, logits.shape), shape=logits.shape)
    if target.requires_grad or _has_tangent(target):
        raise ValueError('BCE targets are constant in the native reference contract')
    scores, labels = logits._flat, target._flat
    if target.shape != logits.shape or any(not 0 <= label <= 1 for label in labels):
        raise ValueError('BCE targets must match logits and lie in [0,1]')
    terms = [((1 - label) * score if score >= 0 else -label * score)
             + math.log1p(math.exp(-abs(score))) for score, label in zip(scores, labels)]

    def backward(seed):
        count = len(scores)
        return [(logits, [_binary_loss_vjp(score, label, seed[0], count)
                          for score, label in zip(scores, labels)])]

    def propagate(direction):
        return [math.fsum(_binary_loss_vjp(score, label, tangent, len(scores))
                          for score, label, tangent in zip(scores, labels, direction))]

    shape = (1, 1) if logits.ndim == 2 else ()
    return Tensor._op_flat([_mean_values(terms)], shape, (logits,), backward, jvp=propagate)


def cross_entropy(logits,targets):
    """Mean categorical loss over the last axis, with shape-matched integer labels."""
    if not isinstance(logits,Tensor) or not logits.ndim:raise ValueError('Logits require a class dimension')
    classes = logits.shape[-1]
    labels = []

    def collect(value, shape):
        if not shape:
            if type(value) is not int or not 0 <= value < classes:
                raise ValueError('Provide integer class indices within bounds')
            labels.append(value)
            return
        if not isinstance(value, (list, tuple)) or len(value) != shape[0]:
            raise ValueError('Provide one integer class index per logit row')
        for child in value:
            collect(child, shape[1:])

    collect(targets, logits.shape[:-1])
    terms = []
    rows = []
    needs_derivative = _tracks_grad(logits) or _has_tangent(logits)
    for start, label in zip(range(0, logits.numel(), classes), labels):
        scores = logits._flat[start:start + classes]
        shifts, peak_index, tail_peak, tail_mass, tail = _log_normalizer(scores)
        normalizer = math.log1p(tail)
        gap = -shifts[label]
        if math.isinf(gap):
            # An oversized row can still have a representable batch mean.
            from fractions import Fraction

            gap = Fraction(scores[peak_index]) - Fraction(scores[label])
            normalizer = Fraction(normalizer)
        terms.append(gap + normalizer)
        if needs_derivative:
            rows.append((shifts, peak_index, tail_peak, tail_mass, 1 + tail, label))

    def backward(seed):
        weight = seed[0]
        count = len(rows)
        gradient = []
        for shifts, peak_index, tail_peak, tail_mass, denominator, label in rows:
            scale = 1 / (denominator * count)
            partials = [_weighted_exp(weight, shift, scale) for shift in shifts]
            if label == peak_index:
                partials[label] = -_weighted_exp(weight, tail_peak, tail_mass * scale)
            else:
                partials[label] = -weight * ((1 - math.exp(shifts[label]) / denominator) / count)
            gradient.extend(partials)
        return [(logits, gradient)]

    def propagate(direction):
        def row_terms():
            for index, (shifts, _, _, _, denominator, label) in enumerate(rows):
                start = index * classes
                target = direction[start + label]
                scale = 1 / (denominator * len(rows))
                for column, shift in enumerate(shifts):
                    if column == label:
                        continue
                    tangent = direction[start + column]
                    difference = tangent - target
                    if math.isfinite(difference):
                        yield _weighted_exp(difference, shift, scale)
                    else:
                        yield _weighted_exp(tangent, shift, scale) - _weighted_exp(target, shift, scale)
        return [math.fsum(row_terms())]

    shape = (1, 1) if logits.ndim == 2 else ()
    return Tensor._op_flat([_mean_values(terms)], shape, (logits,), backward, jvp=propagate, fp32=True)


class Linear(Module):
    def __init__(self,inputs,outputs,*,seed=0,dtype='float64'):
        super().__init__()
        if type(inputs) is not int or type(outputs) is not int or min(inputs,outputs)<1 or inputs*outputs>_MAX_ELEMENTS: raise ValueError('Positive integer dimensions required')
        rng=random.Random(seed); scale=1/math.sqrt(inputs)
        self.register_parameter('weight', Tensor([[rng.uniform(-scale,scale) for _ in range(outputs)]
                                                  for _ in range(inputs)], requires_grad=True, dtype=dtype))
        self.register_parameter('bias', Tensor([[0.0]*outputs], requires_grad=True, dtype=dtype))
    def __call__(self,x,*,kernel=None):
        projected = x @ self.weight if kernel is None else x.matmul(self.weight, kernel=kernel)
        return projected + (self.bias.reshape(self.bias.shape[1]) if x.ndim == 1 else self.bias)
    def state_dict(self): return {'format':'nil-native-linear-v1','dtype':self.weight.dtype,'device':'cpu','weight':self.weight.tolist(),'bias':self.bias.tolist()}
    def load_state_dict(self,state):
        if state.get('format')!='nil-native-linear-v1' or state.get('dtype')!=self.weight.dtype or state.get('device')!='cpu': raise ValueError('Unsupported native model format/dtype/device')
        weights,bias=_matrix(state['weight']),_matrix(state['bias'])
        if (len(weights),len(weights[0]))!=self.weight.shape or (len(bias),len(bias[0]))!=self.bias.shape: raise ValueError('Model shape differs')
        self.load_parameter_state_dict({'weight': weights, 'bias': bias})


class SGD:
    def __init__(self,parameters,*,lr=.01,momentum=0,weight_decay=0):
        self.parameters=list(parameters)
        if not self.parameters or len({id(p) for p in self.parameters})!=len(self.parameters) or any(not isinstance(p,Tensor) or not p.requires_grad or not p._is_leaf() for p in self.parameters): raise ValueError('Optimizer needs unique differentiable leaf tensors')
        if any(p.dtype != 'float64' for p in self.parameters):
            raise NotImplementedError('Native SGD requires float64 parameters')
        if not all(type(v) in (int,float) and math.isfinite(v) for v in (lr,momentum,weight_decay)) or lr<=0 or not 0<=momentum<1 or weight_decay<0: raise ValueError('Invalid optimizer configuration')
        self.lr,self.momentum,self.weight_decay=lr,momentum,weight_decay; self.steps=0
        self.velocity=[_zeros(p.shape) for p in self.parameters]
    def zero_grad(self):
        for parameter in self.parameters: parameter.zero_grad()
    def step(self):
        staged=[]
        for p,velocity in zip(self.parameters,self.velocity):
            if p.grad is None: raise ValueError('All optimized parameters need gradients')
            gradient=same_shape_values(p.grad,p.shape);previous=same_shape_values(velocity,p.shape)
            v=[self.momentum*old+g+self.weight_decay*value for old,g,value in zip(previous,gradient,p._flat)]
            values=[value-self.lr*moment for value,moment in zip(p._flat,v)]
            unpack(v);unpack(values)
            staged.append((p,nest(values,p.shape),_lists(nest(v,p.shape))))
        for index,(p,values,v) in enumerate(staged): p.assign(values);self.velocity[index]=v
        self.steps+=1
    def state_dict(self): return {'format':'nil-native-sgd-v1','lr':self.lr,'momentum':self.momentum,'weight_decay':self.weight_decay,'steps':self.steps,'velocity':_lists(self.velocity)}
    def load_state_dict(self,state):
        if not isinstance(state,dict) or any(state.get(key)!=getattr(self,key) for key in ('lr','momentum','weight_decay')) or state.get('format')!='nil-native-sgd-v1' or type(state.get('steps')) is not int or state['steps']<0 or not isinstance(state.get('velocity'),list) or len(state['velocity'])!=len(self.parameters): raise ValueError('Optimizer state/config differs')
        values=[_lists(nest(same_shape_values(v,p.shape),p.shape)) for v,p in zip(state['velocity'],self.parameters)]
        self.velocity=values;self.steps=state['steps']



class Adam:
    """Native Adam with deterministic global clipping and staged parameter commits."""
    def __init__(self, parameters, *, lr=.001, betas=(.9,.999), eps=1e-8, weight_decay=0,
                 max_grad_norm=None, chunk_size=4096):
        self.parameters=list(parameters)
        if not self.parameters or len({id(p) for p in self.parameters})!=len(self.parameters) or any(not isinstance(p,Tensor) or not p.requires_grad or not p._is_leaf() for p in self.parameters):
            raise ValueError('Optimizer needs unique differentiable leaf tensors')
        if len({p.dtype for p in self.parameters}) != 1:
            raise ValueError('Native Adam parameters must use one dtype')
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError('Adam chunk_size must be a positive integer')
        if max_grad_norm is not None and (type(max_grad_norm) not in (int, float)
                                           or not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError('max_grad_norm must be a finite positive number')
        if not isinstance(betas,(list,tuple)) or len(betas)!=2:
            raise ValueError('Provide two Adam decay coefficients')
        if not all(type(value) in (int,float) and math.isfinite(value) for value in (lr,eps,weight_decay,*betas)) or lr<=0 or eps<=0 or weight_decay<0 or any(not 0<=beta<1 for beta in betas):
            raise ValueError('Invalid Adam configuration')
        self.lr,self.betas,self.eps,self.weight_decay=lr,tuple(betas),eps,weight_decay
        self.max_grad_norm,self.chunk_size=max_grad_norm,chunk_size
        self.steps=0
        self.first=[array('f', [0]) * p.numel() if p.dtype == 'float32' else _zeros(p.shape)
                    for p in self.parameters]
        self.second=[array('f', [0]) * p.numel() if p.dtype == 'float32' else _zeros(p.shape)
                     for p in self.parameters]

    def zero_grad(self):
        for parameter in self.parameters:parameter.zero_grad()

    def step(self):
        staged=[];next_step=self.steps+1;b1,b2=self.betas
        gradients=[]
        for parameter in self.parameters:
            if parameter.grad is None: raise ValueError('All optimized parameters need gradients')
            gradients.append(parameter._grad if parameter.dtype == 'float32'
                             else same_shape_values(parameter.grad, parameter.shape))
        if self.max_grad_norm is not None:
            norm = 0.
            for gradient in gradients:
                for value in gradient:
                    norm = math.hypot(norm, value)
            scale = min(1., self.max_grad_norm / norm) if norm else 1.
            if scale < 1:
                gradients = [[value * scale for value in gradient] for gradient in gradients]
        for p,first,second,gradient in zip(self.parameters,self.first,self.second,gradients):
            previous=first if p.dtype == 'float32' else same_shape_values(first,p.shape)
            variances=second if p.dtype == 'float32' else same_shape_values(second,p.shape)
            moment=array('f') if p.dtype == 'float32' else []
            variance=array('f') if p.dtype == 'float32' else []
            values=array('f') if p.dtype == 'float32' else []
            for start in range(0, p.numel(), self.chunk_size):
                stop = min(start + self.chunk_size, p.numel())
                for index in range(start, stop):
                    value,g,old_m,old_v = p._flat[index],gradient[index],previous[index],variances[index]
                    g += self.weight_decay * value
                    m=b1*old_m+(1-b1)*g;v=b2*old_v+(1-b2)*g*g
                    moment.append(m);variance.append(v)
                    values.append(value-self.lr*(m/(1-b1**next_step))/(math.sqrt(v/(1-b2**next_step))+self.eps))
            if p.dtype == 'float32':
                if not all(math.isfinite(value) for buffer in (moment, variance, values) for value in buffer):
                    raise ValueError('Adam update contains nonfinite FP32 values')
                staged.append((p,values,moment,variance))
            else:
                unpack(moment);unpack(variance);unpack(values)
                staged.append((p,nest(values,p.shape),_lists(nest(moment,p.shape)),_lists(nest(variance,p.shape))))
        for index,(p,values,first,second) in enumerate(staged):
            if p.dtype == 'float32':
                p._assign_owned_float32(values)
                self.first[index],self.second[index]=first,second
            else:
                p.assign(values);self.first[index]=first;self.second[index]=second
        self.steps=next_step

    def state_dict(self):
        return {'format':'nil-native-adam-v1','lr':self.lr,'betas':list(self.betas),'eps':self.eps,
                'weight_decay':self.weight_decay,'steps':self.steps,
                'first':[_lists(nest(value,p.shape)) if p.dtype == 'float32' else _lists(value)
                         for p,value in zip(self.parameters,self.first)],
                'second':[_lists(nest(value,p.shape)) if p.dtype == 'float32' else _lists(value)
                          for p,value in zip(self.parameters,self.second)],
                'max_grad_norm':self.max_grad_norm,'chunk_size':self.chunk_size}

    def load_state_dict(self, state):
        if not isinstance(state,dict) or state.get('format')!='nil-native-adam-v1' or any(state.get(key)!=getattr(self,key) for key in ('lr','eps','weight_decay')) or state.get('betas')!=list(self.betas) or type(state.get('steps')) is not int or state['steps']<0 or state.get('max_grad_norm') != self.max_grad_norm or state.get('chunk_size', 4096) != self.chunk_size:
            raise ValueError('Adam state/config differs')
        buffers=[]
        for key in ('first','second'):
            values=state.get(key)
            if not isinstance(values,list) or len(values)!=len(self.parameters):raise ValueError('Adam state parameter count differs')
            matrices=[same_shape_values(value,p.shape) for value,p in zip(values,self.parameters)]
            if key=='second' and any(value<0 for matrix in matrices for value in matrix):raise ValueError('Adam variance must be nonnegative')
            buffers.append([array('f', value) if p.dtype == 'float32'
                            else _lists(nest(value,p.shape))
                            for value,p in zip(matrices,self.parameters)])
        self.first,self.second=buffers;self.steps=state['steps']


class FileBackedAdam:
    """Synchronous FP32 Adam whose moment tiles live in private files."""
    def __init__(self, parameters, path, *, lr=.001, betas=(.9,.999), eps=1e-8,
                 weight_decay=0, max_grad_norm=None, chunk_size=4096,
                 disk_budget_bytes, ram_budget_bytes, training_ram_bytes,
                 checkpoint_generation_bytes=None, retained_generations=2, headroom_bytes=0):
        from ._native_offload import FileMomentStore

        self.parameters = list(parameters)
        if (not self.parameters or len({id(p) for p in self.parameters}) != len(self.parameters)
                or any(not isinstance(p, Tensor) or not p.requires_grad or not p._is_leaf()
                       or p.dtype != 'float32' for p in self.parameters)):
            raise ValueError('FileBackedAdam requires unique differentiable FP32 leaf tensors')
        if not isinstance(betas, (list, tuple)) or len(betas) != 2:
            raise ValueError('Provide two Adam decay coefficients')
        if not all(type(value) in (int, float) and math.isfinite(value)
                   for value in (lr, eps, weight_decay, *betas)) or lr <= 0 or eps <= 0 or weight_decay < 0 or any(not 0 <= beta < 1 for beta in betas):
            raise ValueError('Invalid Adam configuration')
        if max_grad_norm is not None and (type(max_grad_norm) not in (int, float)
                                          or not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError('max_grad_norm must be a finite positive number')
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError('Adam chunk_size must be a positive integer')
        if chunk_size * 4 % 4096:
            raise ValueError('FileBackedAdam chunk_size must be 4 KiB aligned')
        if type(training_ram_bytes) is not int or training_ram_bytes <= 0:
            raise ValueError('FileBackedAdam requires a positive training_ram_bytes estimate')
        if type(ram_budget_bytes) is not int or ram_budget_bytes <= 0:
            raise ValueError('FileBackedAdam requires a positive ram_budget_bytes limit')
        self.lr, self.betas, self.eps, self.weight_decay = lr, tuple(betas), eps, weight_decay
        self.max_grad_norm, self.chunk_size, self.steps = max_grad_norm, chunk_size, 0
        self._offsets = []
        offset = 0
        for parameter in self.parameters:
            offset = ((offset + chunk_size - 1) // chunk_size) * chunk_size
            self._offsets.append(offset)
            offset += parameter.numel()
        offset = ((offset + chunk_size - 1) // chunk_size) * chunk_size
        self.store = FileMomentStore(
            path, parameter_count=offset, chunk_elements=chunk_size, disk_budget_bytes=disk_budget_bytes,
            training_ram_bytes=training_ram_bytes, checkpoint_generation_bytes=checkpoint_generation_bytes,
            retained_generations=retained_generations, headroom_bytes=headroom_bytes,
            ram_budget_bytes=ram_budget_bytes)
        self.capacity_plan = self.store.plan
        self._failed = False

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()

    def step(self):
        if self._failed:
            raise RuntimeError('File-backed Adam is damaged; restore from the last checkpoint')
        gradients = []
        for parameter in self.parameters:
            if parameter.grad is None:
                raise ValueError('All optimized parameters need gradients')
            gradients.append(parameter._grad)
        scale = 1.
        if self.max_grad_norm is not None:
            norm = 0.
            for gradient in gradients:
                for value in gradient:
                    norm = math.hypot(norm, value)
            if norm > self.max_grad_norm:
                scale = self.max_grad_norm / norm
        b1, b2 = self.betas
        next_step = self.steps + 1
        first = array('f', [0]) * self.chunk_size
        second = array('f', [0]) * self.chunk_size
        first_next = array('f', [0]) * self.chunk_size
        second_next = array('f', [0]) * self.chunk_size
        values = array('f', [0]) * self.chunk_size
        try:
            for parameter, gradient, offset in zip(self.parameters, gradients, self._offsets):
                for start in range(0, parameter.numel(), self.chunk_size):
                    count = min(self.chunk_size, parameter.numel() - start)
                    global_offset = offset + start
                    self.store.read_tile(0, global_offset, count, first)
                    self.store.read_tile(1, global_offset, count, second)
                    for i in range(count):
                        value = parameter._flat[start + i]
                        grad = gradient[start + i] * scale + self.weight_decay * value
                        moment = b1 * first[i] + (1 - b1) * grad
                        variance = b2 * second[i] + (1 - b2) * grad * grad
                        first_next[i] = moment
                        second_next[i] = variance
                        values[i] = value - self.lr * (moment / (1 - b1 ** next_step)) / (
                            math.sqrt(variance / (1 - b2 ** next_step)) + self.eps)
                    if not all(math.isfinite(buffer[i]) for buffer in (first_next, second_next, values)
                               for i in range(count)):
                        raise ValueError('File-backed Adam update contains nonfinite FP32 values')
                    self.store.write_tile(0, global_offset, first_next, count)
                    self.store.write_tile(1, global_offset, second_next, count)
                    for i in range(count):
                        parameter._flat[start + i] = values[i]
                    parameter._mark_mutated()
            self.store.flush()
        except BaseException:
            self._failed = True
            raise
        self.steps = next_step

    def state_dict(self):
        if self._failed:
            raise RuntimeError('Cannot checkpoint damaged file-backed Adam state')
        moments = [[], []]
        for offset, parameter in zip(self._offsets, self.parameters):
            for kind in (0, 1):
                flat = array('f')
                for start in range(0, parameter.numel(), self.chunk_size):
                    count = min(self.chunk_size, parameter.numel() - start)
                    flat.extend(self.store.read_tile(kind, offset + start, count))
                moments[kind].append(_lists(nest(flat, parameter.shape)))
        return {'format': 'nil-native-adam-v1', 'lr': self.lr, 'betas': list(self.betas),
                'eps': self.eps, 'weight_decay': self.weight_decay, 'steps': self.steps,
                'first': moments[0], 'second': moments[1], 'max_grad_norm': self.max_grad_norm,
                'chunk_size': self.chunk_size}

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('format') != 'nil-native-adam-v1'
                or any(state.get(key) != getattr(self, key) for key in ('lr', 'eps', 'weight_decay'))
                or state.get('betas') != list(self.betas)
                or state.get('max_grad_norm') != self.max_grad_norm
                or state.get('chunk_size', 4096) != self.chunk_size
                or type(state.get('steps')) is not int or state['steps'] < 0):
            raise ValueError('File-backed Adam state/config differs')
        try:
            for kind, name in enumerate(('first', 'second')):
                values = state.get(name)
                if not isinstance(values, list) or len(values) != len(self.parameters):
                    raise ValueError('File-backed Adam state parameter count differs')
                for offset, parameter, value in zip(self._offsets, self.parameters, values):
                    flat = same_shape_values(value, parameter.shape)
                    if kind == 1 and any(x < 0 for x in flat):
                        raise ValueError('Adam variance must be nonnegative')
                    for start in range(0, len(flat), self.chunk_size):
                        self.store.write_tile(kind, offset + start,
                                              array('f', flat[start:start + self.chunk_size]))
            self.store.flush()
            self.steps = state['steps']
        except BaseException:
            self._failed = True
            raise

    def close(self):
        self.store.close()

    def cleanup(self):
        self.store.cleanup()


def fit(model,features,targets,*,epochs=100,lr=.01,loss='mse',optimizer='sgd'):
    if not callable(model) or not callable(getattr(model,'parameters',None)): raise TypeError('nil.native.fit requires a callable native model exposing parameters()')
    if type(epochs) is not int or not 1<=epochs<=10000 or loss not in ('mse','bce_logits','cross_entropy') or optimizer not in ('sgd','adam'): raise ValueError('Choose 1–10000 epochs, mse/bce_logits/cross_entropy and sgd/adam')
    x=Tensor(features);y=targets if loss=='cross_entropy' else Tensor(targets)
    optimizer=(SGD if optimizer=='sgd' else Adam)(model.parameters(),lr=lr); history=[]
    for _ in range(epochs):
        optimizer.zero_grad(); prediction=model(x)
        if loss!='cross_entropy' and prediction.shape!=y.shape: raise ValueError('Target shape differs; broadcasting targets is disabled')
        value=cross_entropy(prediction,y) if loss=='cross_entropy' else mse(prediction,y) if loss=='mse' else binary_cross_entropy(prediction,y)
        value.backward(); optimizer.step(); history.append(value.item())
    return {'model':model,'history':history,'steps':epochs}


def _model_payload(model, optimizer):
    if optimizer is not None and [id(p) for p in optimizer.parameters]!=[id(p) for p in model.parameters()]:
        raise ValueError('Optimizer parameters must match the saved model in order')
    return {'format':'nil-native-v1','model':model.state_dict(),'optimizer':optimizer.state_dict() if optimizer else None}


def save(model,path,*,optimizer=None):
    if not callable(getattr(model,'state_dict',None)): raise TypeError('Expected a native model exposing state_dict()')
    return _save_json(path, _model_payload(model, optimizer), label='Native')


def load(path):
    return _restore_model(_load_json(path, label='native'))


def _restore_model(state):
    if not isinstance(state, dict) or state.get('format')!='nil-native-v1': raise ValueError('Unsupported native artifact')
    model=_from_state(state['model'])
    optimizer=None
    if state.get('optimizer') is not None:
        config=state['optimizer']
        if config.get('format')=='nil-native-adam-v1':
            optimizer=Adam(model.parameters(),lr=config['lr'],betas=config['betas'],eps=config['eps'],
                           weight_decay=config['weight_decay'],max_grad_norm=config.get('max_grad_norm'),
                           chunk_size=config.get('chunk_size', 4096))
        elif config.get('format')=='nil-native-sgd-v1':
            optimizer=SGD(model.parameters(),lr=config['lr'],momentum=config['momentum'],weight_decay=config['weight_decay'])
        else:raise ValueError('Unsupported native optimizer format')
        optimizer.load_state_dict(config)
    return model,optimizer


class Tanh:
    def __call__(self,values): return values.tanh()
    def parameters(self): return []
    def state_dict(self): return {'format':'nil-native-tanh-v1'}


class ReLU:
    def __call__(self,values): return values.relu()
    def parameters(self): return []
    def state_dict(self): return {'format':'nil-native-relu-v1'}


class LayerNorm(Module):
    """Native trailing-axis normalization with optional trainable affine parameters."""

    def __init__(self, normalized_shape, *, eps=1e-5, elementwise_affine=True, dtype='float64'):
        super().__init__()
        self.normalized_shape, self.eps = _normalization_config(normalized_shape, eps)
        if type(elementwise_affine) is not bool:
            raise TypeError('LayerNorm elementwise_affine must be boolean')
        if dtype not in ('float32', 'float64'):
            raise ValueError('LayerNorm supports float32 and float64 on CPU')
        self._dtype = dtype
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            size = math.prod(self.normalized_shape)
            self.register_parameter('weight', Tensor([1.] * size, shape=self.normalized_shape,
                                                     requires_grad=True, dtype=dtype))
            self.register_parameter('bias', Tensor([0.] * size, shape=self.normalized_shape,
                                                   requires_grad=True, dtype=dtype))
        else:
            self.weight = self.bias = None

    def __call__(self, values):
        if isinstance(values, Tensor) and values.dtype != self._dtype:
            raise ValueError('LayerNorm requires the input to match its dtype')
        return layer_norm(values, self.normalized_shape, self.weight, self.bias, eps=self.eps)

    def _config(self):
        return self.normalized_shape, self.eps, self.elementwise_affine, self._dtype

    def state_dict(self):
        return {'format': 'nil-native-layernorm-v1', 'dtype': self._dtype, 'device': 'cpu',
                'normalized_shape': list(self.normalized_shape), 'eps': self.eps,
                'elementwise_affine': self.elementwise_affine,
                'weight': self.weight.tolist() if self.elementwise_affine else None,
                'bias': self.bias.tolist() if self.elementwise_affine else None}

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('format') != 'nil-native-layernorm-v1'
                or state.get('dtype') != self._dtype or state.get('device') != 'cpu'):
            raise ValueError('Unsupported native LayerNorm format, dtype or device')
        shape, eps = _normalization_config(state.get('normalized_shape'), state.get('eps'))
        if ((shape, eps, state.get('elementwise_affine'), state['dtype']) != self._config()
                or type(state.get('elementwise_affine')) is not bool):
            raise ValueError('Native LayerNorm configuration differs')
        saved = state.get('weight'), state.get('bias')
        if not self.elementwise_affine:
            if saved != (None, None):
                raise ValueError('Non-affine LayerNorm cannot load affine parameters')
            return
        for value in saved:
            if unpack(value)[0] != self.normalized_shape:
                raise ValueError('Native LayerNorm parameter shape differs')
        self.load_parameter_state_dict({'weight': saved[0], 'bias': saved[1]})


class Sequential:
    def __init__(self,*layers):
        if not layers or len(layers)>16 or any(type(layer) not in (Linear,Tanh,ReLU,LayerNorm,Conv2d) for layer in layers): raise ValueError('Use 1–16 native Linear/Tanh/ReLU/LayerNorm/Conv2d layers')
        if sum(p.numel() for layer in layers for p in layer.parameters())>_MAX_ELEMENTS: raise ValueError('Network exceeds native parameter budget')
        self.layers=tuple(layers)
    def __call__(self,values):
        for layer in self.layers: values=layer(values)
        return values
    def parameters(self): return [parameter for layer in self.layers for parameter in layer.parameters()]
    def state_dict(self): return {'format':'nil-native-sequential-v1','layers':[layer.state_dict() for layer in self.layers]}
    def load_state_dict(self,state):
        restored=_from_state(state)
        if type(restored) is not Sequential or [type(layer) for layer in restored.layers]!=[type(layer) for layer in self.layers] or [(p.shape, p.dtype) for p in restored.parameters()]!=[(p.shape, p.dtype) for p in self.parameters()]: raise ValueError('Native network structure differs')
        for layer, saved in zip(self.layers, restored.layers):
            if isinstance(layer, (LayerNorm, Conv2d)) and layer._config() != saved._config():
                raise ValueError(f'Native network {type(layer).__name__} configuration differs')
        for parameter,saved in zip(self.parameters(),restored.parameters()): parameter.assign(saved.data)


class _CausalBlock(Module):
    def __init__(self, width, heads, kv_heads, hidden_width, rng, dtype):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.register_module('attention_norm', LayerNorm(width, dtype=dtype))
        kv_width = width // heads * kv_heads
        for name in ('query', 'key', 'value', 'projection'):
            projected_width = kv_width if name in ('key', 'value') else width
            self.register_module(name, Linear(width, projected_width, seed=rng.getrandbits(64), dtype=dtype))
        self.register_module('feedforward_norm', LayerNorm(width, dtype=dtype))
        self.register_module('expand', Linear(width, hidden_width, seed=rng.getrandbits(64), dtype=dtype))
        self.register_module('contract', Linear(hidden_width, width, seed=rng.getrandbits(64), dtype=dtype))

    def _project_attention(self, values, kernel):
        batch, length, width = values.shape
        head_width = width // self.heads
        normalized = self.attention_norm(values)
        return tuple(project(normalized, kernel=kernel).reshape(batch, length, heads, head_width).permute(0, 2, 1, 3)
                     for project, heads in
                     ((self.query, self.heads), (self.key, self.kv_heads), (self.value, self.kv_heads)))

    def _finish(self, values, attention, kernel):
        batch, length, width = values.shape
        merged = attention.permute(0, 2, 1, 3).reshape(batch, length, width)
        residual = values + self.projection(merged, kernel=kernel)
        hidden = self.expand(self.feedforward_norm(residual), kernel=kernel).tanh()
        return residual + self.contract(hidden, kernel=kernel)

    def __call__(self, values, *, kernel, tile_rows=None):
        q, k, v = self._project_attention(values, kernel)
        return self._finish(values, grouped_query_attention(q, k, v, causal=True, kernel=kernel,
                                                           tile_rows=tile_rows), kernel)

    def _decode(self, values, cached, past, kernel):
        q, k, v = self._project_attention(values, kernel)
        if cached is None:
            attention = grouped_query_attention(q, k, v, causal=True, kernel=kernel)
            pages = _append_pages((), k, v)
        else:
            pages = _append_pages(cached, k, v)
            attention = _paged_attention(q, pages, past, self.kv_heads, kernel)
        return self._finish(values, attention, kernel), pages


class CausalLM(Module):
    """Bounded native decoder-only language model with resumable optimizer state."""

    def __init__(self, vocab_size, width, heads, *, max_length=32, layers=1,
                 hidden_width=None, tie_weights=False, seed=0, kv_heads=None, dtype='float64'):
        super().__init__()
        if any(type(value) is not int or value <= 0
               for value in (vocab_size, width, heads, max_length, layers)):
            raise ValueError('CausalLM dimensions must be positive integers')
        if width % heads or layers > 16:
            raise ValueError('CausalLM width must divide into heads and layers must be at most 16')
        kv_heads = heads if kv_heads is None else kv_heads
        if type(kv_heads) is not int or kv_heads <= 0 or heads % kv_heads:
            raise ValueError('CausalLM kv_heads must be a positive divisor of heads')
        hidden_width = 2 * width if hidden_width is None else hidden_width
        if type(hidden_width) is not int or hidden_width <= 0:
            raise ValueError('CausalLM hidden_width must be a positive integer')
        if type(tie_weights) is not bool or type(seed) is not int:
            raise TypeError('CausalLM requires a boolean tie_weights and integer seed')
        kv_width = width // heads * kv_heads
        block_size = (2 * (width + kv_width) * (width + 1) + 4 * width
                      + 2 * width * hidden_width + hidden_width + width)
        head_size = vocab_size if tie_weights else width * vocab_size + vocab_size
        total = (vocab_size + max_length) * width + layers * block_size + 2 * width + head_size
        if total > _MAX_ELEMENTS:
            raise ValueError('CausalLM exceeds the native parameter budget')
        if max_length * max(vocab_size, width, hidden_width, heads * max_length) > _MAX_ELEMENTS:
            raise ValueError('CausalLM max_length exceeds the native activation budget')
        self._config = dict(vocab_size=vocab_size, width=width, heads=heads, max_length=max_length,
                            layers=layers, hidden_width=hidden_width, tie_weights=tie_weights)
        self._checkpoint_format = 'nil-native-causal-lm-v1'
        if kv_heads != heads:
            self._checkpoint_format = 'nil-native-causal-lm-v2'
            self._config['kv_heads'] = kv_heads
        rng = random.Random(seed)
        scale = 1 / math.sqrt(width)
        for name, count in (('embedding', vocab_size), ('position', max_length)):
            data = [rng.uniform(-scale, scale) for _ in range(count * width)]
            self.register_parameter(name, Tensor(data, shape=(count, width), requires_grad=True, dtype=dtype))
        self._blocks = tuple(f'block{index}' for index in range(layers))
        for name in self._blocks:
            self.register_module(name, _CausalBlock(width, heads, kv_heads, hidden_width, rng, dtype))
        self.register_module('final_norm', LayerNorm(width, dtype=dtype))
        if tie_weights:
            self.register_parameter('output_bias', Tensor([0.] * vocab_size, shape=(vocab_size,),
                                                          requires_grad=True, dtype=dtype))
        else:
            self.register_module('output', Linear(width, vocab_size, seed=rng.getrandbits(64), dtype=dtype))

    def _check_token_ids(self, row):
        vocab = self._config['vocab_size']
        if any(type(token) is not int or not 0 <= token < vocab for token in row):
            raise ValueError('CausalLM token IDs must be integers within vocabulary')

    def _check_activation_budget(self, batch, length, *, attention_tile_rows=None):
        config = self._config
        width = max(config['vocab_size'], config['width'], config['hidden_width'])
        if attention_tile_rows is None:
            width = max(width, config['heads'] * length)
        else:
            _check_tile_rows(attention_tile_rows)
            head_width = config['width'] // config['heads']
            _check_attention_work(batch, config['heads'], length, length, head_width, head_width)
        if batch * length * width > _MAX_ELEMENTS:
            raise ValueError('Token batch exceeds the native activation budget')

    def estimate_training_bytes(self, batch_size, length=None, *, optimizer='adam',
                                dataset_tokens=0, attention_tile_rows=None):
        """Conservative tensor-storage estimate for one training step, in bytes."""
        if (type(batch_size) is not int or batch_size <= 0 or type(dataset_tokens) is not int
                or dataset_tokens < 0 or optimizer not in ('adam', 'sgd')):
            raise ValueError('Invalid native training memory estimate inputs')
        config = self._config
        length = config['max_length'] if length is None else length
        if type(length) is not int or not 0 < length <= config['max_length']:
            raise ValueError('Invalid native training estimate sequence length')
        self._check_activation_budget(batch_size, length, attention_tile_rows=attention_tile_rows)
        parameters = sum(tensor.numel() for tensor in self.parameters())
        element_bytes = 4 if self.embedding.dtype == 'float32' else 8
        batch_values = batch_size * length
        width = config['width']
        # Keep one layer's hidden/intermediate tensors per layer plus logits and the larger attention workspace.
        activation = batch_values * (config['layers'] * (4 * width + 2 * config['hidden_width'])
                                     + config['vocab_size'])
        attention = (batch_size * config['heads'] * length *
                     (min(length, attention_tile_rows) if attention_tile_rows else length))
        optimizer_values = parameters * (1 + (2 if optimizer == 'adam' else 0))
        # Gradients, optimizer moments, activations, attention workspace, and compact queued token IDs.
        return element_bytes * (parameters + optimizer_values + activation + attention) + dataset_tokens * 16

    def _prepare_tokens(self, tokens, *, cache_length=None, attention_tile_rows=None):
        if not isinstance(tokens, (tuple, list)) or not tokens or not isinstance(tokens[0], (tuple, list)):
            raise ValueError('CausalLM expects a nonempty batch of token rows')
        batch, length = len(tokens), len(tokens[0])
        config = self._config
        if not 0 < length <= config['max_length']:
            raise ValueError('Token row length must be within the configured maximum')
        if cache_length is None:
            self._check_activation_budget(batch, length, attention_tile_rows=attention_tile_rows)
        else:
            total = cache_length + length
            if total > config['max_length']:
                raise ValueError('Decoder cache exceeds the configured maximum sequence length')
            if batch * length * max(config['vocab_size'], config['width'], config['hidden_width'],
                                    config['heads'] * total) > _MAX_ELEMENTS:
                raise ValueError('Decoder chunk exceeds the native activation budget')
        flat = []
        for row in tokens:
            if not isinstance(row, (tuple, list)) or len(row) != length:
                raise ValueError('All CausalLM token rows must have the same length')
            self._check_token_ids(row)
            flat.extend(row)
        return batch, length, flat

    def __call__(self, tokens, *, kernel=None, attention_tile_rows=None):
        if self.embedding.dtype == 'float32':
            _require_fp32_kernel(kernel)
        batch, length, flat = self._prepare_tokens(tokens, attention_tile_rows=attention_tile_rows)
        values = self.embedding.take(flat).reshape(batch, length, self._config['width']) + self.position[:length]
        for name in self._blocks:
            values = getattr(self, name)(values, kernel=kernel, tile_rows=attention_tile_rows)
        return self._project_logits(values, kernel)

    def _project_logits(self, values, kernel):
        normalized = self.final_norm(values)
        if self._config['tie_weights']:
            return normalized.matmul(self.embedding.T, kernel=kernel) + self.output_bias
        return self.output(normalized, kernel=kernel)

    def _parameter_versions(self):
        return tuple((ref(tensor), tensor._version) for tensor in self.parameters())

    def decode(self, tokens, cache=None, *, kernel=None):
        """Return inference logits and a reusable cache for the supplied token chunk."""
        if self.embedding.dtype != 'float64':
            raise NotImplementedError('Cached native decoding requires float64')
        versions = self._parameter_versions()
        if cache is not None:
            if not isinstance(cache, _DecoderCache) or cache._model() is not self:
                raise ValueError('Expected a cache from this native decoder instance')
            if cache._versions != versions:
                raise ValueError('Decoder parameters changed since the cache was created')
            if cache._kernel is not kernel:
                raise ValueError('Decoder cache requires the same execution kernel')
        past = 0 if cache is None else cache.length
        batch, length, flat = self._prepare_tokens(tokens, cache_length=past)
        if cache is not None and cache.batch_size != batch:
            raise ValueError('Decoder cache batch size differs from the new token chunk')
        config = self._config
        elements = (2 * len(self._blocks) * batch * (past + length)
                    * (config['width'] // config['heads']) * config.get('kv_heads', config['heads']))
        if elements > _MAX_ELEMENTS:
            raise ValueError('Decoder cache exceeds the native 100,000-element budget')
        blocks = []
        with _inference():
            values = self.embedding.take(flat).reshape(batch, length, config['width'])
            values = values + self.position[past:past + length]
            for index, name in enumerate(self._blocks):
                previous = None if cache is None else cache._blocks[index]
                values, state = getattr(self, name)._decode(values, previous, past, kernel)
                blocks.append(state)
            logits = self._project_logits(values, kernel)
        if self._parameter_versions() != versions:
            raise RuntimeError('Decoder parameters changed during cached inference')
        return logits, _DecoderCache(past + length, batch, elements, ref(self), versions, kernel, tuple(blocks))

    def state_dict(self):
        return {'format': self._checkpoint_format, 'dtype': self.embedding.dtype, 'device': 'cpu',
                'config': dict(self._config), 'parameters': self.parameter_state_dict()}

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('format') != self._checkpoint_format
                or state.get('dtype') != self.embedding.dtype or state.get('device') != 'cpu'):
            raise ValueError('Unsupported native CausalLM format, dtype or device')
        config = state.get('config')
        if (not isinstance(config, dict) or config != self._config
                or any(type(config[key]) is not type(value) for key, value in self._config.items())):
            raise ValueError('Native CausalLM configuration differs')
        self.load_parameter_state_dict(state.get('parameters'))


def _from_state(state):
    if state.get('format')=='nil-native-linear-v1':
        weights=_matrix(state['weight']); model=Linear(len(weights),len(weights[0]),dtype=state.get('dtype')); model.load_state_dict(state); return model
    if state.get('format')=='nil-native-tanh-v1': return Tanh()
    if state.get('format')=='nil-native-relu-v1': return ReLU()
    if state.get('format') in ('nil-native-causal-lm-v1', 'nil-native-causal-lm-v2'):
        config = state.get('config')
        fields = {
            'vocab_size', 'width', 'heads', 'max_length', 'layers', 'hidden_width', 'tie_weights',
        }
        if state['format'] == 'nil-native-causal-lm-v2':
            fields.add('kv_heads')
        if not isinstance(config, dict) or config.keys() != fields:
            raise ValueError('Invalid native CausalLM checkpoint configuration')
        model = CausalLM(**config, dtype=state.get('dtype'))
        model.load_state_dict(state)
        return model
    if state.get('format') == 'nil-native-layernorm-v1':
        model = LayerNorm(state.get('normalized_shape'), eps=state.get('eps'),
                          elementwise_affine=state.get('elementwise_affine'), dtype=state.get('dtype'))
        model.load_state_dict(state)
        return model
    if state.get('format') == 'nil-native-conv2d-v1':
        return Conv2d._from_state(state)
    if state.get('format') == 'nil-native-grucell-v1':
        return GRUCell._from_state(state)
    if state.get('format') == 'nil-native-lstmcell-v1':
        return LSTMCell._from_state(state)
    if state.get('format')=='nil-native-sequential-v1':
        layers=state.get('layers',[])
        if not isinstance(layers,list) or not 0<len(layers)<=16 or any(layer.get('format')=='nil-native-sequential-v1' for layer in layers): raise ValueError('Invalid native layer list')
        return Sequential(*[_from_state(layer) for layer in layers])
    raise ValueError('Unknown native model structure')


def save_tensor(tensor,path):
    if not isinstance(tensor,Tensor):raise TypeError('Expected a native Tensor')
    state={'format':'nil-native-tensor-v1','shape':list(tensor.shape),'dtype':tensor.dtype,'device':tensor.device,
           'requires_grad':tensor.requires_grad,'data':tensor.tolist()}
    return _save_json(path, state, label='Tensor')


def load_tensor(path):
    path=Path(path)
    if path.is_symlink() or path.stat().st_size>16000000:raise ValueError('Invalid tensor artifact')
    state=json.loads(path.read_text())
    if not isinstance(state,dict) or set(state)!={'format','shape','dtype','device','requires_grad','data'} or state['format']!='nil-native-tensor-v1':
        raise ValueError('Unsupported native tensor artifact')
    return Tensor(state['data'],shape=state['shape'],dtype=state['dtype'],device=state['device'],requires_grad=state['requires_grad'])

# Shallow public surface; implementations stay private and dependency-free.
from ._native_sparse import SparseCOO, SparseCSR, save_sparse, load_sparse


def build_cpu_kernel(directory):
    """Explicit local build; requires a compiler/headers, never downloads packages."""
    from ._native_cpu import build_cpu_kernel as build
    return build(directory)


def load_cpu_kernel(path):
    """Load trusted local native code only when explicitly requested."""
    from ._native_cpu import load_cpu_kernel as load
    return load(path)
