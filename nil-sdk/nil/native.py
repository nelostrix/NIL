"""Dependency-free float64 CPU reference tensors/autodiff; no numerical backend imports."""
import json
import math
from pathlib import Path
import random
from sys import float_info

from ._native_autodiff import jacobian, vjp
from ._native_einsum import einsum
from ._native_normalization import _normalization_config, layer_norm
from ._native_tensor import (
    Tensor, _has_tangent, _log_normalizer, _mean_values, _tracks_grad, _weighted_exp,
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
        length = query.shape[-2]
        mask = [key_index <= query_index for query_index in range(length)
                for key_index in range(length)] * math.prod(scores.shape[:-2])
    return scores.softmax(mask=mask).matmul(value, kernel=kernel)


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
    return Tensor._op_flat([_mean_values(terms)], shape, (logits,), backward, jvp=propagate)


class Linear:
    def __init__(self,inputs,outputs,*,seed=0):
        if type(inputs) is not int or type(outputs) is not int or min(inputs,outputs)<1 or inputs*outputs>_MAX_ELEMENTS: raise ValueError('Positive integer dimensions required')
        rng=random.Random(seed); scale=1/math.sqrt(inputs)
        self.weight=Tensor([[rng.uniform(-scale,scale) for _ in range(outputs)] for _ in range(inputs)],requires_grad=True)
        self.bias=Tensor([[0.0]*outputs],requires_grad=True)
    def __call__(self,x): return x@self.weight+(self.bias.reshape(self.bias.shape[1]) if x.ndim==1 else self.bias)
    def parameters(self): return [self.weight,self.bias]
    def state_dict(self): return {'format':'nil-native-linear-v1','dtype':'float64','device':'cpu','weight':self.weight.tolist(),'bias':self.bias.tolist()}
    def load_state_dict(self,state):
        if state.get('format')!='nil-native-linear-v1' or state.get('dtype')!='float64' or state.get('device')!='cpu': raise ValueError('Unsupported native model format/dtype/device')
        weights,bias=_matrix(state['weight']),_matrix(state['bias'])
        if (len(weights),len(weights[0]))!=self.weight.shape or (len(bias),len(bias[0]))!=self.bias.shape: raise ValueError('Model shape differs')
        self.weight.assign(weights); self.bias.assign(bias)


class SGD:
    def __init__(self,parameters,*,lr=.01,momentum=0,weight_decay=0):
        self.parameters=list(parameters)
        if not self.parameters or len({id(p) for p in self.parameters})!=len(self.parameters) or any(not isinstance(p,Tensor) or not p.requires_grad or not p._is_leaf() for p in self.parameters): raise ValueError('Optimizer needs unique differentiable leaf tensors')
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
    """Float64 CPU Adam with coupled L2 decay and transactional parameter updates."""
    def __init__(self, parameters, *, lr=.001, betas=(.9,.999), eps=1e-8, weight_decay=0):
        self.parameters=list(parameters)
        if not self.parameters or len({id(p) for p in self.parameters})!=len(self.parameters) or any(not isinstance(p,Tensor) or not p.requires_grad or not p._is_leaf() for p in self.parameters):
            raise ValueError('Optimizer needs unique differentiable leaf tensors')
        if not isinstance(betas,(list,tuple)) or len(betas)!=2:
            raise ValueError('Provide two Adam decay coefficients')
        if not all(type(value) in (int,float) and math.isfinite(value) for value in (lr,eps,weight_decay,*betas)) or lr<=0 or eps<=0 or weight_decay<0 or any(not 0<=beta<1 for beta in betas):
            raise ValueError('Invalid Adam configuration')
        self.lr,self.betas,self.eps,self.weight_decay=lr,tuple(betas),eps,weight_decay
        self.steps=0
        self.first=[_zeros(p.shape) for p in self.parameters]
        self.second=[_zeros(p.shape) for p in self.parameters]

    def zero_grad(self):
        for parameter in self.parameters:parameter.zero_grad()

    def step(self):
        staged=[];next_step=self.steps+1;b1,b2=self.betas
        for p,first,second in zip(self.parameters,self.first,self.second):
            if p.grad is None:raise ValueError('All optimized parameters need gradients')
            gradient=same_shape_values(p.grad,p.shape)
            previous=same_shape_values(first,p.shape);variances=same_shape_values(second,p.shape)
            moment=[];variance=[];values=[]
            for value,g,old_m,old_v in zip(p._flat,gradient,previous,variances):
                g+=self.weight_decay*value
                m=b1*old_m+(1-b1)*g;v=b2*old_v+(1-b2)*g*g
                moment.append(m);variance.append(v)
                values.append(value-self.lr*(m/(1-b1**next_step))/(math.sqrt(v/(1-b2**next_step))+self.eps))
            unpack(moment);unpack(variance);unpack(values)
            staged.append((p,nest(values,p.shape),_lists(nest(moment,p.shape)),_lists(nest(variance,p.shape))))
        for index,(p,values,first,second) in enumerate(staged):
            p.assign(values);self.first[index]=first;self.second[index]=second
        self.steps=next_step

    def state_dict(self):
        return {'format':'nil-native-adam-v1','lr':self.lr,'betas':list(self.betas),'eps':self.eps,
                'weight_decay':self.weight_decay,'steps':self.steps,'first':_lists(self.first),'second':_lists(self.second)}

    def load_state_dict(self, state):
        if not isinstance(state,dict) or state.get('format')!='nil-native-adam-v1' or any(state.get(key)!=getattr(self,key) for key in ('lr','eps','weight_decay')) or state.get('betas')!=list(self.betas) or type(state.get('steps')) is not int or state['steps']<0:
            raise ValueError('Adam state/config differs')
        buffers=[]
        for key in ('first','second'):
            values=state.get(key)
            if not isinstance(values,list) or len(values)!=len(self.parameters):raise ValueError('Adam state parameter count differs')
            matrices=[same_shape_values(value,p.shape) for value,p in zip(values,self.parameters)]
            if key=='second' and any(value<0 for matrix in matrices for value in matrix):raise ValueError('Adam variance must be nonnegative')
            buffers.append([_lists(nest(value,p.shape)) for value,p in zip(matrices,self.parameters)])
        self.first,self.second=buffers;self.steps=state['steps']


def fit(model,features,targets,*,epochs=100,lr=.01,loss='mse',optimizer='sgd'):
    if type(epochs) is not int or not 1<=epochs<=10000 or loss not in ('mse','bce_logits','cross_entropy') or optimizer not in ('sgd','adam'): raise ValueError('Choose 1–10000 epochs, mse/bce_logits/cross_entropy and sgd/adam')
    x=Tensor(features);y=targets if loss=='cross_entropy' else Tensor(targets)
    optimizer=(SGD if optimizer=='sgd' else Adam)(model.parameters(),lr=lr); history=[]
    for _ in range(epochs):
        optimizer.zero_grad(); prediction=model(x)
        if loss!='cross_entropy' and prediction.shape!=y.shape: raise ValueError('Target shape differs; broadcasting targets is disabled')
        value=cross_entropy(prediction,y) if loss=='cross_entropy' else mse(prediction,y) if loss=='mse' else binary_cross_entropy(prediction,y)
        value.backward(); optimizer.step(); history.append(value.item())
    return {'model':model,'history':history,'steps':epochs}


def save(model,path,*,optimizer=None):
    if optimizer is not None and [id(p) for p in optimizer.parameters]!=[id(p) for p in model.parameters()]:
        raise ValueError('Optimizer parameters must match the saved model in order')
    payload={'format':'nil-native-v1','model':model.state_dict(),'optimizer':optimizer.state_dict() if optimizer else None}
    text=json.dumps(payload,allow_nan=False)
    if len(text.encode())>16000000: raise ValueError('Native artifact exceeds 16 MB')
    with Path(path).open('x',encoding='utf8') as stream: stream.write(text)
    return Path(path)


def load(path):
    path=Path(path)
    if path.is_symlink() or path.stat().st_size>16000000: raise ValueError('Invalid native artifact')
    state=json.loads(path.read_text())
    if state.get('format')!='nil-native-v1': raise ValueError('Unsupported native artifact')
    model=_from_state(state['model'])
    optimizer=None
    if state.get('optimizer') is not None:
        config=state['optimizer']
        if config.get('format')=='nil-native-adam-v1':
            optimizer=Adam(model.parameters(),lr=config['lr'],betas=config['betas'],eps=config['eps'],weight_decay=config['weight_decay'])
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


class LayerNorm:
    """Native trailing-axis normalization with optional trainable affine parameters."""

    def __init__(self, normalized_shape, *, eps=1e-5, elementwise_affine=True):
        self.normalized_shape, self.eps = _normalization_config(normalized_shape, eps)
        if type(elementwise_affine) is not bool:
            raise TypeError('LayerNorm elementwise_affine must be boolean')
        self.elementwise_affine = elementwise_affine
        self.weight = self.bias = None
        if elementwise_affine:
            size = math.prod(self.normalized_shape)
            self.weight = Tensor([1.] * size, shape=self.normalized_shape, requires_grad=True)
            self.bias = Tensor([0.] * size, shape=self.normalized_shape, requires_grad=True)

    def __call__(self, values):
        return layer_norm(values, self.normalized_shape, self.weight, self.bias, eps=self.eps)

    def parameters(self):
        return [self.weight, self.bias] if self.elementwise_affine else []

    def _config(self):
        return self.normalized_shape, self.eps, self.elementwise_affine

    def state_dict(self):
        return {'format': 'nil-native-layernorm-v1', 'dtype': 'float64', 'device': 'cpu',
                'normalized_shape': list(self.normalized_shape), 'eps': self.eps,
                'elementwise_affine': self.elementwise_affine,
                'weight': self.weight.tolist() if self.elementwise_affine else None,
                'bias': self.bias.tolist() if self.elementwise_affine else None}

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('format') != 'nil-native-layernorm-v1'
                or state.get('dtype') != 'float64' or state.get('device') != 'cpu'):
            raise ValueError('Unsupported native LayerNorm format, dtype or device')
        shape, eps = _normalization_config(state.get('normalized_shape'), state.get('eps'))
        if (shape, eps, state.get('elementwise_affine')) != self._config() or type(state.get('elementwise_affine')) is not bool:
            raise ValueError('Native LayerNorm configuration differs')
        saved = state.get('weight'), state.get('bias')
        if not self.elementwise_affine:
            if saved != (None, None):
                raise ValueError('Non-affine LayerNorm cannot load affine parameters')
            return
        for value in saved:
            if unpack(value)[0] != self.normalized_shape:
                raise ValueError('Native LayerNorm parameter shape differs')
        for parameter, value in zip(self.parameters(), saved):
            parameter.assign(value)


class Sequential:
    def __init__(self,*layers):
        if not layers or len(layers)>16 or any(type(layer) not in (Linear,Tanh,ReLU,LayerNorm) for layer in layers): raise ValueError('Use 1–16 native Linear/Tanh/ReLU/LayerNorm layers')
        if sum(p.numel() for layer in layers for p in layer.parameters())>_MAX_ELEMENTS: raise ValueError('Network exceeds native parameter budget')
        self.layers=tuple(layers)
    def __call__(self,values):
        for layer in self.layers: values=layer(values)
        return values
    def parameters(self): return [parameter for layer in self.layers for parameter in layer.parameters()]
    def state_dict(self): return {'format':'nil-native-sequential-v1','layers':[layer.state_dict() for layer in self.layers]}
    def load_state_dict(self,state):
        restored=_from_state(state)
        if type(restored) is not Sequential or [type(layer) for layer in restored.layers]!=[type(layer) for layer in self.layers] or [p.shape for p in restored.parameters()]!=[p.shape for p in self.parameters()]: raise ValueError('Native network structure differs')
        if any(isinstance(layer, LayerNorm) and layer._config() != saved._config()
               for layer, saved in zip(self.layers, restored.layers)):
            raise ValueError('Native network LayerNorm configuration differs')
        for parameter,saved in zip(self.parameters(),restored.parameters()): parameter.assign(saved.data)


def _from_state(state):
    if state.get('format')=='nil-native-linear-v1':
        weights=_matrix(state['weight']); model=Linear(len(weights),len(weights[0])); model.load_state_dict(state); return model
    if state.get('format')=='nil-native-tanh-v1': return Tanh()
    if state.get('format')=='nil-native-relu-v1': return ReLU()
    if state.get('format') == 'nil-native-layernorm-v1':
        model = LayerNorm(state.get('normalized_shape'), eps=state.get('eps'),
                          elementwise_affine=state.get('elementwise_affine'))
        model.load_state_dict(state)
        return model
    if state.get('format')=='nil-native-sequential-v1':
        layers=state.get('layers',[])
        if not isinstance(layers,list) or not 0<len(layers)<=16 or any(layer.get('format')=='nil-native-sequential-v1' for layer in layers): raise ValueError('Invalid native layer list')
        return Sequential(*[_from_state(layer) for layer in layers])
    raise ValueError('Unknown native model structure')


def save_tensor(tensor,path):
    if not isinstance(tensor,Tensor):raise TypeError('Expected a native Tensor')
    state={'format':'nil-native-tensor-v1','shape':list(tensor.shape),'dtype':tensor.dtype,'device':tensor.device,
           'requires_grad':tensor.requires_grad,'data':tensor.tolist()}
    text=json.dumps(state,allow_nan=False)
    if len(text.encode())>16000000:raise ValueError('Tensor artifact exceeds 16 MB')
    with Path(path).open('x',encoding='utf8') as stream:stream.write(text)
    return Path(path)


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
