"""Optional Torch host for bounded FP32, FP16 and BF16 projections."""
from contextlib import contextmanager
from types import MappingProxyType

from .interventions import Intervention, audit_intervention, model_identity, tensor_digest
from .wsp_artifact import TensorArtifact, digest, PROJECTION_LIMIT
from .wsp_values import Limits
from .wsp_representation import capture


class ProjectionHost:
    """Exclusive, stateless model with one tensor input. Each selected Linear must run once."""

    def __init__(self, model, sites, *, runtime_id, declared_stateless, storage='f32'):
        import torch
        if (declared_stateless is not True or not isinstance(runtime_id, str) or not runtime_id
                or not isinstance(sites, dict) or not sites):
            raise ValueError('explicit stateless model, runtime ID and site mapping required')
        self.model = model
        self.runtime_id = runtime_id
        dtypes = {'f32': torch.float32, 'bf16': torch.bfloat16, 'f16': torch.float16}
        if storage not in dtypes:
            raise ValueError('unsupported projection storage')
        self.dtype = dtypes[storage]
        self.limits = Limits(max_elements=PROJECTION_LIMIT, max_operations=2_000_000_000)
        if any(not isinstance(path, str) or not path for path in sites.values()):
            raise ValueError('expected nonempty module path')
        if len(set(sites.values())) != len(sites):
            raise ValueError('duplicate projection site')
        self.sites = MappingProxyType(dict(sites))
        self.identity = model_identity(model, runtime_id)['sha256']
        arrays = {}
        count = 0
        for name, path in self.sites.items():
            module = model.get_submodule(path)
            if type(module) is not torch.nn.Linear or module.weight.dtype != self.dtype:
                raise ValueError(f'plain nn.Linear with matching storage required ({storage}, default FP32)')
            count += module.weight.numel()
            if count > self.limits.max_elements:
                raise ValueError('projection bank exceeds snapshot budget')
            arrays[name] = module.weight.detach().to(device='cpu', dtype=torch.float32, copy=True).numpy()
        self._check_aliases()
        binding = digest(dict(model=self.identity, sites=sites, torch=str(torch.__version__)))
        graph = dict(kind='opaque', label='twig.linear.out_in:' + binding)
        if storage == 'f32' and count <= 1_000_000:
            self.parent = TensorArtifact.from_arrays(arrays, graph=graph)
        else:
            self.parent = TensorArtifact.packed_arrays(arrays, graph=graph, storage=storage)

    def _check_aliases(self):
        tensors = list(self.model.named_parameters(remove_duplicate=False))
        tensors.extend(self.model.named_buffers(remove_duplicate=False))
        for path in self.sites.values():
            weight = self.model.get_submodule(path).weight
            aliases = [name for name, value in tensors if value.device == weight.device
                       and value.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()]
            if aliases != [path + '.weight']:
                raise ValueError('tied or aliased projection storage is unsupported')

    def _check(self):
        self._check_aliases()
        if model_identity(self.model, self.runtime_id)['sha256'] != self.identity:
            raise ValueError('stale model state or configuration')

    @contextmanager
    def _evaluation(self):
        import torch
        self._check()
        modes = [(m, m.training) for m in self.model.modules()]
        try:
            self.model.eval()
            with torch.inference_mode():
                yield
        finally:
            for module, mode in modes:
                module.training = mode
            self._check()

    def capture(self, tensor, inputs, *, position):
        """Capture input/output matrices. For [batch,time,width], position is an int or 'all'."""
        import torch
        if position != 'all' and type(position) is not int:
            raise ValueError("position must be an integer or 'all'")
        context = digest(dict(input=tensor_digest(inputs), position=position))
        records = {}

        def observe(module, args, output):
            if records or len(args) != 1:
                raise ValueError('expected one positional Linear call')
            for port, data in (('input', args[0]), ('output', output)):
                if data.dtype != self.dtype or data.ndim not in (2, 3):
                    raise ValueError('expected matching precision [batch,width] or [batch,time,width]')
                if position != 'all':
                    if data.ndim != 3 or not -data.shape[1] <= position < data.shape[1]:
                        raise ValueError('token position outside the captured sequence')
                    data = data[:, position, :]
                if data.numel() > 1_000_000:
                    raise ValueError('capture exceeds element budget')
                rows = data.detach().reshape(-1, data.shape[-1]).cpu().float().numpy()
                records[port] = capture(self.parent, tensor, port, rows, layout='out_in', context=context)

        with self._evaluation():
            hook = self.model.get_submodule(self.sites[tensor]).register_forward_hook(observe)
            try:
                self.model(inputs.detach().clone())
            finally:
                hook.remove()
        if not records:
            raise ValueError('projection not reached')
        return records

    def probe(self, tensor, inputs, shift, *, output_kind='logits'):
        """Add an output vector at every position of the first call, with matched controls."""
        import torch
        self._check()
        intervention = Intervention(self.sites[tensor], 'add', value=torch.as_tensor(shift, dtype=torch.float32))
        return audit_intervention(self.model, inputs, intervention, runtime_id=self.runtime_id,
                                  declared_stateless=True, output_kind=output_kind)

    def forward(self, candidate, inputs):
        """Temporarily substitute only the snapshotted weights. No permanent installation."""
        import torch
        if candidate.graph != self.parent.graph or candidate.storage != self.parent.storage:
            raise ValueError('projection bank belongs to a different model or runtime')
        arrays = candidate.arrays()
        if set(arrays) != set(self.sites):
            raise ValueError('projection bank names differ')
        weights = {}
        for name, path in self.sites.items():
            weight = self.model.get_submodule(path).weight
            if arrays[name].shape != tuple(weight.shape):
                raise ValueError('projection bank shape differs')
            weights[path + '.weight'] = torch.from_numpy(arrays[name]).to(weight.device, dtype=weight.dtype)
        with self._evaluation():
            return torch.func.functional_call(self.model, weights, (inputs.detach().clone(),))
