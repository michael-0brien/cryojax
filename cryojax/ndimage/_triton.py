"""Triton source written by Python kernel builders, compiled with `triton.jit` and
called through `jax_triton`.

A builder runs once per static configuration, as a Pallas kernel was traced: its Python
loops unroll, and each arithmetic operation on a `Value` appends one line of Triton.
`fori_loop` writes a Triton `for` loop whose carries are reassigned names.
"""

import itertools
import linecache
import math

import jax
import jax.experimental.pallas as pl
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap
from jax.extend import core as jax_core


try:
    import jax_triton as jt
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # Triton has wheels for Linux only; the kernels need a GPU anyway
    jt = triton = tl = libdevice = None


_counter = itertools.count()
# Without FMA contraction, as Pallas-Triton compiled: a direction's tangent is then
# bitwise the same however many directions share its launch. Explicit, as Triton 3.10
# changes the default.
_OPTIONS = {"backend_options": {"enable_fp_fusion": False}}


class Value:
    """A Triton expression held by name."""

    __slots__ = ("writer", "name")

    def __init__(self, writer, name):
        self.writer, self.name = writer, name

    def _binary(self, op, other, reverse=False):
        a, b = self.name, source(other)
        return self.writer.let(f"{b} {op} {a}" if reverse else f"{a} {op} {b}")

    def __add__(self, other):
        return self._binary("+", other)

    def __radd__(self, other):
        return self._binary("+", other, True)

    def __sub__(self, other):
        return self._binary("-", other)

    def __rsub__(self, other):
        return self._binary("-", other, True)

    def __mul__(self, other):
        return self._binary("*", other)

    def __rmul__(self, other):
        return self._binary("*", other, True)

    def __truediv__(self, other):
        return self._binary("/", other)

    def __rtruediv__(self, other):
        return self._binary("/", other, True)

    def __neg__(self):
        return self.writer.let(f"-{self.name}")

    def __mod__(self, n):
        # Triton's `%` truncates, as C; this is Python's, for a positive int `n`
        r = self.writer.let(f"{self.name} % {n}")
        return self.writer.let(f"tl.where({r.name} < 0, {r.name} + {n}, {r.name})")


def source(x) -> str:
    if isinstance(x, Value):
        return x.name
    if isinstance(x, bool):
        raise TypeError("a bool is not a Triton operand")
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return repr(x)
    raise TypeError(f"cannot write {type(x)} as Triton")


_TL_DTYPES = {
    "float32": "tl.float32",
    "float64": "tl.float64",
    "int32": "tl.int32",
    "int64": "tl.int64",
    "bool": "tl.int1",
}
_BINARY = {
    "add": "+",
    "add_any": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "ge": ">=",
    "gt": ">",
    "le": "<=",
    "lt": "<",
    "eq": "==",
    "ne": "!=",
}


def _scalar_source(x):
    x = np.asarray(x)
    if x.size != 1:
        raise NotImplementedError("only scalar constants can be written as Triton")
    return float(x) if np.issubdtype(x.dtype, np.floating) else int(x)


class Writer:
    """Writes one `@triton.jit` function. `params` name its pointer arguments in call
    order (inputs, then outputs); `block_size` points per program along grid axis 0.
    `batch` (see `launch`) adds grid axis 1 over the vmapped batch: each pointer is
    first moved to its batch element."""

    def __init__(self, name, params, block_size, num_points, batch=None):
        self.name, self.params = name, list(params)
        self.lines, self.depth, self.count = [], 1, 0
        if batch is not None:
            sizes, strides = batch
            index = self.let("tl.program_id(1).to(tl.int64)")
            per_level = []
            for size in reversed(sizes):
                per_level.append(self.let(f"{index.name} % {size}"))
                index = self.let(f"{index.name} // {size}")
            per_level = per_level[::-1]
            for param, param_strides in zip(self.params, strides):
                terms = [
                    f"{i.name} * {st}" for i, st in zip(per_level, param_strides) if st
                ]
                if terms:
                    self.emit(f"{param} = {param} + {' + '.join(terms)}")
        self.lane = self.let(
            f"tl.program_id(0) * {block_size} + tl.arange(0, {block_size})"
        )
        self.mask = (
            self.let(f"{self.lane.name} < {num_points}").name
            if num_points % block_size
            else None
        )
        self.block_size = block_size

    def emit(self, line):
        self.lines.append("    " * self.depth + line)

    def let(self, expression) -> Value:
        name = f"v{self.count}"
        self.count += 1
        self.emit(f"{name} = {expression}")
        return Value(self, name)

    def zeros(self, like_param) -> Value:
        """A `(block_size,)` zero block of the element type of pointer `like_param`."""
        return self.let(f"tl.zeros([{self.block_size}], {like_param}.dtype.element_ty)")

    def where(self, condition, a, b) -> Value:
        return self.let(f"tl.where({condition}, {source(a)}, {source(b)})")

    def ceil(self, x) -> Value:
        return self.let(f"tl.ceil({source(x)})")

    def to_int32(self, x) -> Value:
        return self.let(f"{source(x)}.to(tl.int32)")

    def _masked(self, extra=""):
        return f", mask={self.mask}{extra}" if self.mask else ""

    def load_point(self, param, row=0, num_points=None) -> Value:
        """Row `row` of a `(rows, num_points)` per-point operand, this program's lanes."""
        offset = (
            self.lane.name
            if row == 0
            else f"{source(row)} * {num_points} + {self.lane.name}"
        )
        return self.let(f"tl.load({param} + {offset}{self._masked(', other=0.0')})")

    def store_point(self, param, value, row=0, num_points=None):
        offset = (
            self.lane.name
            if row == 0
            else f"{source(row)} * {num_points} + {self.lane.name}"
        )
        self.emit(f"tl.store({param} + {offset}, {source(value)}{self._masked()})")

    def gather(self, param, offset) -> Value:
        return self.let(
            f"tl.load({param} + {source(offset)}{self._masked(', other=0.0')})"
        )

    def atomic_add(self, param, offset, value):
        self.emit(
            f"tl.atomic_add({param} + {source(offset)}, {source(value)}{self._masked()})"
        )

    def load_scalar(self, param, index=0) -> Value:
        return self.let(f"tl.load({param} + {index})")

    def cast(self, x, dtype) -> Value:
        return self.let(f"{source(x)}.to({_TL_DTYPES[np.dtype(dtype).name]})")

    def apply(self, fn, args, dtype):
        """`fn` (elementwise `jnp` math, as a Pallas kernel body would run it) on the
        `Value`s `args`: traced with JAX at `(block_size,)` arrays of `dtype`, each
        primitive written as Triton. The result has `fn`'s output structure."""
        shape = jax.ShapeDtypeStruct((self.block_size,), np.dtype(dtype))
        closed, out_shape = jax.make_jaxpr(fn, return_shape=True)(*[shape] * len(args))
        out = self._jaxpr(closed.jaxpr, closed.consts, args)
        return jax.tree.unflatten(jax.tree.structure(out_shape), out)

    def _jaxpr(self, jaxpr, consts, args):
        env = dict(zip(jaxpr.constvars, (_scalar_source(c) for c in consts)))
        env.update(zip(jaxpr.invars, args))

        def read(v):
            return _scalar_source(v.val) if isinstance(v, jax_core.Literal) else env[v]

        for eqn in jaxpr.eqns:
            ins = [read(v) for v in eqn.invars]
            outs = self._primitive(eqn, ins)
            env.update(
                zip(eqn.outvars, outs if eqn.primitive.multiple_results else [outs])
            )
        return [read(v) for v in jaxpr.outvars]

    def _primitive(self, eqn, ins):
        name, params = eqn.primitive.name, eqn.params
        if name in ("pjit", "jit", "closed_call", "core_call", "custom_jvp_call"):
            inner = params.get("jaxpr", params.get("call_jaxpr"))
            closed = inner if hasattr(inner, "consts") else None
            jaxpr = inner.jaxpr if closed is not None else inner
            return self._jaxpr(jaxpr, closed.consts if closed is not None else [], ins)
        s = [source(x) for x in ins]
        if name in _BINARY:
            return self.let(f"{s[0]} {_BINARY[name]} {s[1]}")
        if name == "neg":
            return self.let(f"-{s[0]}")
        if name in ("exp", "sqrt"):
            # As Pallas-Triton lowered them: libdevice, not Triton's fast approximations
            return self.let(f"libdevice.{name}({s[0]})")
        if name == "erf":
            return self.let(f"tl.erf({s[0]})")
        if name == "abs":
            return self.let(f"tl.abs({s[0]})")
        if name == "sign":
            dtype = _TL_DTYPES[eqn.outvars[0].aval.dtype.name]
            return self.let(f"({s[0]} > 0).to({dtype}) - ({s[0]} < 0).to({dtype})")
        if name == "integer_pow":
            return self._integer_pow(ins[0], params["y"])
        if name == "select_n":
            if len(ins) != 3:
                raise NotImplementedError("select_n with more than two cases")
            return self.let(f"tl.where({s[0]}, {s[2]}, {s[1]})")
        if name == "convert_element_type":
            return self.cast(ins[0], params["new_dtype"])
        if name in ("broadcast_in_dim", "reshape", "squeeze"):
            return ins[0]  # elementwise use only: Triton broadcasts scalars itself
        raise NotImplementedError(f"no Triton translation of the primitive {name!r}")

    def _integer_pow(self, x, y):
        """Square and multiply, as Pallas-Triton lowered `integer_pow`."""
        if y == 0:
            return self.let(f"{source(x)} * 0 + 1")
        reciprocal, y, acc = y < 0, abs(y), None
        while y > 0:
            y, odd = divmod(y, 2)
            if odd:
                acc = x if acc is None else acc * x
            if y > 0:
                x = x * x
        return 1.0 / acc if reciprocal else acc

    def fori_loop(self, lower, upper, body, init):
        """`jax.lax.fori_loop` as a Triton `for`: the carries (a pytree of `Value`s) are
        names reassigned at the end of each iteration."""
        flat, treedef = jax.tree.flatten(init)
        carries = [self.let(source(x)) for x in flat]
        index = f"t{self.count}"
        self.count += 1
        self.emit(f"for {index} in range({lower}, {upper}):")
        self.depth += 1
        start = len(self.lines)
        out = body(Value(self, index), jax.tree.unflatten(treedef, carries))
        for carry, new in zip(carries, jax.tree.leaves(out)):
            if new.name != carry.name:
                self.emit(f"{carry.name} = {new.name}")
        if len(self.lines) == start:
            self.emit("pass")
        self.depth -= 1
        return jax.tree.unflatten(treedef, carries)

    def compile(self):
        """The `triton.jit` function, its source registered so Triton can read it."""
        name = f"{self.name}_{next(_counter)}"
        text = "\n".join([f"def {name}({', '.join(self.params)}):", *self.lines]) + "\n"
        filename = f"<cryojax-triton-{name}>"
        linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
        namespace = {"tl": tl, "libdevice": libdevice}
        exec(compile(text, filename, "exec"), namespace)
        return triton.jit(namespace[name])


def launch(build, operands, out_shapes, accumulate, grid_size, dtype, name, levels=()):
    """Run the kernel `build(batch)` on `grid_size` programs: `out_shapes` plain outputs,
    or with `accumulate` one zeros buffer it atomically adds into. Under `jax.vmap`, one
    launch with grid axis 1 over the batch, as Pallas batches a `pallas_call`; `levels`
    are the enclosing vmaps, outermost first, as `(size, batched per operand)`."""
    sizes = tuple(size for size, _ in levels)
    if grid_size == 0:
        return _vary_like(
            operands, [jnp.zeros((*sizes, *shape), dtype) for shape in out_shapes]
        )

    def run(*operands):
        strides = [
            _batch_strides(
                sizes,
                [flags[k] for _, flags in levels],
                math.prod(x.shape[sum(flags[k] for _, flags in levels) :]),
            )
            for k, x in enumerate(operands)
        ]
        shapes = [(*sizes, *shape) for shape in out_shapes]
        strides += [
            _batch_strides(sizes, [True] * len(sizes), math.prod(sh)) for sh in out_shapes
        ]
        batch = (sizes, tuple(strides)) if levels else None
        kernel = build(batch)
        grid = (grid_size, math.prod(sizes)) if levels else (grid_size,)
        if accumulate:
            # The buffer's ref stays inside `run_state`: no effect reaches the enclosing
            # custom derivative rules, which have no state discharge
            def add_into(buffer):
                jt.triton_call(
                    *operands,
                    buffer,
                    kernel=kernel,
                    out_type=(),
                    grid=grid,
                    name=name,
                    **_OPTIONS,
                )

            (shape,) = shapes
            return _vary_like(operands, [pl.run_state(add_into)(jnp.zeros(shape, dtype))])
        out_type = [jax.ShapeDtypeStruct(shape, dtype) for shape in shapes]
        outs = jt.triton_call(
            *operands, kernel=kernel, out_type=out_type, grid=grid, name=name, **_OPTIONS
        )
        return _vary_like(operands, list(outs))

    fn = custom_vmap(run)

    @fn.def_vmap
    def _rule(axis_size, in_batched, *operands):
        flags = tuple(bool(b) for b in in_batched)
        out = launch(
            build,
            operands,
            out_shapes,
            accumulate,
            grid_size,
            dtype,
            name,
            ((axis_size, flags), *levels),
        )
        return out, [True] * len(out)

    return fn(*operands)


def _vary_like(operands, outs):
    """Under `shard_map`, outputs vary over every mesh axis an operand varies over: the
    kernel call declares none."""
    axes = frozenset().union(*(jax.typeof(x).manual_axis_type.varying for x in operands))
    if not axes:
        return outs
    return [jax.lax.pcast(out, tuple(sorted(axes)), to="varying") for out in outs]


def _batch_strides(sizes, batched, inner):
    """Per-level element strides of an operand holding an axis for each `batched` level,
    outermost first, before `inner` elements; 0 for a level it is not batched in."""
    strides, stride = [], inner
    for size, is_batched in zip(reversed(sizes), reversed(batched)):
        strides.append(stride if is_batched else 0)
        stride *= size if is_batched else 1
    return tuple(strides[::-1])
