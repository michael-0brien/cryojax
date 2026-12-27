"""Triton GPU kernels written from Python and called through `jax_triton`.

Per-block kernels (`Writer`, `launch`; every gather, and the scatters unless
spreading by subproblems): a builder runs once per static configuration, at
trace time: its Python loops unroll, and each arithmetic operation on a `Value` appends
one line of Triton. `fori_loop` writes a Triton `for` loop whose carries are reassigned
names.

Spreading by subproblems (`spread_by_subproblems`;
`CRYOJAX_SCATTER_METHOD="tiled-per-point"`), in Triton's experimental Gluon, imported
only to build one: a port of cuFINUFFT's
method 2 ("SM", `spread_subprob`) from FINUFFT
(https://github.com/flatironinstitute/finufft, Apache-2.0, Copyright The Simons
Foundation, Inc.). Points folded into the grid are sorted by bin and cut into
subproblems of at most `MAX_SUBPROBLEM_SIZE` (`calc_subprob`); one program spreads a
subproblem into its bin's padded tile in shared memory, then adds the tile to the grid.
The sort is `lax.sort_key_val`, not FINUFFT's atomic ranks. See Shih et al.,
"cuFINUFFT: a load-balanced GPU library for general-purpose nonuniform FFTs",
PDSEC 2021 (arXiv:2102.08463).

Output-driven spreading (`CRYOJAX_SCATTER_METHOD="tiled-per-cell"`), on the same
subproblems: a port of cuFINUFFT's method 3 ("OD", `spread_output_driven`), Juan Ignacio
Polanco's scheme from NonuniformFFTs.jl (https://github.com/jipolanco/NonuniformFFTs.jl).
A program stages a batch of points' taps in shared memory, then adds each point's
footprint into the tile in turn, a cell per thread: no atomics in shared memory.

`CRYOJAX_SCATTER_METHOD="auto"` (`choose_spread_method`) takes output-driven when a
point's footprint, `width ** d` cells, fills a block's 256 threads, else
subproblem-driven: FINUFFT's benchmarks (cuFINUFFT PR #663) favor output-driven in 3D
from width 7. It spreads by nupts-driven when no tile fits shared memory, or when Gluon
fails to compile a probe kernel (`_probe_gluon`), once per process. Below 256 cells it
also spreads by nupts-driven when one point set's footprints (times its directions
and grids) cover the grid fewer than `_SPARSE_COVERAGE` times, binning then visiting
mostly empty bins, or when those of the call's point sets (the innermost `jax.vmap`
batching it counted, outer ones not) number fewer than `_SMALL_CELLS_PER_SM` per
multiprocessor, the sort and launches then costing more than they save.
Subproblem-driven visits a bin's points in hashed order (`_bin_points`) for models with
`hashed_order`, the gaussians: an atom's gaussians, at one position, would otherwise
share a warp and collide in its shared-memory atomics (up to 2x slower than in hashed
order; output-driven is unaffected). NUFFT points keep their order: hashed, their
tangent spread ran 1.9x slower.
"""

import contextlib
import contextvars
import ctypes
import itertools
import linecache
import math
import os
import warnings
from functools import cache

import jax
import jax.experimental.pallas as pl
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap
from jax.extend import core as jax_core

from .._internal import get_varying_axes, vary


try:
    import jax_triton as jt
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # the optional `triton` extra, Linux only
    jt = triton = tl = libdevice = None


_counter = itertools.count()
# Without FMA contraction: a direction's tangent is then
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
        # Relaxed: the sum is read only after the kernel ends
        self.emit(
            f"tl.atomic_add({param} + {source(offset)}, {source(value)}"
            f"{self._masked()}, sem='relaxed')"
        )

    def load_scalar(self, param, index=0) -> Value:
        return self.let(f"tl.load({param} + {index})")

    def cast(self, x, dtype) -> Value:
        return self.let(f"{source(x)}.to({_TL_DTYPES[np.dtype(dtype).name]})")

    def apply(self, fn, args, dtype):
        """`fn` (elementwise `jnp` math) on the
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
            # libdevice, not Triton's fast approximations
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
        """`integer_pow` by squaring and multiplying."""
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

    @classmethod
    def expressions(cls):
        """A writer for `apply` alone: its `lines`, at depth 0, are spliced into a
        kernel written elsewhere."""
        w = cls.__new__(cls)
        w.lines, w.depth, w.count, w.block_size = [], 0, 0, 1
        return w

    def compile(self):
        """The `triton.jit` function."""
        name = f"{self.name}_{next(_counter)}"
        text = "\n".join([f"def {name}({', '.join(self.params)}):", *self.lines]) + "\n"
        return _compile(name, text, triton.jit, {"tl": tl, "libdevice": libdevice})


def _compile(name, text, jit, namespace):
    """`jit` of the function `name` defined by `text`, its source registered so Triton
    can read it."""
    filename = f"<cryojax-triton-{name}>"
    linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
    exec(compile(text, filename, "exec"), namespace)
    return jit(namespace[name])


def launch(
    build,
    operands,
    out_shapes,
    accumulate,
    grid_size,
    dtype,
    name,
    levels=(),
    num_warps=None,
    select=None,
):
    """Run the kernel `build(batch)` on `grid_size` programs: `out_shapes` plain outputs,
    or with `accumulate` one zeros buffer it atomically adds into. Under `jax.vmap`, one
    launch with grid axis 1 over the batch; `levels`
    are the enclosing vmaps, outermost first, as `(size, batched per operand)`;
    `num_warps` per program, else Triton's default. `select(batch_size)`, if given,
    replaces `(build, grid_size, name, num_warps)` once the batch size is known."""
    sizes = tuple(size for size, _ in levels)
    if select is not None:
        build, grid_size, name, num_warps = select(math.prod(sizes))
    warps = {} if num_warps is None else {"num_warps": num_warps}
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
            (shape,) = shapes
            return [_add_into_zeros(operands, shape, dtype, kernel, grid, name, **warps)]
        out_type = [jax.ShapeDtypeStruct(shape, dtype) for shape in shapes]
        outs = jt.triton_call(
            *operands,
            kernel=kernel,
            out_type=out_type,
            grid=grid,
            name=name,
            **warps,
            **_OPTIONS,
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
            num_warps,
            select,
        )
        return out, [True] * len(out)

    return fn(*operands)


def _add_into_zeros(operands, shape, dtype, kernel, grid, name, **params):
    """The zeros buffer `shape` after `kernel` adds into it, its last argument."""
    return _add_launches_into_zeros(
        [(operands, kernel, grid, name, params)], shape, dtype
    )


def _add_launches_into_zeros(launches, shape, dtype):
    """The zeros buffer `shape` after each of `launches`, `(operands, kernel, grid,
    name, params)`, adds into it, its last argument. The buffer's ref stays inside
    `run_state`: no effect reaches the enclosing custom derivative rules, which have no
    state discharge."""

    def add_into(buffer):
        for operands, kernel, grid, name, params in launches:
            jt.triton_call(
                *operands,
                buffer,
                kernel=kernel,
                out_type=(),
                grid=grid,
                name=name,
                **params,
                **_OPTIONS,
            )

    operands = [x for launch in launches for x in launch[0]]
    (out,) = _vary_like(operands, [pl.run_state(add_into)(jnp.zeros(shape, dtype))])
    return out


def _vary_like(operands, outs):
    """Under `shard_map`, outputs vary over every mesh axis an operand varies over: the
    kernel call declares none."""
    axes = frozenset().union(*(get_varying_axes(x) for x in operands))
    return [vary(out, axes) for out in outs]


def _batch_strides(sizes, batched, inner):
    """Per-level element strides of an operand holding an axis for each `batched` level,
    outermost first, before `inner` elements; 0 for a level it is not batched in."""
    strides, stride = [], inner
    for size, is_batched in zip(reversed(sizes), reversed(batched)):
        strides.append(stride if is_batched else 0)
        stride *= size if is_batched else 1
    return tuple(strides[::-1])


#
# Spreading by subproblems
#
# cuFINUFFT's methods 2 and 3
SUBPROBLEM_METHODS = ("subproblem-driven", "output-driven")
# cuFINUFFT's methods 1-3 by `CRYOJAX_SCATTER_METHOD`'s names
FINUFFT_METHODS = {
    "per-point": "nupts-driven",
    "tiled-per-point": "subproblem-driven",
    "tiled-per-cell": "output-driven",
}
# FINUFFT's default `gpu_maxsubprobsize`
MAX_SUBPROBLEM_SIZE = 1024
_SUBPROBLEM_WARPS = 4
# Method 3's bin edge by dimension, and points staged per batch
# (`cufinufft_setup_binsize`)
_OUTPUT_DRIVEN_BIN = {1: 256, 2: 16, 3: 6}
_OUTPUT_DRIVEN_POINTS = 32
# Chunks of a point's cells per pass: all gathered, then all scattered
_OUTPUT_DRIVEN_GROUP = 4


# A block's threads: method 3 when one point's footprint fills them
_OUTPUT_DRIVEN_CELLS = 256
# Under "auto", nupts-driven while the footprints cover the grid fewer than this many
# times: binning then visits mostly empty bins (measured on an RTX PRO 5000, 2D and
# 3D, gaussian and NUFFT spreading, with and without tangents)
_SPARSE_COVERAGE = 3
# Under "auto", nupts-driven below this many cells per multiprocessor: binning's sort
# and launches cost more than the atomics they save (measured on an RTX PRO 5000,
# molecules in input order, gaussian and NUFFT spreading; points in random order
# cross over lower, near 45 000)
_SMALL_CELLS_PER_SM = 200_000
_TESTED = "Tested: triton 3.8–3.10 (pip install 'triton>=3.8,<3.11')"
# The point sets of the innermost `jax.vmap` batching a call, which share its launches
# (a `custom_vmap` rule runs under the parent trace: outer vmaps never reach it)
_POINT_SETS = contextvars.ContextVar("point_sets", default=1)


@contextlib.contextmanager
def counting_point_sets(n):
    """While tracing a `jax.vmap` over `n` point sets: `choose_spread_method` counts
    them in the small-work clause."""
    token = _POINT_SETS.set(_POINT_SETS.get() * n)
    try:
        yield
    finally:
        _POINT_SETS.reset(token)


def choose_spread_method(setting, fine_shape, width, dtype, cells=None):
    """The method of `SUBPROBLEM_METHODS` to spread by for `CRYOJAX_SCATTER_METHOD`
    `setting` (a name of `FINUFFT_METHODS`, or "auto"), or `None` for nupts-driven.
    `"auto"`: output-driven when a point's footprint `width ** d` fills a block, else
    subproblem-driven, or nupts-driven when one point set's footprints, `cells`
    (points times `width ** d` times directions and grids), cover the grid fewer than
    `_SPARSE_COVERAGE` times, or `cells` times the point sets of the innermost
    `jax.vmap` (`counting_point_sets`) number fewer than `_SMALL_CELLS_PER_SM` per
    multiprocessor; nupts-driven
    when its tile does not fit shared memory or Gluon fails to compile, there with a
    warning once."""
    method = FINUFFT_METHODS.get(setting, setting)
    if method == "nupts-driven":
        return None
    ndim, auto = len(fine_shape), method == "auto"
    if auto:
        if width**ndim >= _OUTPUT_DRIVEN_CELLS:
            method = "output-driven"
        elif cells is not None and (
            cells < _SPARSE_COVERAGE * math.prod(fine_shape)
            or cells * _POINT_SETS.get() < _SMALL_CELLS_PER_SM * multiprocessor_count()
        ):
            return None
        else:
            method = "subproblem-driven"
    itemsize = np.dtype(dtype).itemsize
    if _bin_shape(fine_shape, width, itemsize, method) is None:
        if auto:
            return None
        need = _shared_memory(1, ndim, width, itemsize, method)
        raise ValueError(
            f"{_setting(setting)} cannot spread a {ndim}D kernel of width {width}: its"
            f" tile needs {need // 1024} KB of shared memory, and this GPU has"
            f" {_shared_memory_limit() // 1024} KB per block.\n"
            '  To spread it by "per-point" instead: unset CRYOJAX_SCATTER_METHOD'
        )
    error = _probe_gluon()
    if error is None:
        return method
    if not auto:
        raise RuntimeError(
            f"{_setting(setting)}: Triton {triton.__version__} could not build cryoJAX's"
            " Gluon kernels (error above).\n"
            f"  {_TESTED}\n"
            '  To fall back to "per-point" instead: unset CRYOJAX_SCATTER_METHOD'
        ) from error
    _warn_gluon_failed()
    return None


def _setting(setting):
    """`CRYOJAX_SCATTER_METHOD` as typed, by number with its name."""
    value = os.environ.get("CRYOJAX_SCATTER_METHOD", "")
    if value.isdigit():
        return f'CRYOJAX_SCATTER_METHOD={value} ("{setting}")'
    return f'CRYOJAX_SCATTER_METHOD="{setting}"'


@cache
def _warn_gluon_failed():
    # the first error raised, past JAX's and Triton's wrappers
    error = _probe_gluon()
    while (error.__cause__ or error.__context__) is not None:
        error = error.__cause__ or error.__context__
    message = str(error).strip().splitlines()
    warnings.warn(
        f'Spreading by "per-point": Triton {triton.__version__} could not build'
        " cryoJAX's Gluon kernels.\n"
        f"  Error: {type(error).__name__}: {message[0] if message else ''}\n"
        f"  {_TESTED}\n"
        '  Full traceback: set CRYOJAX_SCATTER_METHOD="tiled-per-point"',
        UserWarning,
        stacklevel=2,
    )


class _ProbeModel:
    """A scatter whose kernels use every Gluon name the real ones do."""

    name = "gluon_probe"
    params = ("c",)
    hashed_order = False

    def write(self, axes, dtype, outer_rows):
        lines = [
            "cv = gl.load(c + (b * R + r) * M + j, mask=m, other=0.0)",
            "kx = tl.abs(tl.erf(libdevice.exp(cv[:, None] + zc[None, :])))",
        ]
        for a in axes[1:]:
            if outer_rows:
                lines += [f"k{a} = kx", f"dk{a} = kx"]
            else:
                lines += [f"{k}{a}_{t} = cv" for t in range(2) for k in ("k", "dk")]
        return [], lines, [("kx", None), ("kx", axes[-1])]


@cache
def _probe_gluon():
    """The exception from compiling, not running, a 2D scatter by each Gluon method;
    `None` if both compile."""
    u = jax.ShapeDtypeStruct((1, 4, 2), jnp.float32)
    c = jax.ShapeDtypeStruct((1, 1, 4), jnp.float32)
    try:
        for method in SUBPROBLEM_METHODS:
            fn = jax.jit(
                lambda u, c: spread_by_subproblems(
                    u, [c], (8, 8), 2, _ProbeModel(), 1, 1, method
                )
            )
            fn.lower(u, c)
    except Exception as error:
        return error
    return None


def spread_by_subproblems(
    u, operands, fine_shape, width, model, num_grids, num_directions, method
):
    """Spread the `B` point sets `u` `(B, M, d)`, grid units as `(x, y[, z])`, into
    `(B, D * R, *fine_shape)`: grid `d * R + r` as `model` writes it from `operands`,
    each leading with `B`, by `method` of `SUBPROBLEM_METHODS`. A point's taps start
    at `ceil(u - width / 2)`. Under `jax.vmap`, the batch joins the point sets."""
    segments = ((u.shape[1], width, model, method),)
    return spread_segments_by_subproblems(
        u, operands, fine_shape, segments, num_grids, num_directions
    )


def spread_segments_by_subproblems(
    u, operands, fine_shape, segments, num_grids, num_directions
):
    """`spread_by_subproblems` of consecutive runs of points, `segments` of
    `(count, width, model, method)`, into one sum: one sort of the points into bins,
    one zeros buffer, a launch per segment."""

    def run(u, *operands):
        return _spread_by_subproblems(
            u, operands, fine_shape, segments, num_grids, num_directions
        )

    fn = custom_vmap(run)

    @fn.def_vmap
    def _rule(axis_size, in_batched, u, *operands):
        def join(x, batched):
            x = x if batched else jnp.broadcast_to(x, (axis_size, *x.shape))
            return x.reshape(axis_size * x.shape[1], *x.shape[2:])

        batch = u.shape[1] if in_batched[0] else u.shape[0]
        u, *operands = (join(x, b) for x, b in zip((u, *operands), in_batched))
        out = spread_segments_by_subproblems(
            u, operands, fine_shape, segments, num_grids, num_directions
        )
        return out.reshape(axis_size, batch, *out.shape[1:]), True

    return fn(u, *operands)


def _spread_by_subproblems(u, operands, fine_shape, segments, num_grids, num_directions):
    (batch, num_points, _), dtype = u.shape, u.dtype
    num_out = num_directions * num_grids
    segments = tuple(s for s in segments if s[0] > 0)
    if batch * num_points * num_out == 0 or not segments:
        return jnp.zeros((batch, num_out, *fine_shape), dtype)
    itemsize = np.dtype(dtype).itemsize
    plans = []
    for count, width, model, method in segments:
        bins = _bin_shape(fine_shape, width, itemsize, method)
        num_bins = tuple(-(-n // b) for n, b in zip(fine_shape, bins))
        hashed = method == "subproblem-driven" and model.hashed_order
        plans.append((count, bins, num_bins, hashed))
    sizes = jnp.asarray(fine_shape[::-1], dtype)
    folded = u - sizes * jnp.floor(u / sizes)
    folded = jnp.where(folded >= sizes, folded - sizes, folded)
    perm, *subproblems = jax.vmap(lambda f: _bin_points(f, plans))(folded)
    shared = [jnp.swapaxes(folded, 1, 2), *(x.astype(dtype) for x in operands), perm]
    launches = []
    for (_, width, model, method), (_, bins, num_bins, _), sub in zip(
        segments, plans, subproblems
    ):
        warps = _num_warps(width, len(fine_shape), method)
        kernel = _subproblem_kernel(
            fine_shape, width, bins, num_bins, np.dtype(dtype).name, model, method, warps
        )
        num_subproblems = sub[0].shape[1]
        launches.append(
            (
                [*shared, *sub],
                kernel,
                (num_subproblems * num_out, batch),
                _kernel_name(model, method),
                dict(
                    num_warps=warps,
                    M=num_points,
                    R=num_grids,
                    D=num_directions,
                    S=num_subproblems,
                ),
            )
        )
    out = _add_launches_into_zeros(
        launches, (batch, num_out, math.prod(fine_shape)), dtype
    )
    return out.reshape(batch, num_out, *fine_shape)


#
# Binning
#
def _num_warps(width, ndim, method):
    """Method 3's threads, as cuFINUFFT's `min(256, max(ns ** d, np))`: one per cell
    of a point's footprint."""
    if method == "subproblem-driven":
        return _SUBPROBLEM_WARPS
    return min(256, _pow2(max(width**ndim, _OUTPUT_DRIVEN_POINTS))) // 32


def _tile_size(bins, width, method):
    """The padded tile's cells, and the power of two allocated in Gluon: method 3's
    with a scratch cell past the tile."""
    tile = math.prod(b + 2 * ((width + 1) // 2) for b in bins)
    return tile, _pow2(tile + (method == "output-driven"))


def _bin_shape(fine_shape, width, itemsize, method):
    """FINUFFT's bins: method 2's `MAX_SUBPROBLEM_SIZE ** (1 / d)` per axis, method 3's
    `_OUTPUT_DRIVEN_BIN`, shrunk until the tile and method 3's staged batch fit shared
    memory; `None` if none fits."""
    ndim = len(fine_shape)
    if method == "subproblem-driven":
        edge = int(round(MAX_SUBPROBLEM_SIZE ** (1 / ndim)))
    else:
        edge = _OUTPUT_DRIVEN_BIN[ndim]
    for edge in range(edge, 0, -1):
        if _shared_memory(edge, ndim, width, itemsize, method) <= _shared_memory_limit():
            return (edge,) * ndim
    return None


def _shared_memory(edge, ndim, width, itemsize, method):
    """Bytes of shared memory for bins of `edge`: the tile, and method 3's staged
    batch."""
    _, alloc = _tile_size((edge,) * ndim, width, method)
    if method == "subproblem-driven":
        return alloc * itemsize
    # at most a row per axis, a tap and its derivative per outer axis, and starts
    points, row = _OUTPUT_DRIVEN_POINTS, _pow2(width)
    staged = points * (itemsize * (ndim * row + 2 * (ndim - 1) * row) + 4 * 4)
    return alloc * itemsize + staged


@cache
def multiprocessor_count():
    """Streaming multiprocessors of the smallest local GPU."""
    return min(_device_attribute(16))  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT


@cache
def _shared_memory_limit():
    """Shared memory per block on every local GPU, as FINUFFT reads it
    (`cudaDevAttrMaxSharedMemoryPerBlockOptin`)."""
    return min(_device_attribute(97))


def _device_attribute(attribute):
    """A CUDA device attribute of every local GPU."""
    cuda = ctypes.CDLL("libcuda.so.1")

    def check(status):
        if status != 0:
            raise RuntimeError(f"CUDA driver error {status} reading a device attribute")

    check(cuda.cuInit(0))
    values = []
    for device in jax.local_devices(backend="gpu"):
        handle, value = ctypes.c_int(), ctypes.c_int()
        check(cuda.cuDeviceGet(ctypes.byref(handle), device.local_hardware_id))
        check(cuda.cuDeviceGetAttribute(ctypes.byref(value), attribute, handle))
        values.append(value.value)
    return values


def _bin_points(folded, plans):
    """The points sorted by bin, then per run of `plans`, `(count, bins, num_bins,
    hashed)`: `(sub_bin, sub_start, sub_n)`, each subproblem's bin (of its run's bins),
    first sorted point and point count (0 past the run's last). The runs' bins are
    numbered one after another, so one sort serves them all. Within a bin, hashed
    runs' points come in hashed order, others' as given: a warp's points then rarely
    neighbour each other in the input (an atom's gaussians), whose shared-memory
    atomics would collide (cuFINUFFT's bin sort orders them by arrival)."""
    num_points = folded.shape[0]
    total_bins = sum(math.prod(plan[2]) for plan in plans)
    # the hash's high bits below each bin index, in one int32 key
    bits = 31 - max(1, (total_bins - 1).bit_length())
    if not any(plan[3] for plan in plans):
        bits = 0
    hashes = (jnp.arange(num_points, dtype=jnp.uint32) * jnp.uint32(2654435761)) >> (
        32 - max(bits, 1)
    )
    index, first, offset, bin_offsets = [], 0, 0, []
    for count, bins, num_bins, hashed in plans:
        run, stride = jnp.full(count, offset, jnp.int32), 1
        # bins are numbered x fastest
        for a, (b, nb) in enumerate(zip(bins[::-1], num_bins[::-1])):
            i = jnp.floor(folded[first : first + count, a]).astype(jnp.int32) // b
            run = run + jnp.clip(i, 0, nb - 1) * stride
            stride *= nb
        if bits > 0:
            low = hashes[first : first + count].astype(jnp.int32)
            run = run << bits | (low if hashed else 0)
        index.append(run)
        bin_offsets.append(offset)
        first, offset = first + count, offset + math.prod(num_bins)
    key, perm = jax.lax.sort_key_val(
        jnp.concatenate(index), jnp.arange(num_points, dtype=jnp.int32)
    )
    sorted_index = key >> bits if bits > 0 else key
    # Bin bounds by search, not a scatter-add: duplicate-index scatters are slow
    bounds = jnp.searchsorted(
        sorted_index, jnp.arange(total_bins + 1, dtype=jnp.int32), method="scan_unrolled"
    ).astype(jnp.int32)
    start, counts = bounds[:-1], jnp.diff(bounds)
    per_bin = (counts + MAX_SUBPROBLEM_SIZE - 1) // MAX_SUBPROBLEM_SIZE
    inclusive = jnp.cumsum(per_bin)
    # Each run's subproblems are consecutive: at most `num_subproblems` slots each
    slots, first_bin, last_bin, ends = [], [], [], []
    for (count, _, num_bins, _), o in zip(plans, bin_offsets):
        n = -(-count // MAX_SUBPROBLEM_SIZE) + math.prod(num_bins)
        base = inclusive[o - 1] if o > 0 else 0
        slots.append(base + jnp.arange(n, dtype=jnp.int32))
        first_bin.append(np.full(n, o, np.int32))
        last_bin.append(np.full(n, o + math.prod(num_bins) - 1, np.int32))
        ends.append(jnp.full(n, inclusive[o + math.prod(num_bins) - 1]))
    s, first_bin, last_bin, end = (
        jnp.concatenate(x) for x in (slots, first_bin, last_bin, ends)
    )
    sub_bin = jnp.minimum(
        jnp.searchsorted(inclusive, s, side="right", method="scan_unrolled"), last_bin
    ).astype(jnp.int32)
    k = s - (inclusive[sub_bin] - per_bin[sub_bin])
    sub_start = start[sub_bin] + k * MAX_SUBPROBLEM_SIZE
    sub_n = jnp.where(
        s < end,
        jnp.minimum(MAX_SUBPROBLEM_SIZE, counts[sub_bin] - k * MAX_SUBPROBLEM_SIZE),
        0,
    )
    local = (sub_bin - first_bin, sub_start.astype(jnp.int32), sub_n.astype(jnp.int32))
    out, first = [perm], 0
    for slot in slots:
        n = slot.shape[0]
        out.append(tuple(x[first : first + n] for x in local))
        first += n
    return tuple(out)


#
# Kernel
#
def _kernel_name(model, method):
    return f"{model.name}_{method.replace('-', '_')}"


def _pow2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


@cache
def _subproblem_kernel(fine_shape, width, bins, num_bins, dtype, model, method, warps):
    """The kernel over `(subproblem * D * R, B)`. `model.write(axes, dtype, outer_rows)`
    gives per-program lines, per-point lines and `terms`: pairs `(row, a)`, each adding
    the `(points, row)` `row` times the product of the outer axes' `(points,)` taps
    `k{o}_{t}`, with `dk{a}_{t}` for axis `a`'s (`a` `None`: none); with `outer_rows`,
    each outer axis' taps as one `(points, row)` `k{o}` (and `dk{a}`) instead. In scope:
    `b`, `d`, `r`, the constexprs `M`, `R`, `D`, `S`, the dtype `dt`, the x row's `xcol`
    and `zc`, and per point `j`, `m`, and per axis `u{a}` and its first tap `st{a}`.
    Method 2 adds each point's taps into the tile atomically; method 3 stages a batch's
    rows, taps and starts in shared memory, then adds one point at a time, a footprint
    cell per thread (names prefixed `f`)."""
    ndim = len(fine_shape)
    half = (width + 1) // 2
    padded = [b + 2 * half for b in bins]  # grid-axis order
    tile, tile_alloc = _tile_size(bins, width, method)
    threads = 32 * warps
    row = _pow2(width)
    chunk = min(tile_alloc, threads * 8)
    size = math.prod(fine_shape)
    axes = "xyz"[:ndim]  # x is the last grid axis
    outer = axes[1:]
    n_of = dict(zip(axes, fine_shape[::-1]))
    bin_of = dict(zip(axes, bins[::-1]))
    nb_of = dict(zip(axes, num_bins[::-1]))
    pad_of = dict(zip(axes, padded[::-1]))
    # tile strides, x fastest
    tstride = {"x": 1}
    if ndim > 1:
        tstride["y"] = pad_of["x"]
    if ndim > 2:
        tstride["z"] = pad_of["x"] * pad_of["y"]
    # Experimental: imported only when a subproblem kernel is built
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.extra import libdevice as gl_libdevice

    output_driven = method == "output-driven"
    # Method 3's batch is replicated across warps: its outer taps as rows, not per point
    setup, per_point, terms = model.write(axes, dtype, output_driven)
    # Method 2: a point per thread; method 3: a batch of points, each row across warps
    if output_driven:
        points = _OUTPUT_DRIVEN_POINTS
        point_layout = f"[1, {max(1, row // warps)}], [32, 1], [1, {warps}]"
    else:
        points = threads
        point_layout = f"[1, {row}], [32, 1], [{warps}, 1]"
    rows = list(dict.fromkeys(name for name, _ in terms))
    derivative_axes = {a for _, a in terms if a is not None}

    def value(factor, row_of=lambda name: name, broadcast="[:, None]"):
        """The terms, `factor(o, derivative)` naming outer axis `o`'s tap."""
        out = []
        for row_name, axis in terms:
            factors = " * ".join(factor(o, o == axis) for o in outer)
            out.append(
                f"{row_of(row_name)} * ({factors}){broadcast}"
                if outer
                else row_of(row_name)
            )
        return " + ".join(out)

    params = "".join(f"{p}, " for p in model.params)
    L = [
        f"def KERNEL(u, {params}perm, sub_bin, sub_start, sub_n, out, M: gl.constexpr,",
        "           R: gl.constexpr, D: gl.constexpr, S: gl.constexpr):",
        f"    L2: gl.constexpr = gl.BlockedLayout({point_layout}, [1, 0])",
        "    PL: gl.constexpr = gl.SliceLayout(1, L2)",
        "    CL: gl.constexpr = gl.SliceLayout(0, L2)",
        f"    FL: gl.constexpr = gl.BlockedLayout([{max(1, chunk // threads)}], [32],"
        f" [{warps}], [0])",
        "    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])",
    ]
    if output_driven:
        # a point's footprint, flat, x fastest: a cell per thread
        L.append(f"    FC: gl.constexpr = gl.BlockedLayout([1], [32], [{warps}], [0])")
    L += [
        "    s = gl.program_id(0) % S",
        "    q = gl.program_id(0) // S",
        "    d = q // R",
        "    r = q % R",
        "    b = gl.program_id(1).to(gl.int64)",
        "    n = gl.load(sub_n + b * S + s)",
        "    if n > 0:",
        "        dt = u.dtype.element_ty",
        "        bin_index = gl.load(sub_bin + b * S + s)",
        "        p0 = gl.load(sub_start + b * S + s)",
    ]
    rest = "bin_index"
    for a in axes:
        L.append(f"        off_{a} = ({rest} % {nb_of[a]}) * {bin_of[a]}")
        rest = f"({rest} // {nb_of[a]})"
    L += [
        f"        xcol = gl.arange(0, {row}, CL)",
        f"        xok = (xcol < {width})[None, :]",
        f"        zc = gl.zeros([{row}], dt, CL)",
        *(f"        {line}" for line in setup),
        f"        tile = gl.allocate_shared_memory(dt, [{tile_alloc}], SL)",
        f"        for q0 in gl.static_range(0, {tile_alloc}, {chunk}):",
        f"            tile.slice(q0, {chunk}).store(gl.zeros([{chunk}], dt, FL))",
    ]
    if output_driven:
        L += [
            f"        frow{q} = gl.allocate_shared_memory(dt, [{points * row}], SL)"
            for q in range(len(rows))
        ]
        for a in outer:
            for prefix in ("ftap", "fdtap")[: 1 + (a in derivative_axes)]:
                L.append(
                    f"        {prefix}_{a} = gl.allocate_shared_memory(dt,"
                    f" [{row * points}], SL)"
                )
        L += [
            "        fstart = gl.allocate_shared_memory(gl.int32,"
            f" [{_pow2(ndim) * points}], SL)",
            f"        fe = gl.arange(0, {threads}, FC)",
        ]
    L += [
        "        gl.barrier()",
        f"        for i0 in range(0, n, {points}):",
        f"            offs = i0 + gl.arange(0, {points}, PL)",
        "            m = offs < n",
        "            j = gl.load(perm + b * M + p0 + offs, mask=m, other=0)",
    ]
    for k, a in enumerate(axes):
        L += [
            f"            u{a} = gl.load(u + (b * {ndim} + {k}) * M + j, mask=m,"
            " other=0.0)",
            f"            st{a} = gl.ceil(u{a} - {width / 2!r})",
            f"            s{a} = st{a}.to(gl.int32) - off_{a} + {half}",
        ]
    L += [f"            {line}" for line in per_point]
    if output_driven:
        L += [
            f"            frow{q}.store(gl.reshape({name}, [{points * row}]))"
            for q, name in enumerate(rows)
        ]
        for a in outer:
            for prefix, tap in (("ftap", "k"), ("fdtap", "dk"))[
                : 1 + (a in derivative_axes)
            ]:
                L.append(
                    f"            {prefix}_{a}.store(gl.reshape({tap}{a},"
                    f" [{points * row}]))"
                )
        L += [
            f"            fstart.slice({k * points}, {points}).store(s{a})"
            for k, a in enumerate(axes)
        ]
        start = " + ".join(
            f"fstart.gather(fi + {k * points}, 0) * {tstride[a]}"
            for k, a in enumerate(axes)
        )
        L += [
            "            gl.barrier()",
            f"            for pt in range(0, gl.minimum(n - i0, {points})):",
            "                fi = fe * 0 + pt",
            f"                fstart_cell = {start}",
        ]
        # A point's cells, in chunks of `threads`, are disjoint: a pass gathers its
        # chunks, then scatters them, behind one barrier
        cells = width**ndim
        chunks = math.ceil(cells / threads)
        passes = math.ceil(chunks / _OUTPUT_DRIVEN_GROUP)
        group = math.ceil(chunks / passes)
        L.append(f"                for c0 in range(0, {cells}, {threads * group}):")
        for g in range(group):
            L.append(f"                    fcq{g} = fe + (c0 + {g * threads})")
            for k, a in enumerate(axes):
                L.append(f"                    fc{a} = (fcq{g} // {width**k}) % {width}")
            offset = " + ".join(f"fc{a} * {tstride[a]}" for a in axes)
            L.append(
                f"                    fidx{g} = gl.where(fcq{g} < {cells},"
                f" fstart_cell + {offset}, {tile})"
            )
            for a in outer:
                for prefix, tap in (("fk", "ftap"), ("fdk", "fdtap"))[
                    : 1 + (a in derivative_axes)
                ]:
                    L.append(
                        f"                    {prefix}_{a} = {tap}_{a}.gather(fi * {row}"
                        f" + fc{a}, 0)"
                    )
            L += [
                f"                    fr{q} = frow{q}.gather(fi * {row} + fcx, 0)"
                for q in range(len(rows))
            ]
            cell_value = value(
                lambda o, derivative: f"{'fdk' if derivative else 'fk'}_{o}",
                row_of=lambda name: f"fr{rows.index(name)}",
                broadcast="",
            )
            L += [
                f"                    fv{g} = gl.where(fcq{g} < {cells}, {cell_value},"
                " 0.0)",
                f"                    fv{g} = fv{g} + tile.gather(fidx{g}, 0)",
            ]
        L += [
            f"                    tile.scatter(fv{g}, fidx{g}, 0)" for g in range(group)
        ]
        L += [
            "                gl.barrier()",
        ]
    else:
        base = " + ".join(f"s{a} * {tstride[a]}" for a in axes)
        L += [
            f"            base = gl.reshape(({base})[:, None] + xcol[None, :],"
            f" [{points * row}])",
            f"            mm = gl.reshape(m[:, None] & xok, [{points * row}])",
        ]
        for taps in itertools.product(range(width), repeat=len(outer)):
            tap_of = dict(zip(outer, taps))
            shift = sum(t * tstride[a] for a, t in tap_of.items())
            terms_value = value(
                lambda o, derivative: f"{'dk' if derivative else 'k'}{o}_{tap_of[o]}"
            )
            L.append(
                "            tile.atomic_scatter_add(gl.reshape("
                f"{terms_value}, [{points * row}]),"
                f" base + {shift}, axis=0, mask=mm)"
            )
    L += ["        gl.barrier()", f"        fq = gl.arange(0, {chunk}, FL)"]
    L.append(f"        for q0 in gl.static_range(0, {tile_alloc}, {chunk}):")
    L.append("            qq = fq + q0")
    rest = "qq"
    for a in axes:
        L.append(f"            g{a} = {rest} % {pad_of[a]} + off_{a} - {half}")
        rest = f"({rest} // {pad_of[a]})"
        L.append(f"            g{a} = g{a} % {n_of[a]}")
        L.append(f"            g{a} = gl.where(g{a} < 0, g{a} + {n_of[a]}, g{a})")
    flat = "gx"
    if ndim > 1:
        flat = f"gy * {n_of['x']} + gx"
    if ndim > 2:
        flat = f"(gz * {n_of['y']} + gy) * {n_of['x']} + gx"
    L += [
        "            v = tile.slice(q0, " + str(chunk) + ").load(FL)",
        f"            ok = (qq < {tile}) & (v != 0)",
        f"            gl.atomic_add(out + (b * D * R + q) * {size} + {flat}, v,"
        " mask=ok, sem='relaxed')",
    ]
    name = f"{_kernel_name(model, method)}_{next(_counter)}"
    text = "\n".join(L).replace("def KERNEL", f"def {name}") + "\n"
    # `Writer.apply`'s `tl.` and `libdevice.` names, as Gluon's
    namespace = {"gl": gl, "tl": gl, "libdevice": gl_libdevice}
    return _compile(name, text, gluon.jit, namespace)
