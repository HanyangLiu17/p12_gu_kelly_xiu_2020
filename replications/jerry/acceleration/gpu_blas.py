"""Optional double-precision cuBLAS matrix products. Optimization and final audit stay on the CPU."""

import ctypes as ct
import ctypes.util
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

P = ct.c_void_p
I = ct.c_int
S = ct.c_size_t
D = ct.c_double
DP = ct.POINTER(D)


def load_lib(stem):
    dirs = [
        Path(s) for s in os.environ.get("GKX_CUDA_LIB_DIRS", "").split(os.pathsep) if s
    ]
    candidates = [str(p) for d in dirs for p in sorted(d.glob(f"lib{stem}.so.12*"))]
    candidates.extend([ct.util.find_library(stem), f"lib{stem}.so.12"])
    errors = []
    for path in dict.fromkeys(c for c in candidates if c):
        try:
            return ct.CDLL(path)
        except OSError as e:
            errors.append(str(e))
    raise OSError(f"{stem}: {errors[-1] if errors else 'missing'}")


def bind(lib, name, arguments):
    f = getattr(lib, name)
    f.argtypes, f.restype = arguments, I
    return f


def check(code, operation):
    if code:
        raise RuntimeError(f"{operation} returned status {code}")


class Blas:
    def __init__(self):
        self.rt, self.blas = load_lib("cudart"), load_lib("cublas")
        self.malloc = bind(self.rt, "cudaMalloc", [ct.POINTER(P), S])
        self.free = bind(self.rt, "cudaFree", [P])
        self.copy = bind(self.rt, "cudaMemcpy", [P, P, S, I])
        self.mem_info = bind(self.rt, "cudaMemGetInfo", [ct.POINTER(S), ct.POINTER(S)])
        self.create = bind(self.blas, "cublasCreate_v2", [ct.POINTER(P)])
        self.destroy = bind(self.blas, "cublasDestroy_v2", [P])
        self.gemv = bind(
            self.blas, "cublasDgemv_v2", [P, I, I, I, DP, P, I, P, I, DP, P, I]
        )
        self.handle = P()
        check(self.create(ct.byref(self.handle)), "cublasCreate")

    def available(self):
        free, total = S(), S()
        check(self.mem_info(ct.byref(free), ct.byref(total)), "cudaMemGetInfo")
        return free.value

    def close(self):
        if self.handle:
            self.destroy(self.handle)
            self.handle = P()


class DeviceMatrix:
    """The input blocks are C order, hence cuBLAS sees their transpose in column-major order."""

    def __init__(self, blas, rows, cols, blocks):
        self.blas, self.rows, self.cols = blas, rows, cols
        self.pointers = []
        try:
            for size in (rows * cols, rows, cols):
                p = P()
                check(blas.malloc(ct.byref(p), 8 * size), "cudaMalloc")
                self.pointers.append(p)
            self.a, self.long, self.short = self.pointers
            covered = 0
            for lo, block in blocks:
                part = np.asarray(block, dtype=np.float64, order="C")
                if (
                    lo != covered
                    or part.ndim != 2
                    or part.shape[1] != cols
                    or lo + len(part) > rows
                ):
                    raise ValueError("Invalid contiguous rows for device matrix")
                check(
                    blas.copy(
                        self.a.value + 8 * lo * cols, part.ctypes.data, part.nbytes, 1
                    ),
                    "upload matrix",
                )
                covered += len(part)
            if covered != rows:
                raise ValueError("Incomplete device matrix")
        except BaseException:
            self.close()
            raise

    def product(self, vector, transpose=False):
        x = np.ascontiguousarray(vector, dtype=np.float64)
        insize, outsize = (
            (self.rows, self.cols) if transpose else (self.cols, self.rows)
        )
        if x.shape != (insize,):
            raise ValueError("Wrong input width for device matrix")
        src, dst = (self.long, self.short) if transpose else (self.short, self.long)
        out = np.empty(outsize, dtype=np.float64)
        b = self.blas
        check(b.copy(src, x.ctypes.data, x.nbytes, 1), "upload vector")
        one, zero = D(1), D(0)
        check(
            b.gemv(
                b.handle,
                0 if transpose else 1,
                self.cols,
                self.rows,
                ct.byref(one),
                self.a,
                self.cols,
                src,
                1,
                ct.byref(zero),
                dst,
                1,
            ),
            "cublasDgemv",
        )
        # The device-to-host copy also waits for the multiply and includes its latency in the pilot.
        check(b.copy(out.ctypes.data, dst, out.nbytes, 2), "download vector")
        return out

    def close(self):
        while self.pointers:
            self.blas.free(self.pointers.pop())


class QualifiedGPU:
    def __init__(self, log):
        self.log, self.blas, self.decisions = log, None, {}
        self.used, self.pilots = 0, []
        try:
            self.blas = Blas()
        except (OSError, RuntimeError, AttributeError) as exc:
            log(f"ENet CUDA unavailable; CPU BLAS selected: {exc}")

    def qualify(self, x, columns, width):
        # Each representative real-fold shape must pass both orientations. The CPU pilot
        # uses an already-resident FP64 array, including for a streaming full design.
        key = (columns is None, width)
        if key in self.decisions:
            return self.decisions[key]
        count = min(len(x), max(1024, (64 * 2**20) // (8 * width)))
        count = min(count, 131072)
        pos = np.linspace(0, len(x) - 1, count, dtype=np.intp)
        sample = x[pos] if columns is None else x[np.ix_(pos, columns)]
        a = np.asarray(sample, dtype=np.float64, order="C")
        rng = np.random.default_rng(32800)
        v, r = rng.normal(size=width), rng.normal(size=count)
        start = perf_counter()
        probe = DeviceMatrix(self.blas, count, width, [(0, a)])
        setup = perf_counter() - start
        try:
            cpu = lambda: (a @ v, a.T @ r)
            gpu = lambda: (probe.product(v), probe.product(r, True))
            ref, trial = cpu(), gpu()
            same = all(
                np.allclose(
                    got, want, rtol=2e-11, atol=2e-12 * max(1.0, np.max(np.abs(want)))
                )
                for got, want in zip(trial, ref)
            )
            cpu_times, gpu_times = [], []
            for _ in range(5):
                start = perf_counter()
                cpu()
                cpu_times.append(perf_counter() - start)
                start = perf_counter()
                gpu()
                gpu_times.append(perf_counter() - start)
            cpu_ms = 1000 * median(cpu_times)
            gpu_ms = 1000 * (median(gpu_times) + setup / 20)
            ok = bool(same and gpu_ms < 0.9 * cpu_ms)
            self.pilots.append(
                dict(
                    rows=count,
                    columns=width,
                    full=columns is None,
                    matched=bool(same),
                    cpu_ms=cpu_ms,
                    gpu_ms=gpu_ms,
                    selected=ok,
                )
            )
            self.log(
                f"ENet FP64 pilot {count}x{width} CPU={cpu_ms:.2f}ms GPU={gpu_ms:.2f}ms"
                f" matched={same} selected={'CUDA' if ok else 'CPU'}"
            )
            self.decisions[key] = ok
            return ok
        finally:
            probe.close()

    def matrix(self, x, columns, step, block):
        width = x.shape[1] if columns is None else len(columns)
        size = len(x) * width * 8
        if self.blas is None or not width or size < 8 * 2**20:
            return None
        try:
            if size + 8 * (len(x) + width) > min(
                40 * 2**30, int(0.72 * self.blas.available())
            ):
                return None
            if not self.qualify(x, columns, width):
                return None
            gpu = DeviceMatrix(
                self.blas,
                len(x),
                width,
                ((lo, block(lo)) for lo in range(0, len(x), step)),
            )
            self.used += 1
            return gpu
        except (OSError, RuntimeError, MemoryError) as exc:
            self.decisions[columns is None, width] = False
            self.log(
                f"ENet device cache unavailable for {len(x)}x{width}; using CPU: {exc}"
            )
            return None

    def close(self):
        if self.blas:
            self.blas.close()
