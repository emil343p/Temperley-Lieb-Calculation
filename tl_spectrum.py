"""Complete half-chain entanglement spectra of the SO(6) and SU(2) BH states."""

import argparse
import csv
import json
import math
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numba
import numpy as np
from scipy.linalg import eigvals
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from tl_diagrams import build_map, diagram_signs, link_states, reflection_basis


LOCAL_DIMENSION = {"so6": 6, "su2": 2}
DEFAULT_ORDERS = (0, 0.25, 0.5, 0.75, 1, 2, 3, 4, math.inf)
CHECKPOINT_VERSION = 1


def module_dimension(n, k):
    """Dimension of the standard TL module W_(n,k)."""
    j = (n - k) // 2
    return math.comb(n, j) - (math.comb(n, j - 1) if j else 0)


def quantum_dimension(k, delta):
    """Physical multiplicity of the TL standard module with k free lines."""
    if k == 0:
        return 1
    previous, current = 1, delta
    for _ in range(1, k):
        previous, current = current, delta * current - previous
    return current


@dataclass(frozen=True)
class SpectrumRow:
    sector: int
    parity: int
    operator_eigenvalue: float
    multiplicity: int
    quantum_dimension: int

    @property
    def degeneracy(self):
        return self.multiplicity * self.quantum_dimension


@dataclass
class Spectrum:
    model: str
    length: int
    reflection: bool
    threads: int
    rows: list[SpectrumRow]
    elapsed_seconds: float
    block_seconds: float

    @property
    def normalization(self):
        return math.fsum(
            row.degeneracy * row.operator_eigenvalue**2 for row in self.rows
        )

    def probabilities(self):
        """One normalized density-matrix eigenvalue per compressed row."""
        z = self.normalization
        return np.asarray([row.operator_eigenvalue**2 / z for row in self.rows])

    def renyi_entropies(self, orders=DEFAULT_ORDERS):
        probabilities = self.probabilities()
        positive = probabilities > 0
        p = probabilities[positive]
        degeneracies = [
            row.degeneracy for row, keep in zip(self.rows, positive) if keep
        ]
        logp = np.log(p)
        logg = np.log(np.asarray(degeneracies, dtype=float))
        weights = np.asarray(degeneracies, dtype=float) * p
        max_logp = float(np.max(logp))

        entropies = {}
        for alpha in orders:
            alpha = float(alpha)
            if math.isnan(alpha) or alpha < 0:
                raise ValueError("Renyi orders must be nonnegative")
            if alpha == 0:
                value = math.log(sum(degeneracies))
            elif alpha == 1:
                value = -math.fsum(weights * logp)
            elif math.isinf(alpha):
                value = -max_logp
            elif abs(alpha - 1) < 1e-3:
                # Avoid cancellation in the limit alpha -> 1.
                change = math.fsum(weights * np.expm1((alpha - 1) * logp))
                value = math.log1p(change) / (1 - alpha)
            else:
                # Shift by the largest probability before multiplying by alpha.
                with np.errstate(over="ignore"):
                    shifted_moment = logsumexp(logg + alpha * (logp - max_logp))
                value = float(
                    (alpha / (1 - alpha)) * max_logp + shifted_moment / (1 - alpha)
                )
            entropies[alpha] = value
        return entropies


def block_eigenvalues(n, k, parity, patterns, signs, bases, delta):
    """Eigenvalues of I + BA, omitting the analytically restored unit levels."""
    w = len(bases[n])
    ranks = range(k, n, 2)
    c = sum(len(bases[r]) for r in ranks)
    if c == 0:
        return np.empty(0)
    if c > w:
        raise ArithmeticError("Unexpected compressed dimension larger than W_(n,k)")

    # A and B have dimensions (w,c) and (c,w). Store their transposes
    # so the parallel diagram kernels write contiguous input rows.
    at = np.zeros((c, w))
    bt = np.zeros((w, c))
    cursor = 0
    for r in ranks:
        width = len(bases[r])
        if width == 0:
            continue
        cols = slice(cursor, cursor + width)
        morphisms = patterns[n][r]
        left_signs, right_signs = signs[r]
        build_map(
            at[cols], morphisms, left_signs, patterns[r][k], bases[r],
            bases[n], n, r, k, parity, False, delta,
        )
        build_map(
            bt[:, cols], morphisms, right_signs, patterns[n][k], bases[n],
            bases[r], r, n, k, parity, True, delta,
        )
        cursor += width

    # at @ bt is (BA)^T. The transpose has the same eigenvalues.
    compressed = at @ bt
    del at, bt
    compressed.flat[::c + 1] += 1
    # Link-state coordinates are nonorthogonal, so use the general
    # eigensolver even though the physical folded operator is Hermitian.
    values = eigvals(np.asfortranarray(compressed), overwrite_a=True, check_finite=False)
    scale = max(1.0, float(np.max(np.abs(values.real))))
    if not np.all(np.isfinite(values)) or np.max(np.abs(values.imag)) > 1e-8 * scale:
        raise ArithmeticError("The compressed block did not yield a real finite spectrum")
    values = np.sort(values.real)
    if delta == 6 and np.any(values <= 0):
        raise ArithmeticError("The SO(6) folded operator must be positive")
    return values


def read_checkpoint(path, metadata):
    """Load a completed block, rejecting a mismatched or invalid checkpoint."""
    try:
        with np.load(path, allow_pickle=False) as data:
            saved = json.loads(data["metadata"].item())
            values = data["values"]
            seconds = float(data["seconds"].item())
        if saved != metadata or values.shape != (metadata["compressed_dimension"],):
            raise ValueError("checkpoint configuration or size differs")
        if not np.isrealobj(values) or not np.all(np.isfinite(values)):
            raise ValueError("invalid eigenvalues")
        if metadata["model"] == "so6" and np.any(values <= 0):
            raise ValueError("nonpositive SO(6) eigenvalues")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid timing")
    except (OSError, KeyError, ValueError, TypeError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"Invalid checkpoint {path}. Recompute with --force.") from error
    return values, seconds


def write_checkpoint(path, metadata, values, seconds):
    """Write a checkpoint atomically, so interrupted blocks cannot be reused."""
    # A unique temporary file also protects against concurrent writers.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(handle, metadata=json.dumps(metadata), values=values, seconds=seconds)
        except Exception:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def use_reflection(length, model, reflection=True):
    """Ordinary reflection is safe in the SU(2) gauge only for even n."""
    return reflection and (model == "so6" or length % 4 == 0)


def compute_spectrum(length, model="so6", threads=None, reflection=True,
                     checkpoint_dir=None, force=False, verbose=False):
    """Calculate all half-chain levels, including multiplicities.

    length is the total, even chain length. If checkpoint_dir is supplied,
    completed blocks are saved and reused on subsequent calls.
    """
    if model not in LOCAL_DIMENSION:
        raise ValueError("Model must be 'so6' or 'su2'")
    if length < 2 or length % 2:
        raise ValueError("The total chain length must be positive and even")
    n = length // 2
    if n >= 63:
        raise ValueError("The path encoding requires fewer than 63 half-chain sites")
    delta = LOCAL_DIMENSION[model]
    split = use_reflection(length, model, reflection)
    parities = (1, -1) if split else (0,)
    threads = numba.get_num_threads() if threads is None else int(threads)
    if not 1 <= threads <= numba.config.NUMBA_NUM_THREADS:
        raise ValueError(f"Threads must be between 1 and {numba.config.NUMBA_NUM_THREADS}")
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    patterns = {r: link_states(r) for r in range(n % 2, n + 1, 2)}
    for r, groups in patterns.items():
        if any(len(states) != module_dimension(r, k) for k, states in groups.items()):
            raise ArithmeticError("Incorrect link-state dimensions")
    signs = {r: diagram_signs(group, model) for r, group in patterns[n].items()}
    rows = []
    block_seconds = 0.0
    old_threads = numba.get_num_threads()
    numba.set_num_threads(threads)
    try:
        with threadpool_limits(limits=threads):
            for k in patterns[n]:
                for parity in parities:
                    bases = {
                        r: reflection_basis(patterns[r][k], parity)
                        for r in range(k, n + 1, 2)
                    }
                    w = len(bases[n])
                    if w == 0:
                        continue
                    c = sum(len(bases[r]) for r in range(k, n, 2))
                    metadata = {
                        "version": CHECKPOINT_VERSION, "model": model,
                        "length": length, "sector": k, "parity": parity,
                        "module_dimension": w, "compressed_dimension": c,
                    }
                    label = f"k={k}, parity={parity:+d}, module={w}, compressed={c}"
                    checkpoint = None
                    if checkpoint_dir is not None:
                        checkpoint = checkpoint_dir / f"k{k:02d}_p{parity:+d}.npz"
                    if checkpoint is not None and checkpoint.exists() and not force:
                        values, seconds = read_checkpoint(checkpoint, metadata)
                        if verbose:
                            print(f"  {label} (loaded)", flush=True)
                    else:
                        if verbose:
                            print(f"  {label}", flush=True)
                        block_start = time.perf_counter()
                        values = block_eigenvalues(n, k, parity, patterns, signs, bases, delta)
                        seconds = time.perf_counter() - block_start
                        if checkpoint is not None:
                            write_checkpoint(checkpoint, metadata, values, seconds)
                        if verbose:
                            print(f"    complete in {seconds:.2f} s", flush=True)
                    block_seconds += seconds
                    multiplicity = quantum_dimension(k, delta)
                    rows.extend(
                        SpectrumRow(k, parity, float(x), 1, multiplicity) for x in values
                    )
                    # The determinant identity gives exactly w-c additional ones.
                    if w > c:
                        rows.append(SpectrumRow(k, parity, 1.0, w - c, multiplicity))
    finally:
        numba.set_num_threads(old_threads)

    if sum(row.degeneracy for row in rows) != delta**n:
        raise ArithmeticError("Restored spectrum does not have the physical Hilbert-space dimension")
    spectrum = Spectrum(
        model, length, split, threads, rows,
        time.perf_counter() - start, block_seconds,
    )
    norm = spectrum.normalization
    if not math.isfinite(norm) or norm <= 0:
        raise ArithmeticError("The folded operator has an invalid squared norm")
    return spectrum


def atomic_text(path, write):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
        except Exception:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_spectrum(spectrum, output, orders=DEFAULT_ORDERS):
    """Write compressed spectrum and Rényi entropies, without expanding degeneracy."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    probabilities = spectrum.probabilities()

    def write_csv(handle):
        writer = csv.writer(handle)
        writer.writerow([
            "sector", "parity", "operator_eigenvalue", "multiplicity",
            "quantum_dimension", "physical_multiplicity", "density_eigenvalue",
        ])
        for row, p in zip(spectrum.rows, probabilities):
            writer.writerow([
                row.sector, row.parity, row.operator_eigenvalue, row.multiplicity,
                row.quantum_dimension, row.degeneracy, p,
            ])

    atomic_text(output / "spectrum.csv", write_csv)
    rank = sum(row.degeneracy for row, p in zip(spectrum.rows, probabilities) if p > 0)
    summary = {
        "model": spectrum.model,
        "L": spectrum.length,
        "reflection_split": spectrum.reflection,
        "threads": spectrum.threads,
        "elapsed_seconds_this_run": spectrum.elapsed_seconds,
        "accumulated_block_seconds": spectrum.block_seconds,
        "normalization": spectrum.normalization,
        "hilbert_space_dimension": sum(row.degeneracy for row in spectrum.rows),
        "rank": rank,
        "stored_rows": len(spectrum.rows),
        "maximum_probability": float(np.max(probabilities)),
        "trace": math.fsum(row.degeneracy * p for row, p in zip(spectrum.rows, probabilities)),
        "entropies": {
            format(alpha, "g"): value for alpha, value in spectrum.renyi_entropies(orders).items()
        },
    }
    atomic_text(output / "summary.json", lambda handle: json.dump(summary, handle, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=LOCAL_DIMENSION, default="so6")
    lengths = parser.add_mutually_exclusive_group(required=True)
    lengths.add_argument("--length", type=int, nargs="+", help="One or more total chain lengths")
    lengths.add_argument("--max-length", type=int, help="Every even length from 2 to this value")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--alpha", type=float, nargs="+", default=DEFAULT_ORDERS)
    parser.add_argument("--no-reflection", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute all blocks")
    args = parser.parse_args()
    if args.max_length is not None:
        if args.max_length < 2 or args.max_length % 2:
            parser.error("--max-length must be positive and even")
        lengths = range(2, args.max_length + 1, 2)
    else:
        lengths = args.length
    if any(length < 2 or length % 2 for length in lengths):
        parser.error("All lengths must be positive and even")
    if any(math.isnan(alpha) or alpha < 0 for alpha in args.alpha):
        parser.error("Renyi orders must be nonnegative")
    for length in lengths:
        split = use_reflection(length, args.model, not args.no_reflection)
        mode = "reflection" if split else "unsplit"
        output = args.output / args.model / f"L{length:03d}" / mode
        print(f"{args.model.upper()}: L={length} ({mode})", flush=True)
        spectrum = compute_spectrum(
            length, model=args.model, threads=args.threads, reflection=split,
            checkpoint_dir=output / "blocks", force=args.force, verbose=True,
        )
        summary = write_spectrum(spectrum, output, args.alpha)
        print(f"  {summary['stored_rows']} rows; {spectrum.elapsed_seconds:.2f} s", flush=True)
        for order, entropy in summary["entropies"].items():
            print(f"  S_{order} = {entropy:.12g}")
        print(f"  Results: {output}", flush=True)


if __name__ == "__main__":
    main()
