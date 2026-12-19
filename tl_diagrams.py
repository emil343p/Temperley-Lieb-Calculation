"""Calculations around the Link states and the rectangular diagram maps for Temperley-Lieb modules."""

from dataclasses import dataclass
import numpy as np
from numba import njit, prange


@dataclass
class LinkStates:
    partners: np.ndarray  # -1 for a free line, otherwise its paired site
    free: np.ndarray
    codes: np.ndarray     # bit encoding of the corresponding ballot paths

    def __len__(self):
        return len(self.codes)


@dataclass
class ReflectionBasis:
    """Reflection orbits and the projection onto their parity eigenstates."""

    orbits: np.ndarray
    rows_by_code: np.ndarray    # output row, or -1 if absent
    coefficients: np.ndarray    # coefficient of the link state in that row

    def __len__(self):
        return len(self.orbits)


def link_states(n):
    """Enumerate all ballot paths of length n, grouped by final height k."""
    groups = {}
    partners = [-1] * n
    stack = []

    def visit(site, code):
        if site == n:
            group = groups.setdefault(len(stack), [])
            group.append((partners.copy(), stack.copy(), code))
            return

        # An up step starts an arc or leaves a propagating strand.
        stack.append(site)
        visit(site + 1, code | (1 << site))
        stack.pop()

        # A down step closes the most recent unpaired up step.
        if stack:
            first = stack.pop()
            partners[first] = site
            partners[site] = first
            visit(site + 1, code)
            partners[first] = partners[site] = -1
            stack.append(first)

    visit(0, 0)
    return {
        k: LinkStates(
            np.asarray([p for p, _, _ in group], dtype=np.int16),
            np.asarray([f for _, f, _ in group], dtype=np.int16),
            np.asarray([c for _, _, c in group], dtype=np.int64),
        )
        for k, group in sorted(groups.items())
    }


def reflection_basis(states, parity):
    """Use parity +1, -1, or 0 (the original, unsplit link-state basis)."""
    n = states.partners.shape[1]
    rows = np.full(1 << n, -1, dtype=np.int32)
    coefficients = np.zeros(1 << n)

    if parity == 0:
        orbits = np.full((len(states), 2), -1, dtype=np.int32)
        orbits[:, 0] = np.arange(len(states))
        rows[states.codes] = orbits[:, 0]
        coefficients[states.codes] = 1.0
        return ReflectionBasis(orbits, rows, coefficients)

    location = {int(code): i for i, code in enumerate(states.codes)}
    orbits = []
    inv_sqrt2 = 1 / np.sqrt(2.0)
    for i, partners in enumerate(states.partners):
        mirror_code = 0
        for a, b in enumerate(partners):
            if b == -1:
                mirror_code |= 1 << (n - 1 - a)
            elif b > a:
                mirror_code |= 1 << (n - 1 - int(b))

        j = location[mirror_code]
        if j < i:
            continue
        row = len(orbits)
        if i == j:
            if parity == 1:
                orbits.append((i, -1))
                rows[states.codes[i]] = row
                coefficients[states.codes[i]] = 1.0
        else:
            orbits.append((i, j))
            rows[states.codes[i]] = rows[states.codes[j]] = row
            coefficients[states.codes[i]] = inv_sqrt2
            coefficients[states.codes[j]] = parity * inv_sqrt2
    return ReflectionBasis(np.asarray(orbits, dtype=np.int32).reshape(-1, 2), rows, coefficients)


def diagram_signs(states, model):
    """Signs of the two half diagrams in the folded Schmidt operator.

    For SO(6) every diagram has weight 1. For SU(2), (-1)^(sum of zero-based singlet left endpoints).
    The sign factorizes between the halves.
    """
    if model == "so6":
        return np.ones(len(states)), np.ones(len(states))
    else:
        n = states.partners.shape[1]
        sites = np.arange(n)
        p = states.partners
        up = (p < 0) | (p > sites)
        closing = (p >= 0) & (p < sites)
        left = (-1.0) ** np.count_nonzero(up & (sites % 2 == 1), axis=1)
        right = (-1.0) ** np.count_nonzero(closing & (sites % 2 == 0), axis=1)
        left *= (-1) ** (n * (n - 1) // 2)
        return left, right


@njit(inline="always")
def find_root(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(inline="always")
def join(parent, a, b):
    a = find_root(parent, a)
    b = find_root(parent, b)
    if a != b:
        parent[b] = a


@njit(cache=True)
def apply_morphism(
    morph_partner, morph_free, input_partner, input_free,
    top, bottom, k, adjoint, delta,
    parent, top_count, free_count, first_top,
):
    """Glue one half diagram to a link state"""
    free_offset = top + bottom
    nodes = free_offset + k
    for a in range(nodes):
        parent[a] = a
        top_count[a] = free_count[a] = 0
        first_top[a] = -1

    # Vertices of the glued boundary are identified from the outset.
    if adjoint:
        for a in range(bottom):
            b = morph_partner[a]
            if b > a:
                join(parent, top + a, top + b)
        for i in range(top):
            join(parent, i, top + morph_free[i])
    else:
        for a in range(top):
            b = morph_partner[a]
            if b > a:
                join(parent, a, b)
        for i in range(bottom):
            join(parent, morph_free[i], top + i)

    for a in range(bottom):
        b = input_partner[a]
        if b > a:
            join(parent, top + a, top + b)
    for i in range(k):
        join(parent, top + input_free[i], free_offset + i)

    for a in range(top):
        component = find_root(parent, a)
        top_count[component] += 1
        if first_top[component] == -1:
            first_top[component] = a
    for i in range(k):
        component = find_root(parent, free_offset + i)
        free_count[component] += 1

    code = 0
    weight = 1.0
    for a in range(nodes):
        if parent[a] != a:
            continue
        t = top_count[a]
        f = free_count[a]
        if t == 0 and f == 0:  # closed loop
            weight *= delta
        elif (t == 2 and f == 0) or (t == 1 and f == 1):
            code |= 1 << first_top[a]
        elif t == 0 and f == 2:
            return 0, 0.0
        else:
            raise ValueError("Invalid planar component")
    return code, weight


@njit(parallel=True, cache=True)
def build_transposed_map(
    result, morph_partners, morph_free, signs, input_partners, input_free,
    input_orbits, output_rows, output_coefficients,
    top, bottom, k, parity, adjoint, delta,
):
    """Sum rectangular morphisms in a reflection basis.
    """
    nodes = top + bottom + k
    inv_sqrt2 = 1 / np.sqrt(2.0)
    for column in prange(len(input_orbits)):
        parent = np.empty(nodes, dtype=np.int16)
        top_count = np.empty(nodes, dtype=np.int8)
        free_count = np.empty(nodes, dtype=np.int8)
        first_top = np.empty(nodes, dtype=np.int16)
        for leg in range(2):
            state = input_orbits[column, leg]
            if state < 0:
                continue
            coefficient = 1.0
            if input_orbits[column, 1] >= 0:
                coefficient = inv_sqrt2 if leg == 0 else parity * inv_sqrt2
            for m in range(len(morph_partners)):
                code, weight = apply_morphism(
                    morph_partners[m], morph_free[m],
                    input_partners[state], input_free[state],
                    top, bottom, k, adjoint, delta,
                    parent, top_count, free_count, first_top,
                )
                if weight != 0:
                    row = output_rows[code]
                    if row >= 0:
                        result[column, row] += (
                            coefficient * output_coefficients[code] * signs[m] * weight
                        )


def build_map(result, morphisms, signs, source, source_basis, target_basis,
              top, bottom, k, parity, adjoint, delta):
    build_transposed_map(
        result, morphisms.partners, morphisms.free, signs, source.partners,
        source.free, source_basis.orbits, target_basis.rows_by_code,
        target_basis.coefficients, top, bottom, k, parity, adjoint, float(delta),
    )
