# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Scalar H4 DL reset and the decision used by its sparse-RS finalizer."""
import triton
import triton.language as tl


@triton.jit
def dl_decision(c, previous, TAU: tl.constexpr, CONF_GAMMA: tl.constexpr = 1.0):
    if CONF_GAMMA != 1.0:
        c_cal = tl.where((c > 0.0) & (c < 1.0), tl.exp(CONF_GAMMA * tl.log(tl.maximum(c, 1e-30))), c)
    else:
        c_cal = c
    p = tl.where(TAU == 0.0, 1.0, previous * c_cal)
    keep = (TAU == 0.0) | ((c >= 0.0) & (c <= 1.0) & (p >= TAU))
    return keep, tl.where(keep, p, 0.0)


@triton.jit
def _reset_kernel(Seed, P0, SeedQ, SeedT, Tokens, Vt, Chain, Q, T,
                  Product, Lengths, Predicate, Forwards,
                  STEPS: tl.constexpr, K: tl.constexpr, TAU: tl.constexpr,
                  VCOLS: tl.constexpr, VROWS: tl.constexpr, VSTRIDE: tl.constexpr,
                  CCOLS: tl.constexpr, CROWS: tl.constexpr, CSTRIDE: tl.constexpr,
                  HAS_CHAIN: tl.constexpr, QS: tl.constexpr, TS: tl.constexpr, BLOCK: tl.constexpr,
                  CONF_GAMMA0: tl.constexpr = 1.0):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Column zero of each persistent confidence row belongs to its producer.
    r, c = i // VCOLS, i % VCOLS
    tl.store(Vt + r * VSTRIDE + c, 0., mask=(r < VROWS) & (c != 0))
    if HAS_CHAIN:
        r, c = i // CCOLS, i % CCOLS
        tl.store(Chain + r * CSTRIDE + c, 0., mask=(r < CROWS) & (c != 0))
    tl.store(Tokens + i, tl.where(i == 0, tl.load(Seed), 0), mask=i < STEPS)
    q0 = tl.load(SeedQ + i * QS, mask=i < K, other=0.)
    t0 = tl.load(SeedT + i * TS, mask=i < K, other=0)
    tl.store(Q + i, q0, mask=i < STEPS * K)
    tl.store(T + i, t0, mask=i < STEPS * K)
    if tl.program_id(0) == 0:
        p0 = tl.load(P0)
        tl.store(Vt, p0)
        keep, product = dl_decision(p0, 1., TAU, CONF_GAMMA0)
        tl.store(Product, product)
        tl.store(Lengths, tl.where(keep, 1, 0))
        tl.store(Predicate, keep & (STEPS > 1))
        tl.store(Forwards, 0)


def reset_chain(seed, p0, seed_q, seed_t, tokens, vt, chain, q, t, state, conf_gamma0: float = 1.0):
    product, lengths, predicate, forwards, steps, tau = state
    assert tokens.shape == (1, steps) and q.is_contiguous() and t.is_contiguous()
    assert vt.stride(1) == 1 and (chain is None or chain.stride(1) == 1)
    c = vt if chain is None else chain
    block = 128
    grid = (triton.cdiv(max(q.numel(), vt.numel(), c.numel()), block),)
    _reset_kernel[grid](seed, p0, seed_q, seed_t, tokens, vt, c, q, t,
                        product, lengths, predicate, forwards, steps, q.shape[-1], tau,
                        vt.shape[1], vt.shape[0], vt.stride(0),
                        c.shape[1], c.shape[0], c.stride(0), chain is not None,
                        seed_q.stride(1), seed_t.stride(1), block,
                        CONF_GAMMA0=float(conf_gamma0), num_warps=4)
