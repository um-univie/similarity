//! Generic SIMD execution engine.
//!
//! Two kinds of kernels cover almost every metric in this crate:
//!
//! * [`Fold`]: a reduction over `N` equally long input slices
//!   (e.g. dot product, Manhattan distance, cosine similarity).
//! * [`Map`]: an element-wise update of an output slice from `N` inputs
//!   (e.g. scaling, normalisation, AXPY).
//!
//! The drivers in this module take care of runtime instruction-set
//! dispatch ([`pulp::Arch`]), splitting slices into SIMD registers,
//! 4-way accumulator unrolling for instruction-level parallelism, and the
//! final partial register. Kernels only describe what happens per register.

use super::element::SimdFloat;
use pulp::{Simd, WithSimd};

/// A slice split into whole SIMD registers and a scalar tail.
type Split<'a, E, S> = (&'a [<E as SimdFloat>::V<S>], &'a [E]);

/// A SIMD reduction over `N` slices of equal length.
pub(crate) trait Fold<E: SimdFloat, const N: usize> {
    type Acc<S: Simd>: Copy;
    type Out;

    fn init<S: Simd>(&self, s: S) -> Self::Acc<S>;
    fn step<S: Simd>(&self, s: S, acc: Self::Acc<S>, x: [E::V<S>; N]) -> Self::Acc<S>;
    fn merge<S: Simd>(&self, s: S, a: Self::Acc<S>, b: Self::Acc<S>) -> Self::Acc<S>;
    fn finish<S: Simd>(&self, s: S, acc: Self::Acc<S>) -> Self::Out;

    /// Value that fills unused lanes of input `i` in the last register.
    /// It must make those lanes contribute nothing to the result.
    #[inline(always)]
    fn pad(&self, _i: usize) -> E {
        E::zero()
    }
}

/// An element-wise SIMD update `out[i] = f(out[i], x_0[i], .., x_{N-1}[i])`.
pub(crate) trait Map<E: SimdFloat, const N: usize> {
    fn apply<S: Simd>(&self, s: S, cur: E::V<S>, x: [E::V<S>; N]) -> E::V<S>;
}

#[inline(always)]
fn gather<E: SimdFloat, S: Simd, const N: usize>(heads: &[&[E::V<S>]; N], i: usize) -> [E::V<S>; N] {
    core::array::from_fn(|j| heads[j][i])
}

/// [`gather`] without bounds checks, which otherwise cost one compare and
/// branch per register in the fold loops.
///
/// SAFETY: `i` must be less than the length of every slice in `heads`.
#[inline(always)]
unsafe fn gather_unchecked<E: SimdFloat, S: Simd, const N: usize>(
    heads: &[&[E::V<S>]; N],
    i: usize,
) -> [E::V<S>; N] {
    core::array::from_fn(|j| *heads[j].get_unchecked(i))
}

/// The last partial register of `x` (its final `tail` elements), unused
/// lanes set to `pad`. Lane positions do not matter to folds as long as all
/// inputs use the same ones, so slices longer than a register reload their
/// last full register and mask off the overlap.
#[inline(always)]
fn load_tail<E: SimdFloat, S: Simd>(s: S, x: &[E], tail: usize, pad: E) -> E::V<S> {
    if x.len() >= E::lanes::<S>() {
        E::v_load_last(s, x, tail, pad)
    } else {
        E::v_load_short(s, x, pad)
    }
}

/// Runs a [`Fold`] kernel inside an already selected instruction set.
///
/// Uses up to 8 independent accumulators on instruction sets with 32 vector
/// registers (AVX-512, NEON) and up to 4 otherwise (AVX2), which hides FMA
/// latency without spilling registers; short inputs use fewer.
#[inline(always)]
pub(crate) fn fold_in<E, F, S, const N: usize>(s: S, f: &F, xs: [&[E]; N]) -> F::Acc<S>
where
    E: SimdFloat,
    F: Fold<E, N>,
    S: Simd,
{
    // Fewer accumulators for short inputs: merging 8 mostly empty
    // accumulators costs more than the latency they hide.
    let nv = if N == 0 { 0 } else { xs[0].len() / E::lanes::<S>() };
    if nv < 4 {
        fold_unrolled::<E, F, S, N, 2>(s, f, xs)
    } else if S::REGISTER_COUNT < 32 || nv < 16 {
        fold_unrolled::<E, F, S, N, 4>(s, f, xs)
    } else {
        fold_unrolled::<E, F, S, N, 8>(s, f, xs)
    }
}

#[inline(always)]
fn fold_unrolled<E, F, S, const N: usize, const U: usize>(s: S, f: &F, xs: [&[E]; N]) -> F::Acc<S>
where
    E: SimdFloat,
    F: Fold<E, N>,
    S: Simd,
{
    let split: [Split<'_, E, S>; N] = core::array::from_fn(|j| E::as_simd::<S>(xs[j]));
    let heads: [&[E::V<S>]; N] = core::array::from_fn(|j| split[j].0);
    // All inputs have the same length; taking the minimum makes the
    // unchecked indexing below sound even if a caller got that wrong.
    let nv = heads.iter().map(|h| h.len()).min().unwrap_or(0);
    let tail_len = if N == 0 { 0 } else { split[0].1.len() };

    let init = f.init(s);
    let mut acc = [init; U];
    let mut i = 0;
    while i + U <= nv {
        for (k, a) in acc.iter_mut().enumerate() {
            // SAFETY: i + k < i + U <= nv.
            *a = f.step(s, *a, unsafe { gather_unchecked::<E, S, N>(&heads, i + k) });
        }
        i += U;
    }
    // Leftover registers (fewer than U) in steps of 4, 2 and 1, and the
    // tail, go to separate accumulators, so short inputs still get
    // independent FMA chains. All indices are compile-time constants, which
    // keeps the accumulators in registers.
    if U >= 8 && i + 4 <= nv {
        for (k, a) in acc.iter_mut().enumerate().take(4) {
            // SAFETY: i + k < i + 4 <= nv.
            *a = f.step(s, *a, unsafe { gather_unchecked::<E, S, N>(&heads, i + k) });
        }
        i += 4;
    }
    if U >= 4 && i + 2 <= nv {
        for (k, a) in acc[2..4].iter_mut().enumerate() {
            // SAFETY: i + k < i + 2 <= nv.
            *a = f.step(s, *a, unsafe { gather_unchecked::<E, S, N>(&heads, i + k) });
        }
        i += 2;
    }
    if i < nv {
        // SAFETY: i < nv.
        acc[0] = f.step(s, acc[0], unsafe { gather_unchecked::<E, S, N>(&heads, i) });
    }
    if tail_len > 0 {
        let v: [E::V<S>; N] = core::array::from_fn(|j| load_tail::<E, S>(s, xs[j], tail_len, f.pad(j)));
        acc[1] = f.step(s, acc[1], v);
    }
    // pairwise tree merge
    let mut width = U;
    while width > 1 {
        width /= 2;
        for k in 0..width {
            acc[k] = f.merge(s, acc[k], acc[k + width]);
        }
    }
    acc[0]
}

struct FoldOp<'a, E, F, const N: usize> {
    f: F,
    xs: [&'a [E]; N],
}

impl<'a, E, F, const N: usize> WithSimd for FoldOp<'a, E, F, N>
where
    E: SimdFloat,
    F: Fold<E, N>,
{
    type Output = F::Out;

    #[inline(always)]
    fn with_simd<S: Simd>(self, s: S) -> Self::Output {
        // Slices shorter than one register would be all tail; a scalar loop
        // is faster than assembling that register lane by lane.
        if N > 0 && self.xs[0].len() < E::lanes::<S>() {
            let sc = pulp::Scalar::new();
            let acc = fold_in(sc, &self.f, self.xs);
            return self.f.finish(sc, acc);
        }
        let acc = fold_in(s, &self.f, self.xs);
        self.f.finish(s, acc)
    }
}

/// Dispatches a [`Fold`] kernel to the best instruction set available at
/// runtime. All slices must have the same length (checked by callers).
#[inline]
pub(crate) fn fold<E, F, const N: usize>(f: F, xs: [&[E]; N]) -> F::Out
where
    E: SimdFloat,
    F: Fold<E, N>,
{
    debug_assert!(xs.iter().all(|x| x.len() == xs[0].len()));
    super::isa::dispatch(FoldOp { f, xs })
}

struct MapOp<'a, 'b, E, F, const N: usize> {
    f: F,
    out: &'b mut [E],
    xs: [&'a [E]; N],
}

impl<'a, 'b, E, F, const N: usize> WithSimd for MapOp<'a, 'b, E, F, N>
where
    E: SimdFloat,
    F: Map<E, N>,
{
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, s: S) {
        let f = self.f;
        let (out_head, out_tail) = E::as_mut_simd::<S>(self.out);
        let split: [Split<'_, E, S>; N] = core::array::from_fn(|j| E::as_simd::<S>(self.xs[j]));
        let heads: [&[E::V<S>]; N] = core::array::from_fn(|j| split[j].0);

        for (i, o) in out_head.iter_mut().enumerate() {
            *o = f.apply(s, *o, gather::<E, S, N>(&heads, i));
        }
        // The tail runs element by element on the scalar backend: assembling
        // a partial register costs more than a few scalar operations, and
        // scalar stores avoid store-forwarding stalls on the next read.
        if !out_tail.is_empty() {
            let sc = pulp::Scalar::new();
            let tails: [&[E::V<pulp::Scalar>]; N] = core::array::from_fn(|j| E::as_simd::<pulp::Scalar>(split[j].1).0);
            for (i, o) in E::as_mut_simd::<pulp::Scalar>(out_tail).0.iter_mut().enumerate() {
                *o = f.apply(sc, *o, gather::<E, pulp::Scalar, N>(&tails, i));
            }
        }
    }
}

/// Dispatches a [`Map`] kernel. All slices must have the same length.
#[inline]
pub(crate) fn map<E, F, const N: usize>(f: F, out: &mut [E], xs: [&[E]; N])
where
    E: SimdFloat,
    F: Map<E, N>,
{
    debug_assert!(xs.iter().all(|x| x.len() == out.len()));
    super::isa::dispatch(MapOp { f, out, xs })
}
