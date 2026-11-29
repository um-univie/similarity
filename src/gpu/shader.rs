//! WGSL source for the all-pairs kernel, generated from tile parameters so
//! they can be tuned per GPU.
//!
//! The kernel computes `C[i][j] = op(A_i, B_j)` for row-major `A` (m × k)
//! and `B` (n × k), i.e. `A · Bᵀ` for dot products, the same shape as the
//! CPU kernel. Each workgroup computes a `BM × BN` tile of `C`. It stages
//! `BK`-deep slices of both operands in workgroup memory (transposed, so
//! threads read along the tile edge) and each thread accumulates
//! `TM × TN` outputs in registers. Thread `(x, y)` owns rows
//! `y + i·WY` and columns `x + j·WX` (interleaved rather than contiguous
//! blocks), which makes the workgroup-memory reads of `B` conflict-free and
//! the output writes coalesced.
//!
//! Operands are uploaded zero-padded to whole tiles (rows to `BM`/`BN`,
//! depth to `BK`), so the main loop needs no bounds checks.

/// Tile shape of the kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Tiles {
    /// Output rows per workgroup.
    pub bm: u32,
    /// Output columns per workgroup.
    pub bn: u32,
    /// Depth of one staged slice (multiple of 4).
    pub bk: u32,
    /// Output rows per thread.
    pub tm: u32,
    /// Output columns per thread.
    pub tn: u32,
}

impl Tiles {
    /// 8 × 8 outputs per thread spill registers in the squared-difference
    /// kernel on Apple GPUs (20× slower); 8 × 4 suits both operations.
    pub(crate) const DEFAULT: Tiles = Tiles {
        bm: 128,
        bn: 64,
        bk: 8,
        tm: 8,
        tn: 4,
    };

    /// Tile shape from `SIMILARITY_GPU_TILES=bm,bn,bk,tm,tn` (for tuning).
    pub(crate) fn from_env() -> Option<Tiles> {
        Tiles::parse(&std::env::var("SIMILARITY_GPU_TILES").ok()?)
    }

    /// The invariants the kernel (which runs without bounds checks) and the
    /// padding rely on.
    pub(crate) fn is_valid(self) -> bool {
        let Tiles { bm, bn, bk, tm, tn } = self;
        let pow2 = |x: u32| x.is_power_of_two();
        pow2(bm)
            && pow2(bn)
            && pow2(bk)
            && pow2(tm)
            && pow2(tn)
            && bk >= 4
            && tm >= 4
            && tn >= 4
            && bm > tm
            && bn > tn
            && bm <= ROW_PAD
            && bn <= ROW_PAD
            && bk <= DEPTH_PAD
            && (bm / tm) * (bn / tn) <= 256
    }

    /// Parses `bm,bn,bk,tm,tn`.
    pub(crate) fn parse(s: &str) -> Option<Tiles> {
        let v: Vec<u32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let &[bm, bn, bk, tm, tn] = v.as_slice() else {
            return None;
        };
        let t = Tiles { bm, bn, bk, tm, tn };
        t.is_valid().then_some(t)
    }

    /// Workgroup memory the kernel needs, in bytes.
    pub(crate) fn shared_bytes(self) -> u32 {
        4 * self.bk * (self.bm + self.bn)
    }

    /// Threads per workgroup.
    pub(crate) fn threads(self) -> u32 {
        (self.bm / self.tm) * (self.bn / self.tn)
    }
}

/// Rows of uploaded matrices are padded to a multiple of this (the largest
/// allowed tile height or width); chunks of output rows start at multiples
/// of it.
pub(crate) const ROW_PAD: u32 = 256;

/// The depth of uploaded matrices is padded to a multiple of this (the
/// largest allowed `bk`, and a multiple of [`COOP_BK`]).
pub(crate) const DEPTH_PAD: u32 = 32;

/// Inner-loop operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Op {
    /// Σ aᵢbᵢ
    Dot,
    /// Σ (aᵢ − bᵢ)²
    SqDiff,
}

/// Transformation applied to each accumulated value before it is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Epilogue {
    Identity,
    /// `v / (‖a‖‖b‖)` from precomputed inverse norms (NaN for zero rows).
    Cosine,
    /// `1 − v / (‖a‖‖b‖)`
    CosineDistance,
    Sqrt,
}

/// Where results are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Layout {
    /// `out[(i − row0) · n + j]`
    Full,
    /// Strict upper triangle in SciPy's condensed order, relative to the
    /// first row of the chunk.
    Condensed,
}

pub(crate) fn all_pairs(t: Tiles, op: Op, epi: Epilogue, layout: Layout) -> String {
    let Tiles { bm, bn, bk, tm, tn } = t;
    assert!(
        tm % 4 == 0 && tn % 4 == 0 && bk % 4 == 0,
        "tile sizes must be multiples of 4"
    );
    let (wx, wy) = (bn / tn, bm / tm);
    let (gm, gn) = (tm / 4, tn / 4); // vec4 groups per thread
    const C: [&str; 4] = ["x", "y", "z", "w"];
    // Thread (x, y) owns rows g·4·WY + 4y + c (g < TM/4, c < 4) and columns
    // h·4·WX + 4x + e, i.e. TM/4 × TN/4 groups of 4 × 4 outputs, so it reads
    // its operands from workgroup memory as vec4s. Accumulators are named
    // vec4 variables (one per row and column group): shader compilers keep
    // private arrays indexed by loop variables in slow thread memory.
    let mut decl = String::new();
    for i in 0..tm {
        for h in 0..gn {
            decl += &format!("    var c{i}_{h} = vec4<f32>(0.0);\n");
        }
    }
    let mut inner = String::new();
    for kk in 0..bk {
        inner += "        {\n";
        for g in 0..gm {
            inner += &format!(
                "            let a{g} = As[{} + lid.y];\n",
                kk * (bm / 4) + g * wy
            );
        }
        for h in 0..gn {
            inner += &format!(
                "            let b{h} = Bs[{} + lid.x];\n",
                kk * (bn / 4) + h * wx
            );
        }
        for g in 0..gm {
            for (c, comp) in C.iter().enumerate() {
                let i = g * 4 + c as u32;
                for h in 0..gn {
                    inner += &match op {
                        Op::Dot => format!("            c{i}_{h} = fma(vec4<f32>(a{g}.{comp}), b{h}, c{i}_{h});\n"),
                        Op::SqDiff => format!(
                            "            let t{i}_{h} = vec4<f32>(a{g}.{comp}) - b{h};\n            c{i}_{h} = c{i}_{h} + t{i}_{h} * t{i}_{h};\n"
                        ),
                    };
                }
            }
        }
        inner += "        }\n";
    }
    let value = match epi {
        Epilogue::Identity => "v",
        Epilogue::Cosine => "v * NA[row] * NB[col]",
        Epilogue::CosineDistance => "1.0 - v * NA[row] * NB[col]",
        Epilogue::Sqrt => "sqrt(v)",
    };
    // Tiles entirely on or below the diagonal have nothing to write. The
    // condition only depends on the workgroup id, so the whole workgroup
    // leaves together (barriers stay uniform).
    let (skip, store) = match layout {
        Layout::Full => ("", "OUT[(row - P.row0) * P.n + col] = value;"),
        Layout::Condensed => (
            "if (tile_j + BN <= tile_i + 1u) { return; }",
            "if (col > row) { let r = row - P.row0; \
             OUT[r * P.n - (r * (2u * P.row0 + r + 1u)) / 2u + (col - row - 1u)] = value; }",
        ),
    };
    let mut epilogue = String::new();
    for g in 0..gm {
        for c in 0..4u32 {
            let i = g * 4 + c;
            epilogue += &format!(
                "    {{\n        let row = tile_i + {}u + lid.y * 4u;\n        if (row < row_end) {{\n",
                g * 4 * wy + c
            );
            for h in 0..gn {
                for (e, comp) in C.iter().enumerate() {
                    epilogue += &format!(
                        "            {{ let col = tile_j + {}u + lid.x * 4u; if (col < P.n) {{ let v = c{i}_{h}.{comp}; let value = {value}; {store} }} }}\n",
                        h * 4 * wx + e as u32
                    );
                }
            }
            epilogue += "        }\n    }\n";
        }
    }
    format!(
        r#"
struct Params {{
    m: u32,      // rows of A
    n: u32,      // rows of B
    kv4: u32,    // padded depth / 4
    row0: u32,   // first row of A in this chunk
    rows: u32,   // rows of A in this chunk
    _p0: u32,
    _p1: u32,
    _p2: u32,
}};

@group(0) @binding(0) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> NA: array<f32>;
@group(0) @binding(3) var<storage, read> NB: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const NT: u32 = {nt}u;
const KV: u32 = {kv}u;

// Operand slices, transposed: element (k, r) is component r % 4 of
// entry k · B/4 + r / 4.
var<workgroup> As: array<vec4<f32>, {asz}>;
var<workgroup> Bs: array<vec4<f32>, {bsz}>;

// Each work item loads one depth quad (4 values) of 4 consecutive rows and
// stores them transposed as 4 vec4s.
fn load_a(l: u32, tile_i: u32, k0: u32) {{
    let r = (l / KV) * 4u;
    let q = l % KV;
    let base = (tile_i + r) * P.kv4 + k0 + q;
    let v0 = A[base];
    let v1 = A[base + P.kv4];
    let v2 = A[base + 2u * P.kv4];
    let v3 = A[base + 3u * P.kv4];
    let o = q * 4u * (BM / 4u) + r / 4u;
    As[o] = vec4<f32>(v0.x, v1.x, v2.x, v3.x);
    As[o + BM / 4u] = vec4<f32>(v0.y, v1.y, v2.y, v3.y);
    As[o + 2u * (BM / 4u)] = vec4<f32>(v0.z, v1.z, v2.z, v3.z);
    As[o + 3u * (BM / 4u)] = vec4<f32>(v0.w, v1.w, v2.w, v3.w);
}}

fn load_b(l: u32, tile_j: u32, k0: u32) {{
    let r = (l / KV) * 4u;
    let q = l % KV;
    let base = (tile_j + r) * P.kv4 + k0 + q;
    let v0 = B[base];
    let v1 = B[base + P.kv4];
    let v2 = B[base + 2u * P.kv4];
    let v3 = B[base + 3u * P.kv4];
    let o = q * 4u * (BN / 4u) + r / 4u;
    Bs[o] = vec4<f32>(v0.x, v1.x, v2.x, v3.x);
    Bs[o + BN / 4u] = vec4<f32>(v0.y, v1.y, v2.y, v3.y);
    Bs[o + 2u * (BN / 4u)] = vec4<f32>(v0.z, v1.z, v2.z, v3.z);
    Bs[o + 3u * (BN / 4u)] = vec4<f32>(v0.w, v1.w, v2.w, v3.w);
}}

@compute @workgroup_size({wx}, {wy}, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {{
    let tile_i = P.row0 + wg.y * BM;
    let tile_j = wg.x * BN;
    {skip}
{decl}
    for (var k0 = 0u; k0 < P.kv4; k0 += KV) {{
        for (var l = tid; l < (BM / 4u) * KV; l += NT) {{ load_a(l, tile_i, k0); }}
        for (var l = tid; l < (BN / 4u) * KV; l += NT) {{ load_b(l, tile_j, k0); }}
        workgroupBarrier();
{inner}
        workgroupBarrier();
    }}

    let row_end = min(P.row0 + P.rows, P.m);
{epilogue}
}}
"#,
        nt = wx * wy,
        kv = bk / 4,
        asz = bk * bm / 4,
        bsz = bk * bn / 4,
    )
}

/// Per-row top-k selection over a chunk of scores (`rows × n`, row-major),
/// one workgroup of 256 threads per row.
///
/// Scores are mapped to `u32` keys whose order is "best first" (ascending
/// for distances, descending for similarities; NaN gets the largest key and
/// is skipped). A radix select over the 4 key bytes finds the k-th
/// smallest key `T` exactly, using a 256-bin histogram in workgroup memory
/// per byte. Then every entry with a key below `T` is collected (in any
/// order), followed by the entries equal to `T` in index order until `k`
/// are found, so ties are broken by the lower index like on the CPU. The
/// host sorts the k hits.
pub(crate) fn select(similarity: bool) -> String {
    let invert = if similarity { "k = ~k;" } else { "" };
    format!(
        r#"
struct Q {{ n: u32, k: u32, rows: u32, _p: u32 }};

@group(0) @binding(0) var<storage, read> S: array<f32>;
@group(0) @binding(1) var<storage, read_write> IDX: array<u32>;
@group(0) @binding(2) var<storage, read_write> VAL: array<f32>;
@group(0) @binding(3) var<storage, read_write> CNT: array<u32>;
@group(0) @binding(4) var<uniform> P: Q;

const WG: u32 = 256u;
const NAN_KEY: u32 = 0xffffffffu;

var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> nans: atomic<u32>;
var<workgroup> fill: atomic<u32>;
var<workgroup> sel: vec4<u32>;   // prefix, mask, ties still needed, hits
var<workgroup> scan: array<u32, 256>;

fn key_of(x: f32) -> u32 {{
    var u = bitcast<u32>(x);
    // NaN check on the bits: comparisons with NaN may be optimised away.
    if ((u & 0x7fffffffu) > 0x7f800000u) {{ return NAN_KEY; }}
    if ((u & 0x7fffffffu) == 0u) {{ u = 0u; }}   // -0 == +0
    var k = select(u ^ 0x80000000u, ~u, (u & 0x80000000u) != 0u);
    {invert}
    return k;
}}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {{
    let row = wg.x;
    let base = row * P.n;
    var prefix = 0u;
    var mask = 0u;
    var need = 0u;
    var hits = 0u;

    for (var d = 0u; d < 4u; d++) {{
        let shift = 24u - 8u * d;
        atomicStore(&hist[tid], 0u);
        if (tid == 0u) {{ atomicStore(&nans, 0u); }}
        workgroupBarrier();
        for (var i = tid; i < P.n; i += WG) {{
            let key = key_of(S[base + i]);
            if (key == NAN_KEY) {{
                if (d == 0u) {{ atomicAdd(&nans, 1u); }}
            }} else if ((key & mask) == prefix) {{
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }}
        }}
        workgroupBarrier();
        if (tid == 0u) {{
            if (d == 0u) {{
                hits = min(P.k, P.n - atomicLoad(&nans));
                need = hits;
            }}
            if (need > 0u) {{
                var cum = 0u;
                var b = 0u;
                loop {{
                    let h = atomicLoad(&hist[b]);
                    if (cum + h >= need || b == 255u) {{ break; }}
                    cum += h;
                    b += 1u;
                }}
                need -= cum;
                prefix |= b << shift;
                mask |= 255u << shift;
            }}
            sel = vec4<u32>(prefix, mask, need, hits);
        }}
        let s = workgroupUniformLoad(&sel);
        prefix = s.x;
        mask = s.y;
        need = s.z;
        hits = s.w;
    }}

    if (hits == 0u) {{
        if (tid == 0u) {{ CNT[row] = 0u; }}
        return;
    }}
    let t = prefix;
    let less = hits - need;
    let out = row * P.k;

    if (tid == 0u) {{ atomicStore(&fill, 0u); }}
    workgroupBarrier();
    for (var i = tid; i < P.n; i += WG) {{
        let v = S[base + i];
        if (key_of(v) < t) {{
            let slot = atomicAdd(&fill, 1u);
            IDX[out + slot] = i;
            VAL[out + slot] = v;
        }}
    }}

    // Ties at the threshold, in index order: a prefix sum over each block
    // of 256 entries numbers them.
    var got = 0u;
    for (var start = 0u; start < P.n; start += WG) {{
        if (got >= need) {{ break; }}
        let i = start + tid;
        let v = S[base + min(i, P.n - 1u)];
        let tie = i < P.n && key_of(v) == t;
        scan[tid] = select(0u, 1u, tie);
        workgroupBarrier();
        for (var off = 1u; off < WG; off <<= 1u) {{
            let x = select(0u, scan[tid - min(off, tid)], tid >= off);
            workgroupBarrier();
            scan[tid] += x;
            workgroupBarrier();
        }}
        let rank = got + scan[tid] - 1u;
        if (tie && rank < need) {{
            IDX[out + less + rank] = i;
            VAL[out + less + rank] = v;
        }}
        got += workgroupUniformLoad(&scan[WG - 1u]);
    }}
    if (tid == 0u) {{ CNT[row] = hits; }}
}}
"#
    )
}

/// Output tile of [`all_pairs_coop`] (rows = columns).
pub(crate) const COOP_TILE: u32 = 64;

/// Depth of one staged slice in [`all_pairs_coop`] (a multiple of 8; the
/// depth of uploaded matrices is padded to it).
pub(crate) const COOP_BK: u32 = 32;

/// The all-pairs kernel for dot products on cooperative-matrix hardware
/// (Apple `simdgroup_matrix`; wgpu's experimental cooperative matrices,
/// 8 × 8 f32). A workgroup of 4 subgroups (32 lanes each) computes a
/// 64 × 64 tile. Per step, all 128 threads copy a `BK`-deep slice of the
/// 64 rows of A and of B into workgroup memory (coalesced vec4 loads, rows
/// padded by 4 floats against bank conflicts); each subgroup then computes
/// its 32 × 32 quarter as 4 × 4 matrices of 8 × 8 accumulators from 8 × 8
/// blocks of the staged slices. Accumulators go through workgroup memory to
/// the same epilogue as [`all_pairs`] (bounds, cosine scaling, layout).
pub(crate) fn all_pairs_coop(epi: Epilogue, layout: Layout) -> String {
    let t = COOP_TILE;
    let bk = COOP_BK;
    let lds = bk + 4;
    let value = match epi {
        Epilogue::Identity => "v",
        Epilogue::Cosine => "v * NA[row] * NB[col]",
        Epilogue::CosineDistance => "1.0 - v * NA[row] * NB[col]",
        Epilogue::Sqrt => "sqrt(v)",
    };
    let (skip, store) = match layout {
        Layout::Full => ("", "OUT[(row - P.row0) * P.n + col] = value;"),
        Layout::Condensed => (
            "if (tile_j + TILE <= tile_i + 1u) { return; }",
            "if (col > row) { let r = row - P.row0; \
             OUT[r * P.n - (r * (2u * P.row0 + r + 1u)) / 2u + (col - row - 1u)] = value; }",
        ),
    };
    let mut decl = String::new();
    let mut body = String::new();
    let mut save = String::new();
    for kk in (0..bk).step_by(8) {
        body += "        {\n";
        for i in 0..4 {
            body += &format!(
                "            let a{i} = coopLoadT<coop_mat8x8<f32, A>>(&SM[(si + {}u) * LDS + {kk}u], LDS);\n",
                8 * i
            );
        }
        for j in 0..4 {
            body += &format!(
                "            let b{j} = coopLoad<coop_mat8x8<f32, B>>(&SM[SB + (sj + {}u) * LDS + {kk}u], LDS);\n",
                8 * j
            );
        }
        for i in 0..4 {
            for j in 0..4 {
                body += &format!("            c{i}{j} = coopMultiplyAdd(a{i}, b{j}, c{i}{j});\n");
            }
        }
        body += "        }\n";
    }
    for i in 0..4 {
        for j in 0..4 {
            decl += &format!("    var c{i}{j} = coop_mat8x8<f32, C>();\n");
            save += &format!(
                "    coopStoreT(c{i}{j}, &SM[(si + {}u) * TILE + sj + {}u], TILE);\n",
                8 * i,
                8 * j
            );
        }
    }
    // Staging: TILE rows × BK/4 vec4s per operand, spread over 128 threads.
    let per = t * (bk / 4) / 128;
    let mut stage = String::new();
    for p in 0..per {
        stage += &format!(
            "        {{ let l = tid + {}u; let r = l / {kq}u; let q = l % {kq}u; \
             let va = A4[(tile_i + r) * P.kv4 + k4 + q]; let vb = B4[(tile_j + r) * P.kv4 + k4 + q]; \
             let oa = r * LDS + q * 4u; \
             SM[oa] = va.x; SM[oa + 1u] = va.y; SM[oa + 2u] = va.z; SM[oa + 3u] = va.w; \
             SM[SB + oa] = vb.x; SM[SB + oa + 1u] = vb.y; SM[SB + oa + 2u] = vb.z; SM[SB + oa + 3u] = vb.w; }}\n",
            p * 128,
            kq = bk / 4
        );
    }
    format!(
        r#"
enable wgpu_cooperative_matrix;

struct Params {{
    m: u32,
    n: u32,
    kv4: u32,
    row0: u32,
    rows: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}};

@group(0) @binding(0) var<storage, read> A4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> B4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> NA: array<f32>;
@group(0) @binding(3) var<storage, read> NB: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

const TILE: u32 = {t}u;
const LDS: u32 = {lds}u;
// Staged A at 0 and B at SB; after the main loop the same memory holds
// the 64 × 64 accumulators for the epilogue.
const SB: u32 = {sz}u;
var<workgroup> SM: array<f32, {total}>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {{
    let tile_i = P.row0 + wg.y * TILE;
    let tile_j = wg.x * TILE;
    {skip}
    let sg = tid / 32u;
    let si = (sg / 2u) * 32u;
    let sj = (sg % 2u) * 32u;
{decl}
    for (var k4 = 0u; k4 < P.kv4; k4 += {kq}u) {{
{stage}
        workgroupBarrier();
{body}
        workgroupBarrier();
    }}
{save}
    workgroupBarrier();
    let row_end = min(P.row0 + P.rows, P.m);
    for (var e = tid; e < TILE * TILE; e += 128u) {{
        let row = tile_i + e / TILE;
        let col = tile_j + e % TILE;
        if (row < row_end && col < P.n) {{
            let v = SM[e];
            let value = {value};
            {store}
        }}
    }}
}}
"#,
        sz = t * lds,
        total = (2 * t * lds).max(t * t),
        kq = bk / 4,
    )
}
