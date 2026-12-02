// Nonogram solver, written from scratch (round 2).
// Strategy: exact line solving by forward/backward DP (forced cells without
// enumerating placements), propagation to a fixpoint, belief propagation
// over the row/column factors (weighted forward/backward DP per line,
// cavity-corrected messages), decimation of high-confidence cells in
// batches, then an exact tail search (probing rounds + placement-branching
// DFS). Work is budgeted by counting line solves, never by the clock, so
// two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- puzzles
type Puz = { w: number; h: number; rows: number[][]; cols: number[][] };
function parse(text: string): Puz {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (s: string): number[] => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

// ------------------------------------------------------- global work budget
let WORK = 0; // line solves performed, whole run
let LIM = 0; // work allowed for the instance currently solving
const TOTAL_WORK = 900000;

// ------------------------------------------------------------ line solver
// Scratch, sized for the largest line (70 cells, at most 35 blocks).
const MAXN = 70;
const cur = new Int8Array(MAXN);
const pref = new Uint8Array((MAXN + 1) * (MAXN + 1));
const suff = new Uint8Array((MAXN + 1) * (MAXN + 1));
const bad = new Int16Array(MAXN + 1); // prefix count of known-empty cells
const fillOk = new Uint8Array(MAXN);
const emptyOk = new Uint8Array(MAXN);
const fillDiff = new Int16Array(MAXN + 1); // range-marking scratch for fillOk
// Propagation queue, shared: propagate is never re-entered.
const queue = new Int32Array(70 * 70 + 140 + 16);
const inQ = new Uint8Array(140);

// Solve one line in `cur` (length n, -1/0/1) against blocks `b`, in place.
// Returns 1 changed, 0 unchanged, -1 contradiction, -2 work budget out.
function lineSolve(n: number, b: number[]): number {
  if (++WORK > LIM) return -2;
  const k = b.length;
  const K1 = k + 1;
  let hasUnknown = false;
  bad[0] = 0;
  for (let i = 0; i < n; i++) {
    bad[i + 1] = bad[i] + (cur[i] === 0 ? 1 : 0);
    if (cur[i] === -1) hasUnknown = true;
  }
  if (!hasUnknown) {
    // Fully known line: only its feasibility still matters, which the
    // pref pass alone decides; skip the forced-cell work.
    for (let j = 0; j <= k; j++) pref[j] = 0;
    pref[0] = 1;
    for (let i = 1; i <= n; i++) {
      const row = i * K1, prow = (i - 1) * K1;
      pref[row] = pref[prow] && cur[i - 1] !== 1 ? 1 : 0;
      for (let j = 1; j <= k; j++) {
        let v = pref[prow + j] && cur[i - 1] !== 1 ? 1 : 0;
        if (!v) {
          const len = b[j - 1], s = i - len;
          if (s >= 0 && bad[i] - bad[s] === 0) {
            if (s === 0) v = pref[j - 1] ? 1 : 0;
            else if (cur[s - 1] !== 1 && pref[(s - 1) * K1 + j - 1]) v = 1;
          }
        }
        pref[row + j] = v;
      }
    }
    return pref[n * K1 + k] ? 0 : -1;
  }
  // pref[i][j]: first j blocks fit in cells [0..i).
  for (let j = 0; j <= k; j++) pref[j] = 0;
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * K1, prow = (i - 1) * K1;
    pref[row] = pref[prow] && cur[i - 1] !== 1 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = pref[prow + j] && cur[i - 1] !== 1 ? 1 : 0;
      if (!v) {
        const len = b[j - 1], s = i - len;
        if (s >= 0 && bad[i] - bad[s] === 0) {
          if (s === 0) v = pref[j - 1] ? 1 : 0;
          else if (cur[s - 1] !== 1 && pref[(s - 1) * K1 + j - 1]) v = 1;
        }
      }
      pref[row + j] = v;
    }
  }
  if (!pref[n * K1 + k]) return -1;
  // suff[i][j]: last j blocks fit in cells [i..n).
  for (let j = 0; j <= k; j++) suff[n * K1 + j] = 0;
  suff[n * K1] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * K1, nrow = (i + 1) * K1;
    suff[row] = suff[nrow] && cur[i] !== 1 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = suff[nrow + j] && cur[i] !== 1 ? 1 : 0;
      if (!v) {
        const len = b[k - j], e = i + len;
        if (e <= n && bad[e] - bad[i] === 0) {
          if (e === n) v = suff[n * K1 + j - 1] ? 1 : 0;
          else if (cur[e] !== 1 && suff[(e + 1) * K1 + j - 1]) v = 1;
        }
      }
      suff[row + j] = v;
    }
  }
  for (let c = 0; c < n; c++) { fillOk[c] = 0; emptyOk[c] = 0; }
  for (let c = 0; c < n; c++) {
    for (let j = 0; j <= k; j++) {
      if (pref[c * K1 + j] && suff[(c + 1) * K1 + k - j]) { emptyOk[c] = 1; break; }
    }
  }
  for (let c = 0; c <= n; c++) fillDiff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let s = 0; s + len <= n; s++) {
      let ok = bad[s + len] - bad[s] === 0 ? 1 : 0;
      if (ok) {
        if (s === 0) ok = pref[j] ? 1 : 0;
        else ok = cur[s - 1] !== 1 && pref[(s - 1) * K1 + j] ? 1 : 0;
      }
      if (ok) {
        const e = s + len;
        if (e === n) ok = suff[n * K1 + k - j - 1] ? 1 : 0;
        else ok = cur[e] !== 1 && suff[(e + 1) * K1 + k - j - 1] ? 1 : 0;
      }
      if (ok) { fillDiff[s]++; fillDiff[s + len]--; }
    }
  }
  {
    let run = 0;
    for (let c = 0; c < n; c++) { run += fillDiff[c]; fillOk[c] = run > 0 ? 1 : 0; }
  }
  let changed = 0;
  for (let c = 0; c < n; c++) {
    if (cur[c] !== -1) continue;
    if (fillOk[c] && !emptyOk[c]) { cur[c] = 1; changed = 1; }
    else if (emptyOk[c] && !fillOk[c]) { cur[c] = 0; changed = 1; }
    else if (!fillOk[c] && !emptyOk[c]) return -1;
  }
  return changed;
}

// ------------------------------------------- placement counting (for branching)
// Counting DP: prefC[i][j] = number of ways to place the first j blocks in
// cells [0..i) (cells after the last block empty), capped; suffC mirrored.
// After a call, fillCnt[c] = placements with cell c filled; total -
// fillCnt[c] = placements with cell c empty.
const prefC = new Float64Array((MAXN + 1) * (MAXN + 1));
const suffC = new Float64Array((MAXN + 1) * (MAXN + 1));
const fillCnt = new Float64Array(MAXN);
const CCAP = 1e12;
function countDP(n: number, b: number[]): number {
  const k = b.length, K1 = k + 1;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (cur[i] === 0 ? 1 : 0);
  const add = (a: number, c: number): number => { const s = a + c; return s > CCAP ? CCAP : s; };
  for (let j = 0; j <= k; j++) prefC[j] = 0;
  prefC[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * K1, prow = (i - 1) * K1;
    prefC[row] = cur[i - 1] !== 1 ? prefC[prow] : 0;
    for (let j = 1; j <= k; j++) {
      let v = cur[i - 1] !== 1 ? prefC[prow + j] : 0;
      const len = b[j - 1], s = i - len;
      if (s >= 0 && bad[i] - bad[s] === 0) {
        let w = 0;
        if (s === 0) w = prefC[j - 1];
        else if (cur[s - 1] !== 1) w = prefC[(s - 1) * K1 + j - 1];
        v = add(v, w);
      }
      prefC[row + j] = v;
    }
  }
  for (let j = 0; j <= k; j++) suffC[n * K1 + j] = 0;
  suffC[n * K1] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * K1, nrow = (i + 1) * K1;
    suffC[row] = cur[i] !== 1 ? suffC[nrow] : 0;
    for (let j = 1; j <= k; j++) {
      let v = cur[i] !== 1 ? suffC[nrow + j] : 0;
      const len = b[k - j], e = i + len;
      if (e <= n && bad[e] - bad[i] === 0) {
        let w = 0;
        if (e === n) w = suffC[n * K1 + j - 1];
        else if (cur[e] !== 1) w = suffC[(e + 1) * K1 + j - 1];
        v = add(v, w);
      }
      suffC[row + j] = v;
    }
  }
  const total = prefC[n * K1 + k];
  for (let c = 0; c < n; c++) fillCnt[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let s = 0; s + len <= n; s++) {
      if (bad[s + len] - bad[s] !== 0) continue;
      let pre = 0;
      if (s === 0) pre = prefC[j];
      else if (cur[s - 1] !== 1) pre = prefC[(s - 1) * K1 + j];
      if (pre === 0) continue;
      const e = s + len;
      let suf = 0;
      if (e === n) suf = suffC[n * K1 + k - j - 1];
      else if (cur[e] !== 1) suf = suffC[(e + 1) * K1 + k - j - 1];
      if (suf === 0) continue;
      let ways = pre * suf;
      if (ways > CCAP) ways = CCAP;
      for (let c = s; c < s + len; c++) fillCnt[c] = add(fillCnt[c], ways);
    }
  }
  return total;
}

// ------------------------------------------------- placement enumeration
// All placements of blocks `b` on the line in `cur`, as start arrays.
// Stops after cap+1 placements; complete=false then (count exceeded cap).
function enumPlace(n: number, b: number[], cap: number): { list: number[][]; complete: boolean } {
  const k = b.length;
  const pf = new Int16Array(n + 1);
  const pe = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) {
    pf[i + 1] = pf[i] + (cur[i] === 1 ? 1 : 0);
    pe[i + 1] = pe[i] + (cur[i] === 0 ? 1 : 0);
  }
  const sufMin = new Int16Array(k + 1);
  for (let j = k - 1; j >= 0; j--) sufMin[j] = sufMin[j + 1] + b[j] + (j < k - 1 ? 1 : 0);
  const list: number[][] = [];
  const starts = new Int16Array(k);
  let done = false;
  const rec = (j: number, pos: number): void => {
    if (done) return;
    if (j === k) {
      // Tail [pos..n) must hold no filled cell. pos is n+1 when the last
      // block ends flush at n: then there is no tail at all.
      if (pos > n || pf[n] - pf[pos] === 0) {
        list.push(Array.from(starts));
        if (list.length > cap) done = true;
      }
      return;
    }
    const len = b[j];
    const last = n - sufMin[j];
    for (let s = pos; s <= last; s++) {
      if (pf[s] - pf[pos] !== 0) break; // a filled cell sits in the gap
      if (pe[s + len] - pe[s] !== 0) continue; // block covers a known empty
      if (s + len < n && cur[s + len] === 1) continue; // separator must be empty
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (done) return;
    }
  };
  rec(0, 0);
  return { list, complete: !done };
}

// ------------------------------------------- weighted line DP (belief propagation)
// lineMarginals(n, blocks, p): P(cell filled) given per-cell prior p.
// Null when the line is infeasible under the priors; undefined on budget out.
// Forward/backward DP over placements, weights = product of priors; the
// F/B tables are max-normalised (one scalar each), so the filled/empty
// weights share a scale and the marginal is their ratio — no exp/log, so
// results are bit-identical on any IEEE double engine.
const _F = new Float64Array((MAXN + 1) * (MAXN + 1));
const _B = new Float64Array((MAXN + 1) * (MAXN + 1));
const _PP = new Float64Array(MAXN + 1);
const _ZC = new Int16Array(MAXN + 1);
const _diff = new Float64Array(MAXN + 1);
const _A = new Float64Array(MAXN);
const _E = new Float64Array(MAXN);
const _marg = new Float64Array(MAXN);
const _wline = new Float64Array(MAXN);
function lineMarginals(n: number, b: number[], p: Float64Array): Float64Array | null | undefined {
  WORK += 3; // a weighted DP costs ~3 exact line solves
  if (WORK > LIM) return undefined;
  const k = b.length;
  const K1 = k + 1;
  _PP[0] = 1; _ZC[0] = 0;
  for (let i = 0; i < n; i++) {
    _ZC[i + 1] = _ZC[i] + (p[i] === 0 ? 1 : 0);
    _PP[i + 1] = _PP[i] * (p[i] === 0 ? 1 : p[i]);
  }
  const blockW = (s: number, e: number): number => (_ZC[e] - _ZC[s] > 0 ? 0 : _PP[e] / _PP[s]);
  // Forward: F[i][j] = weight of first j blocks in [0,i) with tail empty.
  for (let j = 0; j <= k; j++) _F[j] = 0;
  _F[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * K1, prow = (i - 1) * K1;
    _F[row] = _F[prow] * (1 - p[i - 1]);
    for (let j = 1; j <= k; j++) {
      let v = _F[prow + j] * (1 - p[i - 1]);
      const len = b[j - 1], s = i - len;
      if (s >= 0) {
        const w = blockW(s, i);
        if (w !== 0) {
          if (s === 0) v += _F[j - 1] * w;
          else v += _F[(s - 1) * K1 + j - 1] * (1 - p[s - 1]) * w;
        }
      }
      _F[row + j] = v;
    }
  }
  let mF = 0;
  for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) { const v = _F[i * K1 + j]; if (v > mF) mF = v; }
  if (mF === 0 || _F[n * K1 + k] === 0) return null;
  for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) _F[i * K1 + j] /= mF;
  // Backward: B[i][j] = weight of last j blocks in [i,n) with leading gap empty.
  for (let j = 0; j <= k; j++) _B[n * K1 + j] = 0;
  _B[n * K1] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * K1, nrow = (i + 1) * K1;
    _B[row] = _B[nrow] * (1 - p[i]);
    for (let j = 1; j <= k; j++) {
      let v = _B[nrow + j] * (1 - p[i]);
      const len = b[k - j], e = i + len;
      if (e <= n) {
        const w = blockW(i, e);
        if (w !== 0) {
          if (e === n) v += _B[n * K1 + j - 1] * w;
          else v += _B[(e + 1) * K1 + j - 1] * (1 - p[e]) * w;
        }
      }
      _B[row + j] = v;
    }
  }
  let mB = 0;
  for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) { const v = _B[i * K1 + j]; if (v > mB) mB = v; }
  if (mB === 0) return null;
  for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) _B[i * K1 + j] /= mB;
  // Marginals: A[c] filled weight, E[c] empty weight (same stored scale).
  for (let c = 0; c <= n; c++) _diff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let s = 0; s + len <= n; s++) {
      const w = blockW(s, s + len);
      if (w === 0) continue;
      let left: number;
      if (s === 0) { if (j !== 0) continue; left = 1; }
      else left = _F[(s - 1) * K1 + j] * (1 - p[s - 1]);
      if (left === 0) continue;
      const e = s + len;
      let right: number;
      if (e === n) { if (j !== k - 1) continue; right = 1; }
      else right = _B[(e + 1) * K1 + k - j - 1] * (1 - p[e]);
      if (right === 0) continue;
      const term = left * w * right;
      _diff[s] += term; _diff[e] -= term;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) { run += _diff[c]; _A[c] = run; }
  for (let c = 0; c < n; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) e += _F[c * K1 + j] * _B[(c + 1) * K1 + k - j];
    _E[c] = e * (1 - p[c]);
  }
  for (let c = 0; c < n; c++) {
    const tot = _A[c] + _E[c];
    if (tot === 0) return null;
    _marg[c] = _A[c] / tot;
  }
  return _marg;
}

// ---------------------------------------------------------------- solver
type Branch =
  | { kind: 'place'; isRow: boolean; idx: number; placements: number[][] }
  | { kind: 'cell'; y: number; x: number; first: number };

class Solver {
  w: number; h: number; rows: number[][]; cols: number[][];
  grid: Int8Array;
  budgetOut = false;
  firstBP = true;
  conflictCell = -1;
  contraLine = -1;
  contraLines: number[] = [-1, -1];
  rMsg: Float64Array;
  cMsg: Float64Array;
  prevB: Float64Array;

  constructor(p: Puz, grid?: Int8Array) {
    this.w = p.w; this.h = p.h; this.rows = p.rows; this.cols = p.cols;
    this.grid = grid ?? new Int8Array(p.w * p.h).fill(-1);
    this.rMsg = new Float64Array(p.w * p.h).fill(0.5);
    this.cMsg = new Float64Array(p.w * p.h).fill(0.5);
    this.prevB = new Float64Array(p.w * p.h).fill(0.5);
  }

  child(g: Int8Array): Solver {
    return new Solver({ w: this.w, h: this.h, rows: this.rows, cols: this.cols }, g);
  }

  isSolved(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) return false;
    return true;
  }

  unknownCount(): number {
    let u = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) u++;
    return u;
  }

  // Propagate line solving to a fixpoint. init=null solves every line;
  // otherwise only the listed lines (rows 0..h-1, cols h..h+w-1) seed the
  // queue, which is sound when the grid is a fixpoint grid plus changes on
  // those lines. 1 ok, -1 contradiction, -2 budget.
  propagate(init: number[] | null): number {
    const { w, h, grid } = this;
    let qh = 0, qt = 0;
    inQ.fill(0);
    if (init === null) {
      for (let i = 0; i < h + w; i++) { queue[qt++] = i; inQ[i] = 1; }
    } else {
      for (const id of init) if (!inQ[id]) { inQ[id] = 1; queue[qt++] = id; }
    }
    while (qh < qt) {
      const id = queue[qh++];
      inQ[id] = 0;
      if (id < h) {
        const y = id, base = y * w;
        for (let x = 0; x < w; x++) cur[x] = grid[base + x];
        const r = lineSolve(w, this.rows[y]);
        if (r === -1) { this.contraLine = id; return r; }
        if (r === -2) return r;
        if (r === 1) {
          for (let x = 0; x < w; x++) {
            if (grid[base + x] !== cur[x]) {
              grid[base + x] = cur[x];
              const cid = h + x;
              if (!inQ[cid]) { inQ[cid] = 1; queue[qt++] = cid; }
            }
          }
        }
      } else {
        const x = id - h;
        for (let y = 0; y < h; y++) cur[y] = grid[y * w + x];
        const r = lineSolve(h, this.cols[x]);
        if (r === -1) { this.contraLine = id; return r; }
        if (r === -2) return r;
        if (r === 1) {
          for (let y = 0; y < h; y++) {
            if (grid[y * w + x] !== cur[y]) {
              grid[y * w + x] = cur[y];
              if (!inQ[y]) { inQ[y] = 1; queue[qt++] = y; }
            }
          }
        }
      }
    }
    return 1;
  }

  private extract(isRow: boolean, idx: number): number {
    if (isRow) {
      const base = idx * this.w;
      for (let x = 0; x < this.w; x++) cur[x] = this.grid[base + x];
      return this.w;
    }
    for (let y = 0; y < this.h; y++) cur[y] = this.grid[y * this.w + idx];
    return this.h;
  }

  // Write a placement into grid g; returns the dirty line ids (the line
  // itself plus every crossing line of a cell the placement changed).
  private applyPlacement(g: Int8Array, isRow: boolean, idx: number, starts: number[], b: number[]): number[] {
    const dirty: number[] = [isRow ? idx : this.h + idx];
    if (isRow) {
      const base = idx * this.w;
      for (let x = 0; x < this.w; x++) {
        let v = 0;
        for (let j = 0; j < b.length; j++) if (x >= starts[j] && x < starts[j] + b[j]) { v = 1; break; }
        if (g[base + x] !== v) { g[base + x] = v; dirty.push(this.h + x); }
      }
    } else {
      for (let y = 0; y < this.h; y++) {
        let v = 0;
        for (let j = 0; j < b.length; j++) if (y >= starts[j] && y < starts[j] + b[j]) { v = 1; break; }
        if (g[y * this.w + idx] !== v) { g[y * this.w + idx] = v; dirty.push(y); }
      }
    }
    return dirty;
  }

  private chooseLine(): Branch | null {
    const { w, h, grid } = this;
    const cands: { isRow: boolean; idx: number; unk: number }[] = [];
    for (let y = 0; y < h; y++) {
      let u = 0;
      for (let x = 0; x < w; x++) if (grid[y * w + x] === -1) u++;
      if (u > 0) cands.push({ isRow: true, idx: y, unk: u });
    }
    for (let x = 0; x < w; x++) {
      let u = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === -1) u++;
      if (u > 0) cands.push({ isRow: false, idx: x, unk: u });
    }
    if (cands.length === 0) return null;
    cands.sort((a, b2) => a.unk - b2.unk || (a.isRow ? 0 : 1) - (b2.isRow ? 0 : 1) || a.idx - b2.idx);
    // Most constrained line by placement count (counting DP).
    let bestLine: { isRow: boolean; idx: number; total: number } | null = null;
    let bestSplit: { y: number; x: number; first: number; minority: number } | null = null;
    for (const c of cands.slice(0, 6)) {
      const n = this.extract(c.isRow, c.idx);
      const b = c.isRow ? this.rows[c.idx] : this.cols[c.idx];
      const total = countDP(n, b);
      if (total === 0) return null; // infeasible line; propagate should have caught it
      if (!bestLine || total < bestLine.total) bestLine = { isRow: c.isRow, idx: c.idx, total };
      // Best split cell of this line: unknown cell whose filled/empty
      // placement counts are most even (largest minority side).
      for (let i = 0; i < n; i++) {
        if (cur[i] !== -1) continue;
        const f = fillCnt[i], minority = Math.min(f, total - f);
        if (!bestSplit || minority > bestSplit.minority) {
          const y = c.isRow ? c.idx : i, x = c.isRow ? i : c.idx;
          bestSplit = { y, x, first: f * 2 >= total ? 1 : 0, minority };
        }
      }
      if (total === 1) break;
    }
    if (bestLine && bestLine.total <= 64) {
      const n = this.extract(bestLine.isRow, bestLine.idx);
      const r = enumPlace(n, bestLine.isRow ? this.rows[bestLine.idx] : this.cols[bestLine.idx], 64);
      if (r.complete && r.list.length > 1) {
        return { kind: 'place', isRow: bestLine.isRow, idx: bestLine.idx, placements: r.list };
      }
    }
    if (bestSplit) return { kind: 'cell', y: bestSplit.y, x: bestSplit.x, first: bestSplit.first };
    return null;
  }

  // One probing round: for every unknown cell, try both values with
  // propagation; if exactly one contradicts, fix the other. The parent grid
  // is kept at a fixpoint by propagating incrementally after every fix, so
  // each probe starts from a fixpoint grid. Returns the number of cells
  // fixed, -1 on budget out, -2 if both values contradict (conflictCell
  // and contraLines then name the cell and the two contradicting lines).
  private probeRound(): number {
    const { w, h } = this;
    let set = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (this.grid[i] !== -1) continue;
        let can0 = true, can1 = true;
        let contra0 = -1, contra1 = -1;
        for (const v of [0, 1]) {
          const g2 = this.grid.slice();
          g2[i] = v;
          const ch = this.child(g2);
          const r = ch.propagate([y, h + x]);
          if (r === -1) { if (v === 0) { can0 = false; contra0 = ch.contraLine; } else { can1 = false; contra1 = ch.contraLine; } }
          else if (r === -2) return -1;
        }
        if (can0 && !can1) { this.grid[i] = 0; set++; }
        else if (can1 && !can0) { this.grid[i] = 1; set++; }
        else if (!can0 && !can1) { this.conflictCell = i; this.contraLines = [contra0, contra1]; return -2; }
        else continue;
        const st = this.propagate([y, h + x]);
        if (st === -1) return -2;
        if (st === -2) return -1;
      }
    }
    return set;
  }

  // DFS fallback: probing rounds, then branching on the most constrained
  // line's placements (or a split cell). probeRounds=0 skips probing:
  // pure placement branching, fast and complete on small residuals.
  dfs(probeRounds = 12): boolean {
    if (this.isSolved()) return true;
    const alloc0 = LIM - WORK;
    for (let round = 0; round < probeRounds; round++) {
      if (this.isSolved()) return true;
      if (LIM - WORK < alloc0 * 0.3) break; // keep a reserve for the search
      const r = this.probeRound();
      if (r === -1) { this.budgetOut = true; return false; }
      if (r === -2) return false;
      const st = this.propagate(null);
      if (st === -1) return false;
      if (st === -2) { this.budgetOut = true; return false; }
      if (this.isSolved()) return true;
      if (r === 0) break;
    }
    if (this.isSolved()) return true;
    const br = this.chooseLine();
    if (!br) return false;
    if (br.kind === 'cell') {
      for (const v of [br.first, 1 - br.first]) {
        const g2 = this.grid.slice();
        g2[br.y * this.w + br.x] = v;
        const ch = this.child(g2);
        const st = ch.propagate([br.y, this.h + br.x]);
        if (st === -1) continue;
        if (st === -2) { this.budgetOut = true; return false; }
        if (ch.isSolved()) { this.grid = ch.grid; return true; }
        if (ch.dfs(probeRounds)) { this.grid = ch.grid; return true; }
        if (ch.budgetOut) { this.budgetOut = true; return false; }
      }
      return false;
    }
    const b = br.isRow ? this.rows[br.idx] : this.cols[br.idx];
    const children: Solver[] = [];
    for (const p of br.placements) {
      const g2 = this.grid.slice();
      const dirty = this.applyPlacement(g2, br.isRow, br.idx, p, b);
      const ch = this.child(g2);
      const st = ch.propagate(dirty);
      if (st === -1) continue;
      if (st === -2) { this.budgetOut = true; return false; }
      if (ch.isSolved()) { this.grid = ch.grid; return true; }
      children.push(ch);
    }
    if (children.length === 0) return false;
    // Probing intersection: cells equal across every surviving placement.
    let changed = false;
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] !== -1) continue;
      const v = children[0].grid[i];
      if (v === -1) continue;
      let all = true;
      for (let c = 1; c < children.length; c++) {
        if (children[c].grid[i] !== v) { all = false; break; }
      }
      if (all) { this.grid[i] = v; changed = true; }
    }
    if (changed) {
      const st = this.propagate(null);
      if (st === -1) return false;
      if (st === -2) { this.budgetOut = true; return false; }
      return this.dfs(probeRounds);
    }
    for (const ch of children) {
      if (ch.dfs(probeRounds)) { this.grid = ch.grid; return true; }
      if (ch.budgetOut) { this.budgetOut = true; return false; }
    }
    return false;
  }

  // ---------------------------------------------------------- BP
  // One BP sweep over all lines with unknown cells. Returns max message
  // change, -1 on infeasible line, -2 on budget out.
  private bpSweep(): number {
    const { w, h, grid, rMsg, cMsg } = this;
    let maxDelta = 0;
    const clamp = (v: number): number => (v < 0.001 ? 0.001 : v > 0.999 ? 0.999 : v);
    const oddsDiv = (m: number, c: number): number => {
      const om = m / (1 - m), oc = c / (1 - c);
      const o = om / oc;
      return o / (1 + o);
    };
    const damp = 0.5;
    // Rows: weights = column messages.
    for (let y = 0; y < h; y++) {
      let unk = 0;
      const base = y * w;
      for (let x = 0; x < w; x++) {
        _wline[x] = grid[base + x] === -1 ? cMsg[base + x] : grid[base + x];
        if (grid[base + x] === -1) unk++;
      }
      if (unk === 0) continue;
      const m = lineMarginals(w, this.rows[y], _wline);
      if (m === null) return -1;
      if (m === undefined) return -2;
      for (let x = 0; x < w; x++) {
        const i = base + x;
        if (grid[i] !== -1) { rMsg[i] = grid[i]; continue; }
        const nv = clamp(oddsDiv(clamp(m[x]), clamp(cMsg[i])));
        const upd = (1 - damp) * rMsg[i] + damp * nv;
        const d = Math.abs(upd - rMsg[i]);
        if (d > maxDelta) maxDelta = d;
        rMsg[i] = upd;
      }
    }
    // Columns: weights = row messages.
    for (let x = 0; x < w; x++) {
      let unk = 0;
      for (let y = 0; y < h; y++) {
        const i = y * w + x;
        _wline[y] = grid[i] === -1 ? rMsg[i] : grid[i];
        if (grid[i] === -1) unk++;
      }
      if (unk === 0) continue;
      const m = lineMarginals(h, this.cols[x], _wline);
      if (m === null) return -1;
      if (m === undefined) return -2;
      for (let y = 0; y < h; y++) {
        const i = y * w + x;
        if (grid[i] !== -1) { cMsg[i] = grid[i]; continue; }
        const nv = clamp(oddsDiv(clamp(m[y]), clamp(rMsg[i])));
        const upd = (1 - damp) * cMsg[i] + damp * nv;
        const d = Math.abs(upd - cMsg[i]);
        if (d > maxDelta) maxDelta = d;
        cMsg[i] = upd;
      }
    }
    return maxDelta;
  }

  // Run BP to convergence (or cap). Returns 1 ok, -1 infeasible, -2 budget.
  // The first run gets a big sweep allowance (under-converged first beliefs
  // poison later batches); later runs warm-start and converge in a few sweeps.
  private bpRun(): number {
    let maxSweeps = 25, tol = 1e-2;
    if (this.firstBP) { this.firstBP = false; maxSweeps = 150; tol = 1e-4; }
    for (let s = 0; s < maxSweeps; s++) {
      const d = this.bpSweep();
      if (d < 0) return d;
      if (d < tol) return 1;
    }
    return 1;
  }

  // Combined belief per cell.
  private belief(i: number): number {
    const r = this.rMsg[i], c = this.cMsg[i];
    const a = r * c, b = (1 - r) * (1 - c);
    return a / (a + b);
  }

  // BP-guided search with backtracking over decimation decisions.
  // Each level fixes a batch of high-confidence cells (or the single most
  // confident cell); on failure below, the level is retried as single-cell,
  // then flipped single-cell, then the parent level is retried. A batch is
  // only fixed when its cells are extreme in two consecutive BP runs
  // (stability filter). When no batch exists and the residual is small
  // enough for the tail, the search stops and the tail phase takes over.
  private search(): boolean {
    const { w, h, grid } = this;
    const stack: { snap: Int8Array; bestI: number; v: number; tried: string }[] = [];
    const syncMsgs = (): void => {
      for (let i = 0; i < grid.length; i++) if (grid[i] !== -1) { this.rMsg[i] = grid[i]; this.cMsg[i] = grid[i]; }
    };
    // Seed prevB with a first BP run, so every fix below has a two-run
    // stability history (a cell must be extreme in two consecutive runs).
    syncMsgs();
    const br0 = this.bpRun();
    if (br0 === -2) { this.budgetOut = true; return false; }
    if (br0 === -1) return false;
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) this.prevB[i] = this.belief(i);
    while (true) {
      if (this.isSolved()) return true;
      if (this.budgetOut) return false;
      syncMsgs();
      const br = this.bpRun();
      if (br === -2) { this.budgetOut = true; return false; }
      if (br === -1) { if (!this.backtrack(stack, syncMsgs)) return false; continue; }
      const HI = 0.998, LO = 0.002;
      let bestI = -1, bestDev = -1;
      const batch: number[] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== -1) continue;
        const b = this.belief(i);
        const dev = Math.abs(b - 0.5);
        if (dev > bestDev) { bestDev = dev; bestI = i; }
        // Stable extreme: extreme now AND extreme on the same side last run.
        if ((b >= HI && this.prevB[i] >= 0.99) || (b <= LO && this.prevB[i] <= 0.01)) batch.push(i);
      }
      // Snapshot beliefs for the next round's stability check.
      for (let i = 0; i < grid.length; i++) if (grid[i] === -1) this.prevB[i] = this.belief(i);
      if (bestI === -1) return true;
      // No batch: the remaining cells are all below the fix threshold.
      // Do NOT single-cell branch here (that thrashes BP re-runs); hand the
      // residual to the tail phase, which is a complete search. Only keep
      // branching when the residual is still far too big for the tail.
      if (batch.length === 0) {
        if (this.unknownCount() < 800) return false;
      }
      const v = this.belief(bestI) >= 0.5 ? 1 : 0;
      const snap = grid.slice();
      const fix = batch.length > 0 ? batch : [bestI];
      for (const i of fix) grid[i] = this.belief(i) >= 0.5 ? 1 : 0;
      const st = this.propagate(null);
      if (st === 1) {
        stack.push({ snap, bestI, v, tried: batch.length > 0 ? 'batch' : 'single' });
        if (this.isSolved()) return true;
        continue;
      }
      if (st === -2) { this.budgetOut = true; return false; }
      // Fix contradicted: if it was a batch, try the single most-confident
      // cell; otherwise (or if that fails too) try its flip.
      grid.set(snap);
      if (batch.length > 0) {
        grid[bestI] = v;
        const st2 = this.propagate([Math.floor(bestI / w), h + (bestI % w)]);
        if (st2 === 1) {
          stack.push({ snap, bestI, v, tried: 'single' });
          if (this.isSolved()) return true;
          continue;
        }
        if (st2 === -2) { this.budgetOut = true; return false; }
        grid.set(snap);
      }
      grid[bestI] = 1 - v;
      const st3 = this.propagate([Math.floor(bestI / w), h + (bestI % w)]);
      if (st3 === 1) {
        stack.push({ snap, bestI, v, tried: 'flip' });
        if (this.isSolved()) return true;
        continue;
      }
      if (st3 === -2) { this.budgetOut = true; return false; }
      grid.set(snap);
      if (!this.backtrack(stack, syncMsgs)) return false;
    }
  }

  // Pop stack frames until one yields an untried alternative; install it.
  // Returns false when the stack is exhausted (search space proven empty).
  private backtrack(stack: { snap: Int8Array; bestI: number; v: number; tried: string }[], syncMsgs: () => void): boolean {
    const { w, h, grid } = this;
    while (stack.length > 0) {
      const fr = stack.pop()!;
      grid.set(fr.snap);
      syncMsgs();
      if (fr.tried === 'batch') {
        grid[fr.bestI] = fr.v;
        const st = this.propagate([Math.floor(fr.bestI / w), h + (fr.bestI % w)]);
        if (st === 1) {
          stack.push({ snap: fr.snap, bestI: fr.bestI, v: fr.v, tried: 'single' });
          return true;
        }
        if (st === -2) { this.budgetOut = true; return false; }
      }
      if (fr.tried === 'batch' || fr.tried === 'single') {
        grid.set(fr.snap);
        grid[fr.bestI] = 1 - fr.v;
        const st = this.propagate([Math.floor(fr.bestI / w), h + (fr.bestI % w)]);
        if (st === 1) {
          stack.push({ snap: fr.snap, bestI: fr.bestI, v: fr.v, tried: 'flip' });
          return true;
        }
        if (st === -2) { this.budgetOut = true; return false; }
      }
      // tried 'flip': frame exhausted, pop the next one.
    }
    return false;
  }

  solve(): boolean {
    const st = this.propagate(null);
    if (st === -1) return false;
    if (st === -2) { this.budgetOut = true; return false; }
    if (this.isSolved()) return true;
    if (this.search()) return true;
    if (this.budgetOut) return false;
    if (this.isSolved()) return true;
    // Tail phase: probing rounds fix forced cells exactly and expose a
    // double-contradiction cell when the fixed cells are infeasible;
    // each such round unfixes that cell's contradicting lines (plus its own
    // row+column), re-propagates, and retries. When probing moves nothing,
    // the placement-branching DFS finishes the residual.
    for (let attempt = 0; attempt < 6; attempt++) {
      this.conflictCell = -1;
      const pr = this.probeRound();
      if (pr === -1) { this.budgetOut = true; return false; }
      if (pr === -2) {
        const c = this.conflictCell;
        if (c < 0) return false;
        const cy = Math.floor(c / this.w), cx = c % this.w;
        for (const lid of this.contraLines) {
          if (lid < 0) continue;
          if (lid < this.h) { for (let xx = 0; xx < this.w; xx++) this.grid[lid * this.w + xx] = -1; }
          else { const x = lid - this.h; for (let yy = 0; yy < this.h; yy++) this.grid[yy * this.w + x] = -1; }
        }
        for (let xx = 0; xx < this.w; xx++) this.grid[cy * this.w + xx] = -1;
        for (let yy = 0; yy < this.h; yy++) this.grid[yy * this.w + cx] = -1;
        const st2 = this.propagate(null);
        if (st2 === -1) return false;
        if (st2 === -2) { this.budgetOut = true; return false; }
        if (this.isSolved()) return true;
        continue;
      }
      if (this.isSolved()) return true;
      if (this.dfs(0)) return true;
      if (this.budgetOut) return false;
      return false;
    }
    return false;
  }
}

// ------------------------------------------------------- best-effort fill
// Row-placement majority vote over the partial grid; '.' where unknown.
function bestEffort(s: Solver): Int8Array {
  const g = s.grid.slice();
  const { w, h } = s;
  for (let y = 0; y < h; y++) {
    const base = y * w;
    for (let x = 0; x < w; x++) cur[x] = g[base + x];
    const r = enumPlace(w, s.rows[y], 500);
    if (!r.complete || r.list.length === 0) continue;
    for (let x = 0; x < w; x++) {
      if (g[base + x] !== -1) continue;
      let f = 0;
      for (const p of r.list) {
        const b = s.rows[y];
        for (let j = 0; j < b.length; j++) {
          if (x >= p[j] && x < p[j] + b[j]) { f++; break; }
        }
      }
      g[base + x] = f * 2 > r.list.length ? 1 : 0;
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === -1) g[i] = 0;
  return g;
}

// ------------------------------------------------------------------- main
const ids = readdirSync(IN).sort();
for (let ii = 0; ii < ids.length; ii++) {
  const id = ids[ii];
  const puz = parse(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const remaining = ids.length - ii;
  // Even split of what is left: every instance gets attempted, and an
  // instance that finishes cheaply rolls its share forward.
  LIM = WORK + Math.floor((TOTAL_WORK - WORK) / remaining);
  if (LIM > TOTAL_WORK) LIM = TOTAL_WORK;
  const s = new Solver(puz);
  const ok = s.solve();
  const g = ok ? s.grid : bestEffort(s);
  const rows: string[] = [];
  for (let y = 0; y < puz.h; y++) {
    let line = '';
    for (let x = 0; x < puz.w; x++) line += g[y * puz.w + x] === 1 ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), rows.join('\n') + '\n');
}
