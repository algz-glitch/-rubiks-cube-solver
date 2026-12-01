// Rubik's Cube solver for make.fun's "Build the best Rubik's Cube solver"
// bounty: Kociemba two-phase search over several views of the cube, polished
// by an IDA* optimal search. Original implementation, written from a 3D
// geometric description of the cube: the cubie move tables, the coordinate
// systems and every pruning table are derived in code at startup. Nothing is
// read from the clock and every search is bounded by node counts, so two
// executions on the same set write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/* ================= geometry: positions, sticker slots, facelets =================
   Axes: x to R, y to U, z to F. Corners and edges are numbered as Kociemba's
   facelet order names them: corners URF UFL ULB UBR DFR DLF DBL DRB, edges
   UR UF UL UB DR DF DL DB FR FL BL BR. Each position's sticker slots are
   listed starting with the reference sticker (the U/D sticker for corners and
   U/D-layer edges, the F/B sticker for slice edges), then the other stickers
   in the order the facelet net reads them. */
const CORNER_POS = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
];
const EDGE_POS = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
];
const CORNER_SLOTS = [
  [[0, 1, 0], [1, 0, 0], [0, 0, 1]], [[0, 1, 0], [0, 0, 1], [-1, 0, 0]],
  [[0, 1, 0], [-1, 0, 0], [0, 0, -1]], [[0, 1, 0], [0, 0, -1], [1, 0, 0]],
  [[0, -1, 0], [0, 0, 1], [1, 0, 0]], [[0, -1, 0], [-1, 0, 0], [0, 0, 1]],
  [[0, -1, 0], [0, 0, -1], [-1, 0, 0]], [[0, -1, 0], [1, 0, 0], [0, 0, -1]],
];
const EDGE_SLOTS = [
  [[0, 1, 0], [1, 0, 0]], [[0, 1, 0], [0, 0, 1]], [[0, 1, 0], [-1, 0, 0]], [[0, 1, 0], [0, 0, -1]],
  [[0, -1, 0], [1, 0, 0]], [[0, -1, 0], [0, 0, 1]], [[0, -1, 0], [-1, 0, 0]], [[0, -1, 0], [0, 0, -1]],
  [[0, 0, 1], [1, 0, 0]], [[0, 0, 1], [-1, 0, 0]], [[0, 0, -1], [-1, 0, 0]], [[0, 0, -1], [1, 0, 0]],
];
function faceOfNormal(n) {
  if (n[1] === 1) return 'U';
  if (n[1] === -1) return 'D';
  if (n[0] === 1) return 'R';
  if (n[0] === -1) return 'L';
  if (n[2] === 1) return 'F';
  return 'B';
}
// Index of a facelet in the 54-letter string (faces U R F D L B, row by row
// as the net in the checker's header reads them).
function faceletIndex(pos, n) {
  const [x, y, z] = pos;
  if (n[1] === 1) return (z + 1) * 3 + (x + 1);            // U
  if (n[0] === 1) return 9 + (1 - y) * 3 + (1 - z);        // R
  if (n[2] === 1) return 18 + (1 - y) * 3 + (x + 1);       // F
  if (n[1] === -1) return 27 + (1 - z) * 3 + (x + 1);      // D
  if (n[0] === -1) return 36 + (1 - y) * 3 + (z + 1);      // L
  return 45 + (1 - y) * 3 + (1 - x);                       // B
}
const posKey = (p) => (p[0] + 1) + 3 * (p[1] + 1) + 9 * (p[2] + 1);
const CORNER_AT = new Map(CORNER_POS.map((p, i) => [posKey(p), i]));
const EDGE_AT = new Map(EDGE_POS.map((p, i) => [posKey(p), i]));

/* A geometric cube state: at each position, the cubie sitting there and the
   current normals of that cubie's stickers, in the cubie's home-slot order. */
function solvedGeo() {
  return {
    cCub: CORNER_POS.map((_, i) => i),
    cNrm: CORNER_POS.map((_, i) => CORNER_SLOTS[i].map((v) => v.slice())),
    eCub: EDGE_POS.map((_, i) => i),
    eNrm: EDGE_POS.map((_, i) => EDGE_SLOTS[i].map((v) => v.slice())),
  };
}
// Clockwise quarter turns seen from outside the turned face, as rotations of
// (position, normal) vectors: [axis, layer value, rotate].
const FACE_ROT = [
  [1, 1, (v) => [-v[2], v[1], v[0]]],    // U
  [0, 1, (v) => [v[0], v[2], -v[1]]],    // R
  [2, 1, (v) => [v[1], -v[0], v[2]]],    // F
  [1, -1, (v) => [v[2], v[1], -v[0]]],   // D
  [0, -1, (v) => [v[0], -v[2], v[1]]],   // L
  [2, -1, (v) => [-v[1], v[0], v[2]]],   // B
];
function geoTurn(g, face) {
  const [axis, layer, rot] = FACE_ROT[face];
  const out = { cCub: new Array(8), cNrm: new Array(8), eCub: new Array(12), eNrm: new Array(12) };
  for (let i = 0; i < 8; i++) {
    const p = CORNER_POS[i];
    if (p[axis] !== layer) { out.cCub[i] = g.cCub[i]; out.cNrm[i] = g.cNrm[i]; continue; }
    const j = CORNER_AT.get(posKey(rot(p)));
    out.cCub[j] = g.cCub[i];
    out.cNrm[j] = g.cNrm[i].map(rot);
  }
  for (let i = 0; i < 12; i++) {
    const p = EDGE_POS[i];
    if (p[axis] !== layer) { out.eCub[i] = g.eCub[i]; out.eNrm[i] = g.eNrm[i]; continue; }
    const j = EDGE_AT.get(posKey(rot(p)));
    out.eCub[j] = g.eCub[i];
    out.eNrm[j] = g.eNrm[i].map(rot);
  }
  return out;
}
function slotIndexOf(slots, normal) {
  for (let s = 0; s < slots.length; s++) {
    const v = slots[s];
    if (v[0] === normal[0] && v[1] === normal[1] && v[2] === normal[2]) return s;
  }
  return -1;
}
/* Read a geometric state off as a cubie move/state in the multiply
   convention: cp[to] is the cubie now at `to`, co[to] the slot its reference
   sticker points along, and likewise for edges. */
function geoToCubie(g) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = g.cCub[i];
    co[i] = slotIndexOf(CORNER_SLOTS[i], g.cNrm[i][0]);
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = g.eCub[i];
    eo[i] = slotIndexOf(EDGE_SLOTS[i], g.eNrm[i][0]);
  }
  return { cp, co, ep, eo };
}
/* The six basic quarter turns as cubie moves, derived from the geometry. */
const BASIC = FACE_ROT.map((_, f) => geoToCubie(geoTurn(solvedGeo(), f)));
function composeMove(a, b) {
  // The move that applies a first, then b.
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = a.cp[b.cp[i]]; co[i] = (a.co[b.cp[i]] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = a.ep[b.ep[i]]; eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2; }
  return { cp, co, ep, eo };
}
/* All 18 moves: index = face * 3 + power (0 quarter, 1 half, 2 counter). */
const MOVES = [];
for (let f = 0; f < 6; f++) {
  const q = BASIC[f];
  const h = composeMove(q, q);
  const c = composeMove(h, q);
  MOVES.push(q, h, c);
}
const MOVE_NAME = [];
for (let f = 0; f < 6; f++) for (let p = 0; p < 3; p++) MOVE_NAME.push('URFDLB'[f] + ['', '2', "'"][p]);
const moveFace = (m) => (m / 3) | 0;
const invMove = (m) => moveFace(m) * 3 + (m % 3 === 1 ? 1 : 2 - (m % 3));
/* Canonical sequence rule (the same one the instance generator draws with):
   never the same face twice running, and opposite faces only in the order
   U before D, R before L, F before B. Any solution has an equal-length
   canonical form, so searches may restrict to canonical sequences. */
function allowedAfter(prevFace, face) {
  return prevFace < 0 || (face !== prevFace && face !== prevFace - 3);
}

/* ================= cubie states ================= */
function applyMoveTo(st, m) {
  const mv = MOVES[m];
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = st.cp[mv.cp[i]]; co[i] = (st.co[mv.cp[i]] + mv.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = st.ep[mv.ep[i]]; eo[i] = (st.eo[mv.ep[i]] + mv.eo[i]) % 2; }
  return { cp, co, ep, eo };
}
function inverseCubie(st) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[st.cp[i]] = i; co[st.cp[i]] = (3 - st.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[st.ep[i]] = i; eo[st.ep[i]] = st.eo[i]; }
  return { cp, co, ep, eo };
}
function isSolvedCubie(st) {
  for (let i = 0; i < 8; i++) if (st.cp[i] !== i || st.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (st.ep[i] !== i || st.eo[i] !== 0) return false;
  return true;
}
/* Parse a 54-letter facelet string into a cubie state, or null. */
const CORNER_BY_COLORS = new Map();
for (let c = 0; c < 8; c++) {
  CORNER_BY_COLORS.set(CORNER_SLOTS[c].map(faceOfNormal).sort().join(''), c);
}
const EDGE_BY_COLORS = new Map();
for (let e = 0; e < 12; e++) {
  EDGE_BY_COLORS.set(EDGE_SLOTS[e].map(faceOfNormal).sort().join(''), e);
}
function parseFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    const letters = CORNER_SLOTS[i].map((n) => s[faceletIndex(CORNER_POS[i], n)]);
    const c = CORNER_BY_COLORS.get(letters.slice().sort().join(''));
    if (c === undefined || seenC.has(c)) return null;
    seenC.add(c);
    cp[i] = c;
    co[i] = letters.indexOf(faceOfNormal(CORNER_SLOTS[c][0]));
  }
  for (let i = 0; i < 12; i++) {
    const letters = EDGE_SLOTS[i].map((n) => s[faceletIndex(EDGE_POS[i], n)]);
    const e = EDGE_BY_COLORS.get(letters.slice().sort().join(''));
    if (e === undefined || seenE.has(e)) return null;
    seenE.add(e);
    ep[i] = e;
    eo[i] = letters.indexOf(faceOfNormal(EDGE_SLOTS[e][0]));
  }
  let twistSum = 0, flipSum = 0;
  for (const v of co) twistSum += v;
  for (const v of eo) flipSum += v;
  if (twistSum % 3 !== 0 || flipSum % 2 !== 0) return null;
  const parity = (perm) => {
    let p = 0;
    for (let i = 0; i < perm.length; i++) for (let j = i + 1; j < perm.length; j++) if (perm[j] < perm[i]) p ^= 1;
    return p;
  };
  if (parity(cp) !== parity(ep)) return null;
  return { cp, co, ep, eo };
}
function toFacelets(st) {
  const out = new Array(54).fill('?');
  for (let f = 0; f < 6; f++) out[faceletIndex([0, 0, 0], [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]][f])] = 'URFDLB'[f];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) {
      out[faceletIndex(CORNER_POS[i], CORNER_SLOTS[i][(n + st.co[i]) % 3])] = faceOfNormal(CORNER_SLOTS[st.cp[i]][n]);
    }
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) {
      out[faceletIndex(EDGE_POS[i], EDGE_SLOTS[i][(n + st.eo[i]) % 2])] = faceOfNormal(EDGE_SLOTS[st.ep[i]][n]);
    }
  }
  return out.join('');
}

/* ================= coordinates =================
   twist: orientations of the first 7 corners, base 3 (0..2186)
   flip: orientations of the first 11 edges, base 2 (0..2047)
   slice: which 4 of the 12 edge positions hold the slice edges (0..494);
          494 is the home combination (positions 8..11)
   cperm: permutation of the 8 corners (0..40319)
   eperm: permutation of the 8 U/D edges, defined inside the phase-2 subgroup
   ssort: order of the 4 slice edges in their positions, inside the subgroup */
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM = [];
for (let n = 0; n < 13; n++) {
  BINOM.push([]);
  for (let k = 0; k < 13; k++) {
    BINOM[n].push(k === 0 ? 1 : k > n ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]);
  }
}
const SLICE_HOME = 494;
function getTwist(st) { let v = 0; for (let i = 0; i < 7; i++) v = v * 3 + st.co[i]; return v; }
function getFlip(st) { let v = 0; for (let i = 0; i < 11; i++) v = v * 2 + st.eo[i]; return v; }
function getSlice(st) {
  let rank = 0, seen = 0;
  for (let i = 0; i < 12; i++) {
    if (st.ep[i] >= 8) { seen++; rank += BINOM[i][seen]; }
  }
  return rank;
}
function permRank(p) {
  let rank = 0;
  for (let i = 0; i < p.length - 1; i++) {
    let smaller = 0;
    for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) smaller++;
    rank += smaller * FACT[p.length - 1 - i];
  }
  return rank;
}
function getCperm(st) { return permRank(st.cp); }
function getEperm(st) { return permRank(st.ep.slice(0, 8)); }
function getSsort(st) { return permRank(st.ep.slice(8).map((e) => e - 8)); }
function permUnrank(rank, items) {
  const pool = items.slice();
  const out = [];
  for (let i = items.length - 1; i >= 0; i--) {
    const k = (rank / FACT[i]) | 0;
    rank -= k * FACT[i];
    out.push(pool.splice(k, 1)[0]);
  }
  return out;
}
function blankCubie() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}
function setTwist(v) {
  const st = blankCubie();
  let sum = 0;
  for (let i = 6; i >= 0; i--) { st.co[i] = v % 3; sum += st.co[i]; v = (v / 3) | 0; }
  st.co[7] = (3 - (sum % 3)) % 3;
  return st;
}
function setFlip(v) {
  const st = blankCubie();
  let sum = 0;
  for (let i = 10; i >= 0; i--) { st.eo[i] = v % 2; sum += st.eo[i]; v = (v / 2) | 0; }
  st.eo[11] = sum % 2;
  return st;
}
function setSlice(rank) {
  const st = blankCubie();
  const qs = [];
  let r = rank;
  for (let k = 4; k >= 1; k--) {
    let q = k - 1;
    while (BINOM[q + 1][k] <= r) q++;
    qs.unshift(q);
    r -= BINOM[q][k];
  }
  const inSlice = new Set(qs);
  let sliceEdge = 8, otherEdge = 0;
  for (let i = 0; i < 12; i++) st.ep[i] = inSlice.has(i) ? sliceEdge++ : otherEdge++;
  return st;
}
function setCperm(rank) { const st = blankCubie(); st.cp = permUnrank(rank, [0, 1, 2, 3, 4, 5, 6, 7]); return st; }
function setEperm(rank) {
  const st = blankCubie();
  const p = permUnrank(rank, [0, 1, 2, 3, 4, 5, 6, 7]);
  for (let i = 0; i < 8; i++) st.ep[i] = p[i];
  return st;
}
function setSsort(rank) {
  const st = blankCubie();
  const p = permUnrank(rank, [0, 1, 2, 3]);
  for (let j = 0; j < 4; j++) st.ep[8 + j] = 8 + p[j];
  return st;
}
/* Coordinate move tables: coordTable(size, set, get) gives, for every
   coordinate value and every one of the 18 moves, the coordinate after it. */
function coordTable(size, set, get) {
  const tab = new Uint16Array(size * 18);
  for (let v = 0; v < size; v++) {
    const st = set(v);
    for (let m = 0; m < 18; m++) tab[v * 18 + m] = get(applyMoveTo(st, m));
  }
  return tab;
}
const twistMove = coordTable(2187, setTwist, getTwist);
const flipMove = coordTable(2048, setFlip, getFlip);
const sliceMove = coordTable(495, setSlice, getSlice);
const cpermMove = coordTable(40320, setCperm, getCperm);
/* Phase-2 subgroup moves: <U, D, F2, R2, L2, B2>. */
const G1 = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const epermMove = new Uint16Array(40320 * 10);
const ssortMove = new Uint16Array(24 * 10);
for (let v = 0; v < 40320; v++) {
  const st = setEperm(v);
  for (let k = 0; k < 10; k++) epermMove[v * 10 + k] = getEperm(applyMoveTo(st, G1[k]));
}
for (let v = 0; v < 24; v++) {
  const st = setSsort(v);
  for (let k = 0; k < 10; k++) ssortMove[v * 10 + k] = getSsort(applyMoveTo(st, G1[k]));
}

/* ================= pruning tables (breadth-first from the goal) ================= */
const ALL_MOVES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const G1_KEYS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
function bfsPrune2(n1, n2, tab1, stride1, idx1, tab2, stride2, idx2, goal) {
  const dist = new Uint8Array(n1 * n2).fill(255);
  const queue = new Int32Array(n1 * n2);
  let qh = 0, qt = 0;
  dist[goal] = 0;
  queue[qt++] = goal;
  while (qh < qt) {
    const cur = queue[qh++];
    const a = (cur / n2) | 0, b = cur - a * n2;
    const d = dist[cur] + 1;
    const base1 = a * stride1, base2 = b * stride2;
    for (let k = 0; k < idx1.length; k++) {
      const ni = tab1[base1 + idx1[k]] * n2 + tab2[base2 + idx2[k]];
      if (dist[ni] === 255) { dist[ni] = d; queue[qt++] = ni; }
    }
  }
  return dist;
}
function bfsPrune1(n, tab, stride, idx, goal) {
  const dist = new Uint8Array(n).fill(255);
  const queue = new Int32Array(n);
  let qh = 0, qt = 0;
  dist[goal] = 0;
  queue[qt++] = goal;
  while (qh < qt) {
    const cur = queue[qh++];
    const d = dist[cur] + 1;
    const base = cur * stride;
    for (let k = 0; k < idx.length; k++) {
      const ni = tab[base + idx[k]];
      if (dist[ni] === 255) { dist[ni] = d; queue[qt++] = ni; }
    }
  }
  return dist;
}
/* Distance to (twist solved, slice edges home) and to (flip solved, slice
   edges home): the phase-1 heuristics, admissible for the whole cube. */
const pruneTS = bfsPrune2(2187, 495, twistMove, 18, ALL_MOVES, sliceMove, 18, ALL_MOVES, SLICE_HOME);
const pruneFS = bfsPrune2(2048, 495, flipMove, 18, ALL_MOVES, sliceMove, 18, ALL_MOVES, SLICE_HOME);
/* Distance to solved corner permutation: admissible for the whole cube. */
const pruneCP = bfsPrune1(40320, cpermMove, 18, ALL_MOVES, 0);
/* Phase-2 heuristics inside the subgroup. */
const pruneCPS = bfsPrune2(40320, 24, cpermMove, 18, G1, ssortMove, 10, G1_KEYS, 0);
const pruneEPS = bfsPrune2(40320, 24, epermMove, 10, G1_KEYS, ssortMove, 10, G1_KEYS, 0);
const hPhase1 = (tw, fl, sl) => Math.max(pruneTS[tw * 495 + sl], pruneFS[fl * 495 + sl]);
const hPhase2 = (cpm, epm, ss) => Math.max(pruneCPS[cpm * 24 + ss], pruneEPS[epm * 24 + ss], pruneCP[cpm]);

/* ================= two-phase search ================= */
function phase2Dfs(cpm, epm, ss, rem, prevFace, ctx, stack) {
  if (cpm === 0 && epm === 0 && ss === 0) return true;
  if (rem === 0 || ctx.stop) return false;
  if (hPhase2(cpm, epm, ss) > rem) return false;
  if (++ctx.nodes > ctx.budget) { ctx.stop = true; return false; }
  for (let k = 0; k < 10; k++) {
    const m = G1[k], f = moveFace(m);
    if (!allowedAfter(prevFace, f)) continue;
    stack.push(m);
    if (phase2Dfs(cpermMove[cpm * 18 + m], epermMove[epm * 10 + k], ssortMove[ss * 10 + k], rem - 1, f, ctx, stack)) return true;
    stack.pop();
    if (ctx.stop) return false;
  }
  return false;
}
function phase2Search(cpm, epm, ss, maxLen, ctx) {
  const stack = [];
  for (let limit = hPhase2(cpm, epm, ss); limit <= maxLen; limit++) {
    stack.length = 0;
    if (phase2Dfs(cpm, epm, ss, limit, -1, ctx, stack)) return stack.slice();
    if (ctx.stop) return null;
  }
  return null;
}
function phase1Dfs(tw, fl, sl, depth, target, prevFace, ctx, stack, out) {
  if (ctx.stop || out.length >= ctx.solCap || ctx.nodes > ctx.softBudget) return;
  if (depth === target) {
    if (tw === 0 && fl === 0 && sl === SLICE_HOME) out.push(stack.slice());
    return;
  }
  if (depth + hPhase1(tw, fl, sl) > target) return;
  if (++ctx.nodes > ctx.budget) { ctx.stop = true; return; }
  for (let m = 0; m < 18; m++) {
    const f = moveFace(m);
    if (!allowedAfter(prevFace, f)) continue;
    stack.push(m);
    phase1Dfs(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], depth + 1, target, f, ctx, stack, out);
    stack.pop();
    if (ctx.stop || out.length >= ctx.solCap || ctx.nodes > ctx.softBudget) return;
  }
}
/* Kociemba two-phase with iterative deepening on the phase-1 length and a
   shared node budget. At each phase-1 length the prefixes are collected,
   ranked by their phase-2 lower bound, and finished in that order with a
   phase-2 search capped to beat the best total so far. */
function twoPhase(cubie, budget) {
  const ctx = { nodes: 0, budget, stop: false, solCap: 1200, softBudget: 0 };
  const tw0 = getTwist(cubie), fl0 = getFlip(cubie), sl0 = getSlice(cubie);
  let best = null;
  for (let d1 = hPhase1(tw0, fl0, sl0); d1 <= 14; d1++) {
    if (ctx.stop || (best && d1 >= best.length)) break;
    ctx.softBudget = Math.min(budget, ctx.nodes + 500000);
    const prefixes = [];
    phase1Dfs(tw0, fl0, sl0, 0, d1, -1, ctx, [], prefixes);
    const ranked = [];
    for (const s1 of prefixes) {
      let st = cubie;
      for (const m of s1) st = applyMoveTo(st, m);
      const cpm = getCperm(st), epm = getEperm(st), ss = getSsort(st);
      ranked.push({ s1, cpm, epm, ss, lb: hPhase2(cpm, epm, ss) });
    }
    ranked.sort((a, b) => a.lb - b.lb);
    let attempts = 0;
    for (const r of ranked) {
      if (ctx.stop || attempts >= 60) break;
      const cap = best ? best.length - d1 - 1 : 23 - d1;
      if (cap < r.lb) continue;
      attempts++;
      const s2 = phase2Search(r.cpm, r.epm, r.ss, Math.min(cap, 20), ctx);
      if (s2 && (!best || d1 + s2.length < best.length)) best = r.s1.concat(s2);
    }
  }
  twoPhase.lastNodes = ctx.nodes;
  return best;
}

/* ================= views: inverse cube and axis rotations ================= */
const FACELET_PN = new Array(54);
for (let i = 0; i < 8; i++) for (let s = 0; s < 3; s++) FACELET_PN[faceletIndex(CORNER_POS[i], CORNER_SLOTS[i][s])] = [CORNER_POS[i], CORNER_SLOTS[i][s]];
for (let i = 0; i < 12; i++) for (let s = 0; s < 2; s++) FACELET_PN[faceletIndex(EDGE_POS[i], EDGE_SLOTS[i][s])] = [EDGE_POS[i], EDGE_SLOTS[i][s]];
for (let f = 0; f < 6; f++) {
  const n = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]][f];
  FACELET_PN[faceletIndex([0, 0, 0], n)] = [[0, 0, 0], n];
}
const NORMAL_OF_FACE = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function faceOfNormalVec(n) {
  for (let f = 0; f < 6; f++) {
    const v = NORMAL_OF_FACE[f];
    if (v[0] === n[0] && v[1] === n[1] && v[2] === n[2]) return f;
  }
  return -1;
}
function rotateFaceletString(s, rot) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) {
    const [p, n] = FACELET_PN[i];
    out[faceletIndex(rot(p), rot(n))] = s[i];
  }
  return out.join('');
}
/* A move made in a rotated frame is the move of the face the inverse
   rotation sends its face to, with the same power. */
function rotatedMoveMap(rotInv) {
  const map = new Array(18);
  for (let m = 0; m < 18; m++) {
    map[m] = faceOfNormalVec(rotInv(NORMAL_OF_FACE[moveFace(m)])) * 3 + (m % 3);
  }
  return map;
}
const ROT_X = (v) => [v[0], v[2], -v[1]];       // sends the F axis to U
const ROT_X_INV = (v) => [v[0], -v[2], v[1]];
const ROT_Z = (v) => [-v[1], v[0], v[2]];       // sends the R axis to U
const ROT_Z_INV = (v) => [v[1], -v[0], v[2]];

function solveWithViews(cubie, facelets, budgets) {
  let best = null;
  const consider = (moves) => {
    if (moves && (!best || moves.length < best.length)) best = moves;
  };
  consider(twoPhase(cubie, budgets[0]));
  if (best && best.length <= 17) return best;
  const inv = inverseCubie(cubie);
  const invSol = twoPhase(inv, budgets[1]);
  if (invSol) consider(invSol.slice().reverse().map(invMove));
  if (best && best.length <= 17) return best;
  const views = [
    [ROT_X, ROT_X_INV, budgets[2], false],
    [ROT_Z, ROT_Z_INV, budgets[3], false],
    [ROT_X, ROT_X_INV, budgets[4], true],
    [ROT_Z, ROT_Z_INV, budgets[5], true],
  ];
  for (const [rot, rotInv, budget, useInv] of views) {
    const rc = parseFacelets(rotateFaceletString(facelets, rot));
    if (!rc) continue;
    const target = useInv ? inverseCubie(rc) : rc;
    const sol = twoPhase(target, budget);
    if (sol) {
      const mapped = useInv ? sol.slice().reverse().map(invMove) : sol;
      const map = rotatedMoveMap(rotInv);
      consider(mapped.map((m) => map[m]));
    }
    if (best && best.length <= 17) break;
  }
  return best;
}

/* ================= IDA* optimal search =================
   State: the four table coordinates plus the edge permutation array (the
   coordinates pin down corners and orientations completely, so the goal
   test is: heuristic zero and edges home). Bounded by node counts only. */
const idaEp = new Int8Array(12);
const idaEpScratch = new Int8Array(12);
function idaDfs(tw, fl, sl, cpm, rem, prevFace, ctx, stack) {
  const ts = pruneTS[tw * 495 + sl], fs = pruneFS[fl * 495 + sl], cp = pruneCP[cpm];
  const h = ts > fs ? (ts > cp ? ts : cp) : (fs > cp ? fs : cp);
  if (h > rem) return false;
  if (h === 0) {
    let solved = true;
    for (let i = 0; i < 12; i++) if (idaEp[i] !== i) { solved = false; break; }
    if (solved) return true;
  }
  if (rem === 0) return false;
  if (++ctx.nodes > ctx.budget) { ctx.stop = true; return false; }
  for (let m = 0; m < 18; m++) {
    const f = moveFace(m);
    if (!allowedAfter(prevFace, f)) continue;
    const mv = MOVES[m];
    for (let i = 0; i < 12; i++) idaEpScratch[i] = idaEp[mv.ep[i]];
    idaEp.set(idaEpScratch);
    stack.push(m);
    if (idaDfs(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], cpermMove[cpm * 18 + m], rem - 1, f, ctx, stack)) return true;
    stack.pop();
    const imv = MOVES[invMove(m)];
    for (let i = 0; i < 12; i++) idaEpScratch[i] = idaEp[imv.ep[i]];
    idaEp.set(idaEpScratch);
    if (ctx.stop) return false;
  }
  return false;
}
/* Search limits from startLimit up to maxLen. Returns { moves, exhausted }
   where exhausted is the highest limit proven to hold no solution. */
function idaSolve(cubie, maxLen, budget, startLimit) {
  for (let i = 0; i < 12; i++) idaEp[i] = cubie.ep[i];
  const tw = getTwist(cubie), fl = getFlip(cubie), sl = getSlice(cubie), cpm = getCperm(cubie);
  const ctx = { nodes: 0, budget, stop: false };
  const h0 = Math.max(pruneTS[tw * 495 + sl], pruneFS[fl * 495 + sl], pruneCP[cpm]);
  let exhausted = h0 - 1;
  const stack = [];
  for (let limit = Math.max(h0, startLimit); limit <= maxLen; limit++) {
    stack.length = 0;
    if (idaDfs(tw, fl, sl, cpm, limit, -1, ctx, stack)) {
      return { moves: stack.slice(), exhausted, nodes: ctx.nodes };
    }
    if (ctx.stop) return { moves: null, exhausted, nodes: ctx.nodes };
    exhausted = limit;
  }
  return { moves: null, exhausted, nodes: ctx.nodes };
}

/* ================= driver ================= */
function simplify(moves) {
  const out = [];
  for (const m of moves) {
    const f = moveFace(m);
    if (out.length && moveFace(out[out.length - 1]) === f) {
      const prev = out.pop();
      const total = ((prev % 3 + 1) + (m % 3 + 1)) % 4;
      if (total === 1) out.push(f * 3);
      else if (total === 2) out.push(f * 3 + 1);
      else if (total === 3) out.push(f * 3 + 2);
    } else {
      out.push(m);
    }
  }
  return out;
}
/* Window-splice polish: any window of w moves in a solution is a cube state
   of optimal length at most w, shallow enough for IDA* to re-solve. Replacing
   a window by a shorter equivalent sequence shortens the whole solution. */
function windowState(best, i, w) {
  let seg = blankCubie();
  for (let j = i; j < i + w; j++) seg = applyMoveTo(seg, best[j]);
  return inverseCubie(seg);
}
function polish(solution, budget) {
  let best = solution.slice();
  // Stage 1: large windows (11..15 moves) re-solved with the two-phase
  // search, which is fast and attacks the slack around the phase junction.
  let tpCalls = 0;
  let improvedTp = true;
  while (improvedTp && tpCalls < 16) {
    improvedTp = false;
    for (let w = Math.min(15, best.length); w >= 11 && !improvedTp; w--) {
      for (let i = 0; i + w <= best.length; i++) {
        if (tpCalls >= 16) break;
        tpCalls++;
        const s = twoPhase(windowState(best, i, w), 70000);
        if (s && s.length < w) {
          best = best.slice(0, i).concat(s, best.slice(i + w));
          improvedTp = true;
          break;
        }
      }
    }
    best = simplify(best);
  }
  // Stage 2: smaller windows (6..10) re-solved optimally with IDA*.
  const ctx = { spent: 0 };
  let improved = true;
  while (improved && ctx.spent < budget) {
    improved = false;
    for (let w = Math.min(10, best.length); w >= 6 && !improved; w--) {
      for (let i = 0; i + w <= best.length; i++) {
        if (ctx.spent >= budget) break;
        let seg = blankCubie();
        for (let j = i; j < i + w; j++) seg = applyMoveTo(seg, best[j]);
        // A replacement window must compose to the same transform as the
        // window itself, so solve the window state's inverse cube.
        const r = idaSolve(inverseCubie(seg), w - 1, Math.min(150000, budget - ctx.spent), 0);
        ctx.spent += r.nodes;
        if (r.moves && r.moves.length < w) {
          best = best.slice(0, i).concat(r.moves, best.slice(i + w));
          improved = true;
          break;
        }
      }
    }
    best = simplify(best);
  }
  return best;
}
const TP_BUDGETS = [1200000, 1000000, 800000, 800000, 600000, 600000];
const POLISH_BUDGET = 450000;
function solveInstance(facelets) {
  const cubie = parseFacelets(facelets);
  if (!cubie) return '';
  if (isSolvedCubie(cubie)) return '';
  let best = solveWithViews(cubie, facelets, TP_BUDGETS);
  if (!best) best = twoPhase(cubie, 3000000);
  if (!best) return '';
  best = polish(simplify(best), POLISH_BUDGET);
  // Final safety: replay the answer; if anything above went wrong, fall back
  // to the plain single-view two-phase result rather than answer falsely.
  let check = cubie;
  for (const m of best) check = applyMoveTo(check, m);
  if (!isSolvedCubie(check)) {
    best = twoPhase(cubie, 3000000);
    if (!best) return '';
    best = simplify(best);
  }
  return best.map((m) => MOVE_NAME[m]).join(' ');
}

if (!process.env.MAKEFUN_SOLVER_LIB) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    let answer = '';
    try {
      answer = solveInstance(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    } catch {
      answer = '';
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), answer ? answer + '\n' : '\n');
  }
}

export const __internals = {
  BASIC, MOVES, MOVE_NAME, parseFacelets, toFacelets, applyMoveTo, inverseCubie,
  isSolvedCubie, getTwist, getFlip, getSlice, getCperm, getEperm, getSsort,
  pruneTS, pruneFS, pruneCP, pruneCPS, pruneEPS, twoPhase, idaSolve, solveInstance, simplify,
};
