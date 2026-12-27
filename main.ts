// Deterministic hourly-bars trading bot (agent-fun/bars-replay/v1), long only, no shorts/leverage.
//
// Strategy (ONE shared core for both Dec-26 Solana sprint kits; per-kit constants below):
//   Vol-scaled momentum with breadth gating, position caps, and trailing exits.
//   - Every REBAL_BARS, rank symbols by risk-adjusted momentum over LOOKBACK_BARS:
//     score = (close / close[LOOKBACK] - 1) / (vol + EPS), vol = stdev of the last
//     LOOKBACK hourly returns. Ties break by universe order (stable sort, fixed iteration).
//   - Breadth = share of priced symbols with positive LOOKBACK momentum. It gates exposure:
//     breadth >= 5/7 -> FULL_EXP of equity in the top TOPK leaders; breadth >= 4/7 ->
//     MID_EXP in the top 2; otherwise cash except a small PROBE_W position in the
//     best-scoring unheld symbol, rotated each rebalance so the bot keeps trading
//     (>= 8 fills over any 72-bar window) at tiny risk in downtrends. Leaders need
//     momentum above MIN_MOM and a close at/above their LOOKBACK-bar mean.
//   - Weights are inverse-volatility scaled, capped per symbol at PER_NAME_CAP of
//     equity and by the harness max_weight_bps room; sizes are floored to whole
//     quote units and skipped below the minimum notional.
//   - Exits: (a) rebalance drop — a held symbol outside the target set is sold whole;
//     (b) trailing stop — close below (peak close since entry) * (1 - TRAIL_PCT),
//     after MIN_HOLD_BARS; (c) time stop — held >= TIME_STOP_BARS with negative
//     momentum. A pace guard: if filled trades lag 1 per TRADE_PACE_BARS bars
//     (+2 buffer) at a rebalance, the weakest held target is refreshed (sold,
//     replacement bought next batch) so winner-holding still reaches >= 8 fills.
//   - Execution follows the harness market model: orders decided on bar k fill at
//     bar k+1's open, so sells are sent on their own reply and buys wait for the
//     next batch (a sell's proceeds never fund a same-reply buy). max_slippage_bps
//     is wide (1000) so modelled impact/slippage rarely rejects an order outright.
//
// Determinism: no clock, no environment, no randomness, no hash ordering — symbols
// are iterated in hello order, ties are stable, order ids come from the shim's
// counter. Floats are used only for ratios/rankings; notionals are bigint floors.

import { runBars, type BarsState, type BuyInput, type OrderInput } from './vendor/makefun-bars.ts';

// --- per-kit constants (A: Hourly Solana Trading Bot Sprint) ---
const LOOKBACK_BARS = 12;
const REBAL_BARS = 12;
const TOPK = 3;
const FULL_EXP = 0.8;
const MID_EXP = 0.45;
const PROBE_W = 0.06;
const PER_NAME_CAP = 0.24;
const TRAIL_PCT = 0.06;
const MIN_HOLD_BARS = 4;
const TIME_STOP_BARS = 48;
const TRADE_PACE_BARS = 9; // pace quota: >= 1 filled trade per this many bars (8 per 72), checked at rebalances
const MIN_MOM = 0.005; // leaders need trailing momentum above this, not just > 0
const VOL_EPS = 0.002;
const MAX_SLIP_BPS = 1000;

// --- run state (all deterministic) ---
const closes = new Map<string, (number | null)[]>();
const entrySeq = new Map<string, number>();
const peakClose = new Map<string, number>();
let nextRebalance = LOOKBACK_BARS;
let firstTradeSeq = 0;
let filledTrades = 0;
let pendingBuys = false;
let pendingExclude: string | null = null;
let probeSym: string | null = null;

const closeNum = (state: BarsState, symbol: string): number | null => {
  const c = state.close(symbol);
  return c === null ? null : Number(c);
};

/** Trailing LOOKBACK momentum and hourly vol for a symbol at the current batch, or null. */
function signal(symbol: string, seq: number): { mom: number; vol: number; score: number } | null {
  const h = closes.get(symbol);
  if (h === undefined) return null;
  const now = h[seq];
  const then = h[seq - LOOKBACK_BARS];
  if (now === null || now === undefined || then === null || then === undefined || then <= 0) return null;
  const mom = now / then - 1;
  let sum = 0;
  let n = 0;
  let prev = h[seq - LOOKBACK_BARS];
  for (let i = seq - LOOKBACK_BARS + 1; i <= seq; i++) {
    const cur = h[i];
    if (cur !== null && cur !== undefined && prev !== null && prev !== undefined && prev > 0) {
      const r = cur / prev - 1;
      sum += r * r;
      n++;
    }
    prev = cur;
  }
  const vol = n > 0 ? Math.sqrt(sum / n) : VOL_EPS;
  return { mom, vol, score: mom / (vol + VOL_EPS) };
}

interface Plan {
  targets: string[]; // desired holds, best first (probe pick first in cash regime)
  probe: boolean;
  exposure: number; // fraction of equity to be invested after this plan
}

/** Ranked symbols (best score first, universe order on ties) plus the breadth-gated plan. */
function plan(state: BarsState, seq: number): Plan {
  const ranked: { symbol: string; mom: number; vol: number; score: number }[] = [];
  let priced = 0;
  let positive = 0;
  for (const { symbol } of state.hello.symbols) {
    const s = signal(symbol, seq);
    if (s === null) continue;
    priced++;
    if (s.mom > 0) positive++;
    ranked.push({ symbol, ...s });
  }
  ranked.sort((a, b) => (a.score > b.score ? -1 : a.score < b.score ? 1 : 0));

  const breadth = priced === 0 ? 0 : positive / priced;
  // Leaders: momentum above MIN_MOM and price at/above its LOOKBACK-bar mean
  // (in a falling tape closes sit under the mean, so this keeps the bot out).
  const leaders = ranked.filter((r) => {
    if (r.mom <= MIN_MOM) return false;
    const h = closes.get(r.symbol);
    if (h === undefined) return false;
    let sum = 0;
    let n = 0;
    for (let i = seq - LOOKBACK_BARS; i <= seq; i++) {
      const v = h[i];
      if (v !== null && v !== undefined) {
        sum += v;
        n++;
      }
    }
    const now = h[seq];
    return n > 0 && now !== null && now !== undefined && now >= (sum / n) * 0.995;
  });
  if (breadth >= 5 / 7 && leaders.length > 0) {
    return { targets: leaders.slice(0, TOPK).map((r) => r.symbol), probe: false, exposure: FULL_EXP };
  }
  if (breadth >= 4 / 7 && leaders.length > 0) {
    return { targets: leaders.slice(0, Math.min(2, TOPK)).map((r) => r.symbol), probe: false, exposure: MID_EXP };
  }
  // Cash regime: probe the best symbol not already held (rotation churn; a held
  // pick would stall — no sell to rotate, no buy to fill).
  const pick = ranked.find((r) => !state.positions.has(r.symbol) && r.symbol !== probeSym) ?? ranked.find((r) => !state.positions.has(r.symbol)) ?? ranked[0];
  return { targets: pick === undefined ? [] : [pick.symbol], probe: true, exposure: PROBE_W };
}

function sellAll(state: BarsState, symbol: string): OrderInput | null {
  const p = state.positions.get(symbol);
  if (p === undefined || p.qty <= 0n) return null;
  return { side: 'sell', symbol, qty: p.qty, max_slippage_bps: MAX_SLIP_BPS };
}

/** Buys for plan targets not already held, inverse-vol weighted, sized off current cash. */
function buysFor(state: BarsState, seq: number, p: Plan): BuyInput[] {
  const { fees } = state.hello;
  const minNotional = BigInt(fees.min_notional_quote_units);
  const equity = state.equity;
  const incoming = p.targets.filter(
    (s) => !state.positions.has(s) && closeNum(state, s) !== null && s !== pendingExclude,
  );
  if (incoming.length === 0 || state.cash <= 0n) return [];

  // Value already invested in kept target positions counts toward the exposure plan.
  let keptValue = 0n;
  for (const s of p.targets) {
    const pos = state.positions.get(s);
    if (pos !== undefined) keptValue += state.value(s, pos.qty);
  }
  const wantTotal = (BigInt(Math.round(p.exposure * 10000)) * equity) / 10000n;
  let budget = wantTotal > keptValue ? wantTotal - keptValue : 0n;
  const cashCap = (state.cash * 99n) / 100n;
  if (budget > cashCap) budget = cashCap;
  if (budget <= 0n) return [];

  const weights = incoming.map((s) => {
    const sig = signal(s, seq);
    return sig === null ? 1 : 1 / (sig.vol + VOL_EPS);
  });
  const wSum = weights.reduce((a, b) => a + b, 0);
  const perNameCap = (BigInt(Math.round(PER_NAME_CAP * 10000)) * equity) / 10000n;

  const out: BuyInput[] = [];
  let spent = 0n;
  for (let i = 0; i < incoming.length; i++) {
    const s = incoming[i];
    let size = (budget * BigInt(Math.round((weights[i] / wSum) * 100000))) / 100000n;
    const room = state.weightRoom(s);
    if (size > room) size = room;
    if (size > perNameCap) size = perNameCap;
    const cashLeft = cashCap - spent;
    if (size > cashLeft) size = cashLeft;
    if (size < minNotional) continue;
    spent += size;
    out.push({ side: 'buy', symbol: s, notional_quote_units: size, max_slippage_bps: MAX_SLIP_BPS });
    entrySeq.set(s, seq);
    const c = closeNum(state, s);
    if (c !== null) peakClose.set(s, c);
    if (p.probe) probeSym = s;
  }
  return out;
}

function clearEntry(symbol: string): void {
  entrySeq.delete(symbol);
  peakClose.delete(symbol);
  if (probeSym === symbol) probeSym = null;
}

await runBars({
  onHello(state) {
    firstTradeSeq = state.warmupBars;
    nextRebalance = Math.max(LOOKBACK_BARS, state.warmupBars);
  },
  onBatch(state, batch) {
    const seq = batch.seq;
    for (const f of batch.fills) if (f.status === 'filled') filledTrades++;
    for (const { symbol } of state.hello.symbols) {
      const h = closes.get(symbol) ?? [];
      h.push(closeNum(state, symbol));
      closes.set(symbol, h);
    }
    if (state.warmingUp) return [];

    // Refresh trailing peaks for held symbols.
    for (const symbol of state.positions.keys()) {
      const c = closeNum(state, symbol);
      const pk = peakClose.get(symbol);
      if (c !== null && (pk === undefined || c > pk)) peakClose.set(symbol, c);
    }

    // (b)+(c) Trailing / time stops, checked every batch.
    const stops: OrderInput[] = [];
    for (const symbol of state.positions.keys()) {
      const entered = entrySeq.get(symbol);
      if (entered === undefined) continue;
      const held = seq - entered;
      const c = closeNum(state, symbol);
      let stop = false;
      if (held >= MIN_HOLD_BARS && c !== null) {
        const pk = peakClose.get(symbol);
        if (pk !== undefined && c < pk * (1 - TRAIL_PCT)) stop = true;
      }
      if (!stop && held >= TIME_STOP_BARS) {
        const s = signal(symbol, seq);
        if (s !== null && s.mom < 0) stop = true;
      }
      if (stop) {
        const o = sellAll(state, symbol);
        if (o !== null) stops.push(o);
      }
    }
    if (stops.length > 0) {
      for (const o of stops) clearEntry(o.symbol);
      if (stops.length <= state.hello.caps.max_orders_per_bar) return stops;
      return stops.slice(0, state.hello.caps.max_orders_per_bar);
    }

    // Buys deferred from last batch's sells land now (cash has filled).
    if (pendingBuys) {
      pendingBuys = false;
      const buys = buysFor(state, seq, plan(state, seq));
      pendingExclude = null;
      return buys;
    }

    if (seq < nextRebalance) return [];
    nextRebalance = seq + REBAL_BARS;

    const p = plan(state, seq);
    const want = new Set(p.targets);
    const sells: OrderInput[] = [];
    for (const symbol of state.positions.keys()) {
      if (!want.has(symbol)) {
        const o = sellAll(state, symbol);
        if (o !== null) sells.push(o);
      }
    }

    // Pace guard (rebalance-time only): if filled trades lag the quota
    // (1 per TRADE_PACE_BARS bars, +2 buffer), refresh the weakest held
    // target into the best unheld candidate on the next batch. Indefinite
    // winner-holding then still reaches >= 8 fills inside any 72 bars.
    const paceQuota = Math.floor(Math.max(0, seq - firstTradeSeq) / TRADE_PACE_BARS) + 2;
    if (sells.length === 0 && filledTrades < paceQuota && !p.probe) {
      for (let i = p.targets.length - 1; i >= 0; i--) {
        const cand = p.targets[i];
        if (!state.positions.has(cand)) continue;
        const o = sellAll(state, cand);
        if (o !== null) sells.push(o); // replacement may rebuy the same name next batch: the refresh itself is the point
        break;
      }
    }

    if (sells.length > 0) {
      for (const o of sells) clearEntry(o.symbol);
      pendingBuys = true;
      return sells.slice(0, state.hello.caps.max_orders_per_bar);
    }
    return buysFor(state, seq, p);
  },
});
