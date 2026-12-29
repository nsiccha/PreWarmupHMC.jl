// The generated entries choose the rows, draw order, thinning and checks.
// Apply their one-based indices to the bindings' column-major buffers.
export function applyHistory(s, h) {
  const d = s.KS.rows, rows = s.WX.rows;
  const store = s.KS.data, density = s.KF;
  const live = Array.from(s.kstored, Number);
  const capacity = s.KS.cols / live.length;

  function writeRow(dest, X, G, F, b, stamp, chain) {
    const row = Number(dest) - 1;
    if (row < 0) return;
    for (let k = 0; k < d; ++k) {
      s.WX.data[row + k * rows] = X.data[b * d + k];
      s.WGX.data[row + k * rows] = G.data[b * d + k];
    }
    s.WLP[row] = F[b];
    s.WS[row] = stamp;
    s.WC[row] = chain;
  }

  if (h.learn_stamp > 0) {
    const slots = h.learn_dest.length / live.length;
    for (let i = 0; i < h.learn_dest.length; ++i) {
      writeRow(h.learn_dest[i], s.LX, s.LGX, s.LLP, i, h.learn_stamp, Math.floor(i / slots) + 1);
    }
  }
  for (let i = 0; i < Number(h.kept_count); ++i) {
    const b = Number(h.order[i]) - 1, chain = Number(h.kept_chain[i]);
    writeRow(h.stream_dest[i], s.g_X, s.g_G, s.g_F, b, 1, chain);
    if (h.compact[i]) {
      for (let c = 0; c < live.length; ++c) {
        const offset = c * capacity;
        live[c] = Math.ceil(live[c] / 2);
        for (let j = 1; j < live[c]; ++j) {
          const from = (offset + 2 * j) * d;
          store.copyWithin((offset + j) * d, from, from + d);
          density[offset + j] = density[offset + 2 * j];
        }
      }
    }
    const col = Number(h.store_dest[i]) - 1;
    if (col >= 0) {
      store.set(s.g_X.data.subarray(b * d, (b + 1) * d), col * d);
      density[col] = s.g_F[b];
      ++live[chain - 1];
    }
  }
}

// Include the run's fixed inputs and settings in record. Only checkpoint
// the returned record, after the coordinator has seen this batch's draws.
export function coordinate(rk, record) {
  const h = rk.online_history({ ...record, rows: BigInt(record.WX.rows), store_columns: BigInt(record.KS.cols) });
  applyHistory(record, h);
  // bindings.mjs copies typed inputs to Wasm, even read-only arrays.
  // Pass small placeholders for histories the kernel will never access.
  const inputs = { ...record, ...h };
  const blank = () => ({ data: new Float64Array(1), rows: 1, cols: 1 });
  if (!h.read_store) {
    inputs.KS = blank();
    inputs.KF = new Float64Array(1);
  }
  if (!h.read_window) {
    inputs.WX = blank();
    inputs.WGX = blank();
    for (const k of ["WS", "WLP", "WC"]) inputs[k] = new Float64Array(1);
  }
  const out = rk.online_coordinate(inputs);
  if (Number(record.phase) < 3 && Number(out.phase) === 3) {
    for (const v of [record.WX.data, record.WGX.data, record.WLP, record.WS, record.WC]) v.fill(0);
  }
  return { ...record, ...out };
}
