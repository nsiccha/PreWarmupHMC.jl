"""Apply PreWarmupHMC's emitted history instructions on the JAX device.

Call coordinate(history_module, coordinate_module, record) for each barrier.
The record contains the fixed inputs as well as the joined group outputs.
Only the seven history buffers are donated. Save a checkpoint before reusing them.
"""

from functools import partial

import jax
from jax import lax
import jax.numpy as jnp


WINDOW = ("WX", "WGX", "WLP", "WS", "WC")
FIELDS = (*WINDOW, "KS", "KF")


@partial(jax.jit, donate_argnums=(0,))
def apply_history(buffers, learn, stream, stored, plan):
    """Update device arrays at the destinations chosen by the emitted entry."""
    wx, wg, lp, stamps, chains, store, density = buffers
    slots = learn[0].shape[1] // stored.size
    capacity = store.shape[1] // stored.size

    def write(window, row, source, b, stamp, chain):
        x, g, f = source

        def put(w):
            a, z, p, t, c = w
            r = row - 1
            return (a.at[r].set(x[:, b]), z.at[r].set(g[:, b]), p.at[r].set(f[b]),
                    t.at[r].set(stamp), c.at[r].set(chain))

        return lax.cond(row > 0, put, lambda w: w, window)

    def learning(i, w):
        return write(w, plan["learn_dest"][i], learn, i, plan["learn_stamp"], i // slots + 1)

    def compact(state):
        ks, kf, live = state
        lengths = (live + 1) // 2

        def move(c, saved):
            offset = c * capacity

            def column(j, saved):
                ks, kf = saved
                return (ks.at[:, offset + j].set(ks[:, offset + 2 * j]),
                        kf.at[offset + j].set(kf[offset + 2 * j]))

            return lax.fori_loop(1, lengths[c], column, saved)

        return (*lax.fori_loop(0, stored.size, move, (ks, kf)), lengths)

    def draw(i, state):
        window, ks, kf, live = state
        b, c = plan["order"][i] - 1, plan["kept_chain"][i]
        window = write(window, plan["stream_dest"][i], stream, b, 1.0, c)
        ks, kf, live = lax.cond(plan["compact"][i], compact, lambda saved: saved, (ks, kf, live))
        dest = plan["store_dest"][i]

        def save(saved):
            ks, kf, live = saved
            return (ks.at[:, dest - 1].set(stream[0][:, b]), kf.at[dest - 1].set(stream[2][b]),
                    live.at[c - 1].add(1))

        ks, kf, live = lax.cond(dest > 0, save, lambda saved: saved, (ks, kf, live))
        return window, ks, kf, live

    n = jnp.where(plan["learn_stamp"] > 0, plan["learn_dest"].size, 0)
    window = lax.fori_loop(0, n, learning, (wx, wg, lp, stamps, chains))
    window, store, density, _ = lax.fori_loop(0, plan["kept_count"], draw, (window, store, density, stored))
    return (*window, store, density)


def coordinate(history, coordinator, record, *, fixed=None):
    """Run a joined barrier with the generated modules. Pass prepared fixed inputs as keywords in fixed."""
    def call(module, data, prepared=None):
        if prepared is None:
            prepared = module.prepare_data(*(data[k] for k in module.DATA)) if hasattr(module, "DATA") else {}
        values = module.transition(*(data[k] for k in module.INPUTS), **prepared)
        return dict(zip(module.OUTPUTS, values, strict=True))

    state = dict(record)
    plan = call(history, dict(state, rows=state["WS"].size, store_columns=state["KS"].shape[1]))
    arrays = apply_history(tuple(state[k] for k in FIELDS), (state["LX"], state["LGX"], state["LLP"]),
                           (state["g_X"], state["g_G"], state["g_F"]), state["kstored"], plan)
    state.update(zip(FIELDS, arrays, strict=True))
    state.update(call(coordinator, {**state, **plan}, fixed))
    if int(record["phase"]) < 3 and int(state["phase"]) == 3:
        for name in WINDOW:
            state[name] = jnp.zeros_like(state[name])
    return state
