"""Decentralized high-order CBF-QP for acceleration-controlled planar robots.

The local solver projects the nominal action onto the intersection of half
planes and a hard actuation box. Infeasible CBF rows alone may be relaxed.
"""
import jax
import jax.numpy as jnp

from ..env.los_lidar_env import MAX_NBR_SLOTS

DEFAULT_DEC_CBF_ALPHA = 10.0  # Outer gain selected on scenario_study.cbf_pilot.
INNER_GAIN = 10.0
NOMINAL_PD = (.35, .45)


def dot(x, y):
    return jnp.sum(x*y, axis=-1)


def project_qp(ref, a, b, lower, upper):
    """Minimize ||u-ref||² with A u >= b and lower <= u <= upper.

    In 2-D a non-interior optimum lies on a boundary line. Intersect each
    line with every other half-plane, then project onto its feasible interval.
    Minimize common nonnegative CBF slack first, to bisection tolerance.
    """
    box = jnp.concatenate((jnp.eye(2), -jnp.eye(2)))
    rows = jnp.concatenate((a, box))
    rhs = jnp.concatenate((b, lower, -upper))
    relax = jnp.concatenate((jnp.ones_like(b), jnp.zeros(4)))
    length = jnp.linalg.norm(rows, axis=1)
    valid = length > 1e-8
    normal = rows / jnp.where(valid, length, 1.)[:, None]
    tangent = jnp.stack([-normal[:,1], normal[:,0]], axis=1)
    # Entry (i,j) is the coefficient of line i's scalar parameter in row j.
    slope = dot(tangent[:,None,:], rows[None,:,:])
    offset = dot(normal[:,None,:], rows[None,:,:])
    parallel = (jnp.abs(slope) <= 1e-7) | jnp.eye(len(rows), dtype=bool)
    preferred = dot(tangent, ref)
    clipped = jnp.clip(ref, lower, upper)

    def project(slack):
        h = rhs - slack*relax
        r = h / jnp.where(valid, length, 1.)
        gap = h[None,:] - r[:,None]*offset
        bounds = gap / jnp.where(parallel, 1., slope)
        low = jnp.max(jnp.where((slope > 0) & ~parallel, bounds, -jnp.inf), axis=1)
        high = jnp.min(jnp.where((slope < 0) & ~parallel, bounds, jnp.inf), axis=1)
        ok = valid & (low <= high + 2e-6) & jnp.all(~parallel | (gap <= 2e-6), axis=1)
        t = jnp.clip(preferred, low, high)
        candidates = normal*r[:,None] + tangent*t[:,None]
        costs = jnp.where(ok, dot(candidates-ref, candidates-ref), jnp.inf)
        on_edge = jnp.clip(candidates[jnp.argmin(costs)], lower, upper)
        inside = jnp.all(dot(rows, clipped) >= h-1e-6)
        return jnp.where(inside, clipped, on_edge), inside | jnp.any(ok)

    hard, feasible = project(0.)
    max_slack = jnp.maximum(0., jnp.max(b-dot(a, clipped)))

    def bisect(_, interval):
        lo, hi = interval
        mid = (lo+hi)/2
        _, ok = project(mid)
        return jnp.where(ok, lo, mid), jnp.where(ok, mid, hi)

    def soften(_):
        _, hi = jax.lax.fori_loop(0, 20, bisect, (0., max_slack))
        return project(hi+2e-6)[0]

    u = jax.lax.cond(feasible, lambda _: hard, soften, None)
    residual = jnp.maximum(0., jnp.max(b-dot(a, u)))
    return u, residual


def barrier_rows(cfg, ego, nodes, edges, alpha, alpha0=INNER_GAIN):
    """Return scaled rows A u_i >= b, where physical acceleration is a_max*u_i."""
    v = ego[:2]
    n = min(cfg.num_agents-1, MAX_NBR_SLOTS)
    nbr = nodes[2:2+n]
    edge = edges[2:2+n]
    points = nodes[2+MAX_NBR_SLOTS:]
    seen = (nbr[:,6] > 0) & (nbr[:,8] == 0)
    link = seen & (edge[:,5] > 0)
    ep, ev = edge[:,:2], edge[:,2:4]

    def row(z, vel, radius, active, share=1., sign=1., influence=1., correction=0.):
        # B = sign*(||z||²-radius²); B''+(alpha0+alpha)B'+alpha0*alpha*B >= 0.
        drift = (dot(vel,vel) - correction + (alpha0+alpha)*dot(z,vel)
                 + .5*alpha0*alpha*(dot(z,z)-radius**2))
        a = sign*z*jnp.asarray(influence)[...,None]/radius
        b = -sign*share*drift/(cfg.a_max*radius)
        return jnp.where(active[:,None], a, 0.), jnp.where(active, b, 0.)

    obs = row(-points[:,:2], v, cfg.car_radius+cfg.delta_obs, points[:,7] > 0)
    col = row(-ep, -ev, 2*cfg.car_radius+cfg.delta_col, seen, share=.5)
    dist = row(-ep, -ev, cfg.r_los_max, link, share=.5, sign=-1.)

    # Closest local LiDAR return treated as static. Differentiate the moving
    # projection on an interior segment; assume zero neighbor acceleration
    # only for this local occlusion constraint. Endpoints use point avoidance.
    lam, z = edge[:,7], -edge[:,8:10]
    vel = v + lam[:,None]*ev
    correction = (dot(vel,ep)+dot(z,ev))**2 / jnp.maximum(dot(ep,ep), 1e-10)
    interior = link & (lam > 0.) & (lam < 1.)
    los = row(z, vel, cfg.r_los_thr, interior, influence=1-lam, correction=correction)
    return tuple(jnp.concatenate(parts) for parts in zip(obs, col, dist, los))


def dec_cbf_qp_action(env, graph, alpha=DEFAULT_DEC_CBF_ALPHA):
    """Solve independently from each local graph; no access to simulator state."""
    cfg = env.cfg

    def control(ego, nodes, edges):
        v = ego[:2]
        kp, kd = NOMINAL_PD
        nominal = jnp.clip(kp*ego[2:4] - kd*v, -1., 1.)
        lower = jnp.maximum(-1., (-cfg.v_max-v)/(cfg.dt*cfg.a_max))
        upper = jnp.minimum(1., (cfg.v_max-v)/(cfg.dt*cfg.a_max))
        a, b = barrier_rows(cfg, ego, nodes, edges, alpha)
        return project_qp(nominal, a, b, lower, upper)

    return jax.vmap(control)(graph.ego_feat, graph.node_feat, graph.edge_feat)
