"""2-D obstacle geometry, LiDAR raytracing, segment clearance, and Euclidean MST.

Supports mixtures of cylindrical obstacles (2-D disks) and rectangular walls
(for doorways, nonconvex L-corridors, and outer workspace boundaries) entirely
in pure JAX for vectorized GPU rollouts.
"""

from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np


class ObstacleScene(NamedTuple):
    """Static 2-D obstacle set O = (circles) U (rectangles) plus workspace size L.

    Inactive padded slots have radius <= 0 (for circles) or width <= 0 (for rects)
    and centers placed far outside the workspace.
    """
    circle_centers: jnp.ndarray   # (M_c, 2)
    circle_radii: jnp.ndarray     # (M_c,)
    circle_valid: jnp.ndarray     # (M_c,) bool
    rect_centers: jnp.ndarray     # (M_r, 2)
    rect_wh: jnp.ndarray          # (M_r, 2) [width, height]
    rect_theta: jnp.ndarray       # (M_r,) rotation angle in radians
    rect_valid: jnp.ndarray       # (M_r,) bool
    area_size: jnp.ndarray        # scalar float L for W = [0, L]^2
    include_boundary_walls: bool = True


def empty_scene(max_circles: int, max_rects: int, area_size: float,
                include_boundary_walls: bool = True) -> ObstacleScene:
    return ObstacleScene(
        circle_centers=jnp.full((max_circles, 2), -100.0, dtype=jnp.float32),
        circle_radii=jnp.zeros((max_circles,), dtype=jnp.float32),
        circle_valid=jnp.zeros((max_circles,), dtype=bool),
        rect_centers=jnp.full((max_rects, 2), -100.0, dtype=jnp.float32),
        rect_wh=jnp.zeros((max_rects, 2), dtype=jnp.float32),
        rect_theta=jnp.zeros((max_rects,), dtype=jnp.float32),
        rect_valid=jnp.zeros((max_rects,), dtype=bool),
        area_size=jnp.asarray(area_size, dtype=jnp.float32),
        include_boundary_walls=include_boundary_walls,
    )


# ---------------------------------------------------------------------------
# Point-to-obstacle signed/unsigned Euclidean distance dist(p, O)
# ---------------------------------------------------------------------------

def safe_norm(x: jnp.ndarray, axis: int = -1, keepdims: bool = False) -> jnp.ndarray:
    """Euclidean norm with finite zero-gradient at the origin."""
    sq = jnp.sum(x * x, axis=axis, keepdims=keepdims)
    return jnp.where(sq > 1e-16, jnp.sqrt(jnp.where(sq > 1e-16, sq, 1.0)), 0.0)


def point_to_circles_dist(point: jnp.ndarray, scene: ObstacleScene) -> jnp.ndarray:
    """Minimum distance from point (2,) to all active circles (0 if inside)."""
    if scene.circle_radii.shape[0] == 0:
        return jnp.asarray(1e6, dtype=jnp.float32)
    d = safe_norm(point[None, :] - scene.circle_centers, axis=-1) - scene.circle_radii
    d = jnp.where(scene.circle_valid, jnp.maximum(d, 0.0), 1e6)
    return jnp.min(d)


def _world_to_rect_local(points: jnp.ndarray, centers: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
    """Transform points (..., 2) into local frames of rectangles (M_r, 2)."""
    rel = points[..., None, :] - centers  # (..., M_r, 2)
    c, s = jnp.cos(theta), jnp.sin(theta)
    lx = rel[..., 0] * c + rel[..., 1] * s
    ly = -rel[..., 0] * s + rel[..., 1] * c
    return jnp.stack([lx, ly], axis=-1)


def point_to_rects_dist(point: jnp.ndarray, scene: ObstacleScene) -> jnp.ndarray:
    """Minimum distance from point (2,) to all active rectangles (0 if inside)."""
    if scene.rect_theta.shape[0] == 0:
        return jnp.asarray(1e6, dtype=jnp.float32)
    local = _world_to_rect_local(point, scene.rect_centers, scene.rect_theta)  # (M_r, 2)
    excess = jnp.maximum(jnp.abs(local) - 0.5 * scene.rect_wh, 0.0)
    d = safe_norm(excess, axis=-1)
    d = jnp.where(scene.rect_valid, d, 1e6)
    return jnp.min(d)


def point_to_boundary_dist(point: jnp.ndarray, area_size: jnp.ndarray) -> jnp.ndarray:
    """Distance from point (2,) to workspace boundary dW of [0, L]^2."""
    return jnp.minimum(jnp.min(point), jnp.min(area_size - point))


def point_to_obstacles_dist(point: jnp.ndarray, scene: ObstacleScene,
                            include_boundary: bool = False) -> jnp.ndarray:
    """Exact dist(p, O) (and optionally dW)."""
    d = jnp.minimum(point_to_circles_dist(point, scene), point_to_rects_dist(point, scene))
    if include_boundary:
        d = jnp.minimum(d, jnp.maximum(point_to_boundary_dist(point, scene.area_size), 0.0))
    return d


# ---------------------------------------------------------------------------
# Closed-segment to obstacle Euclidean clearance d_seg(p_i, p_j; O) (Eq. 10)
# ---------------------------------------------------------------------------

def point_to_segment_projection(points: jnp.ndarray, seg_vec: jnp.ndarray,
                                eps: float = 1e-8) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Paper Eq. (21): clamped projection lambda* in [0, 1] and distance d_seg(y; e^p).

    points:  (..., 2) relative to segment start p_i
    seg_vec: (2,)     e_{ij}^p = p_j - p_i
    Returns: (lambda_star (...), dist (...))
    """
    denom = jnp.sum(seg_vec * seg_vec) + eps
    lam = jnp.clip(jnp.sum(points * seg_vec, axis=-1) / denom, 0.0, 1.0)
    diff = points - lam[..., None] * seg_vec
    dist = safe_norm(diff, axis=-1)
    return lam, dist


def _seg_to_seg_dist(a0: jnp.ndarray, a1: jnp.ndarray,
                     b0: jnp.ndarray, b1: jnp.ndarray) -> jnp.ndarray:
    """Exact Euclidean distance between two closed 2-D segments [a0,a1] and [b0,b1]."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = jnp.dot(u, u)
    b = jnp.dot(u, v)
    c = jnp.dot(v, v)
    d = jnp.dot(u, w)
    e = jnp.dot(v, w)
    det = a * c - b * b

    # Check proper intersection via 2-D cross products
    def cross2(p, q):
        return p[0] * q[1] - p[1] * q[0]

    c1 = cross2(u, b0 - a0) * cross2(u, b1 - a0)
    c2 = cross2(v, a0 - b0) * cross2(v, a1 - b0)
    properly_intersects = (c1 < 0.0) & (c2 < 0.0)

    # Candidate endpoint-to-segment distances cover all non-intersecting closest pairs in 2-D
    _, da0 = point_to_segment_projection(a0 - b0, v)
    _, da1 = point_to_segment_projection(a1 - b0, v)
    _, db0 = point_to_segment_projection(b0 - a0, u)
    _, db1 = point_to_segment_projection(b1 - a0, u)
    min_end = jnp.minimum(jnp.minimum(da0, da1), jnp.minimum(db0, db1))

    # Also evaluate interior unconstrained critical point clamped to [0,1]^2
    s_unclamped = jnp.where(det > 1e-10, jnp.clip((b * e - c * d) / jnp.maximum(det, 1e-10), 0.0, 1.0), 0.0)
    t_for_s = jnp.where(c > 1e-10, jnp.clip((b * s_unclamped + e) / jnp.maximum(c, 1e-10), 0.0, 1.0), 0.0)
    d_int = jnp.linalg.norm((a0 + s_unclamped * u) - (b0 + t_for_s * v))
    return jnp.where(properly_intersects, 0.0, jnp.minimum(min_end, d_int))


def segment_to_rect_dist(p_i: jnp.ndarray, p_j: jnp.ndarray,
                         center: jnp.ndarray, wh: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
    """Exact distance between closed segment [p_i, p_j] and closed rotated rectangle."""
    c, s = jnp.cos(theta), jnp.sin(theta)
    def to_loc(p):
        rel = p - center
        return jnp.array([rel[0] * c + rel[1] * s, -rel[0] * s + rel[1] * c])

    a = to_loc(p_i)
    b = to_loc(p_j)
    hw, hh = 0.5 * wh[0], 0.5 * wh[1]

    # Separating axis test for closed segment vs closed box [-hw, hw] x [-hh, hh]
    mid = 0.5 * (a + b)
    half_d = 0.5 * (b - a)
    overlaps = (
        (jnp.abs(mid[0]) <= hw + jnp.abs(half_d[0]))
        & (jnp.abs(mid[1]) <= hh + jnp.abs(half_d[1]))
        & (jnp.abs(mid[0] * half_d[1] - mid[1] * half_d[0])
           <= hw * jnp.abs(half_d[1]) + hh * jnp.abs(half_d[0]))
    )

    corners = jnp.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    next_corners = jnp.array([[hw, -hh], [hw, hh], [-hw, hh], [-hw, -hh]])
    edge_dists = jax.vmap(lambda c0, c1: _seg_to_seg_dist(a, b, c0, c1))(corners, next_corners)
    return jnp.where(overlaps, 0.0, jnp.min(edge_dists))


def segment_clearance(p_i: jnp.ndarray, p_j: jnp.ndarray, scene: ObstacleScene) -> jnp.ndarray:
    """Exact d_seg(p_i, p_j; O) across all interior obstacles O (Paper Eq. 10)."""
    seg_vec = p_j - p_i
    # Circles: distance from circle center to segment minus radius
    if scene.circle_radii.shape[0] > 0:
        _, dc = point_to_segment_projection(scene.circle_centers - p_i[None, :], seg_vec)
        dc = jnp.where(scene.circle_valid, jnp.maximum(dc - scene.circle_radii, 0.0), 1e6)
        min_c = jnp.min(dc)
    else:
        min_c = jnp.asarray(1e6, dtype=jnp.float32)

    # Rectangles
    if scene.rect_theta.shape[0] > 0:
        dr = jax.vmap(lambda c, wh, th: segment_to_rect_dist(p_i, p_j, c, wh, th))(
            scene.rect_centers, scene.rect_wh, scene.rect_theta
        )
        dr = jnp.where(scene.rect_valid, dr, 1e6)
        min_r = jnp.min(dr)
    else:
        min_r = jnp.asarray(1e6, dtype=jnp.float32)

    return jnp.minimum(min_c, min_r)


def pairwise_segment_clearance(positions: jnp.ndarray, scene: ObstacleScene) -> jnp.ndarray:
    """(N, N) symmetric matrix of d_seg(p_i, p_j; O)."""
    return jax.vmap(
        lambda pi: jax.vmap(lambda pj: segment_clearance(pi, pj, scene))(positions)
    )(positions)


# ---------------------------------------------------------------------------
# 2-D LiDAR raycasting (Paper Sec. II-A, Eq. 6)
# ---------------------------------------------------------------------------

def _ray_circles_alpha(start: jnp.ndarray, ray_vec: jnp.ndarray, r_max_sq: jnp.ndarray,
                       centers: jnp.ndarray, radii: jnp.ndarray, valid: jnp.ndarray) -> jnp.ndarray:
    """Smallest ray parameter alpha in [0, 1] hitting any active circle (2.0 if no hit)."""
    if radii.shape[0] == 0:
        return jnp.asarray(2.0, dtype=jnp.float32)
    oc = start[None, :] - centers  # (M_c, 2)
    a = jnp.maximum(r_max_sq, 1e-12)
    half_b = jnp.sum(oc * ray_vec[None, :], axis=-1)
    c = jnp.sum(oc * oc, axis=-1) - radii * radii
    disc = half_b * half_b - a * c
    hit = valid & (disc >= 0.0)
    sqrt_disc = jnp.where(disc > 0.0, jnp.sqrt(jnp.where(disc > 0.0, disc, 1.0)), 0.0)
    t1 = (-half_b - sqrt_disc) / a
    t2 = (-half_b + sqrt_disc) / a
    # If start is already inside circle (c <= 0), return 0.0; else smallest positive root <= 1
    inside = valid & (c <= 0.0)
    t = jnp.where(inside, 0.0, jnp.where(t1 >= 0.0, t1, t2))
    ok = hit & (t >= 0.0) & (t <= 1.0)
    return jnp.min(jnp.where(ok, t, 2.0))


def _ray_rects_alpha(start: jnp.ndarray, ray_vec: jnp.ndarray,
                     centers: jnp.ndarray, wh: jnp.ndarray, theta: jnp.ndarray,
                     valid: jnp.ndarray) -> jnp.ndarray:
    """Slab intersection in each rectangle's local frame; returns alpha in [0, 1] or 2.0."""
    if theta.shape[0] == 0:
        return jnp.asarray(2.0, dtype=jnp.float32)
    c, s = jnp.cos(theta), jnp.sin(theta)
    rel = start[None, :] - centers
    ox = rel[:, 0] * c + rel[:, 1] * s
    oy = -rel[:, 0] * s + rel[:, 1] * c
    dx = ray_vec[0] * c + ray_vec[1] * s
    dy = -ray_vec[0] * s + ray_vec[1] * c
    hw, hh = 0.5 * wh[:, 0], 0.5 * wh[:, 1]

    def slab(o, d, h):
        safe_d = jnp.where(jnp.abs(d) < 1e-8, jnp.where(d >= 0.0, 1e-8, -1e-8), d)
        t_near = (-h - o) / safe_d
        t_far = (h - o) / safe_d
        tmin = jnp.minimum(t_near, t_far)
        tmax = jnp.maximum(t_near, t_far)
        parallel_out = (jnp.abs(d) < 1e-8) & (jnp.abs(o) > h)
        return jnp.where(parallel_out, 2.0, tmin), jnp.where(parallel_out, -2.0, tmax)

    tx0, tx1 = slab(ox, dx, hw)
    ty0, ty1 = slab(oy, dy, hh)
    t_enter = jnp.maximum(tx0, ty0)
    t_exit = jnp.minimum(tx1, ty1)
    hit = valid & (t_exit >= jnp.maximum(t_enter, 0.0)) & (t_enter <= 1.0)
    alpha = jnp.maximum(t_enter, 0.0)
    return jnp.min(jnp.where(hit, alpha, 2.0))


def _ray_boundary_alpha(start: jnp.ndarray, ray_vec: jnp.ndarray, area_size: jnp.ndarray) -> jnp.ndarray:
    """Ray intersection with outer workspace boundary dW of [0, L]^2."""
    safe_d = jnp.where(jnp.abs(ray_vec) < 1e-8, jnp.where(ray_vec >= 0.0, 1e-8, -1e-8), ray_vec)
    t_zero = (0.0 - start) / safe_d
    t_max = (area_size - start) / safe_d
    # Since start is inside [0, L]^2, the exit parameter along each axis is max(t_zero, t_max) >= 0
    t_exit = jnp.minimum(jnp.maximum(t_zero[0], t_max[0]), jnp.maximum(t_zero[1], t_max[1]))
    t_exit = jnp.clip(t_exit, 0.0, 2.0)
    return jnp.where(t_exit <= 1.0, t_exit, 2.0)


def lidar_scan(positions: jnp.ndarray, scene: ObstacleScene,
               n_rays: int, max_range: float) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Vectorized 2-D LiDAR scan for all N robots (Paper Eq. 6).

    Returns:
      rel_hits: (N, n_rays, 2) relative vectors y = q - p_i (clamped at max_range)
      ranges:   (N, n_rays)    measured distances rho_{i,k}^{(b)} in [0, max_range]
      hit_mask: (N, n_rays)    True iff beam intersected dO (or dW) within max_range
    """
    angles = jnp.linspace(-np.pi, np.pi, n_rays, endpoint=False)
    dirs = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)  # (n_rays, 2)
    ray_vecs = dirs * max_range
    r_max_sq = jnp.asarray(max_range * max_range, dtype=jnp.float32)

    def single_robot(pos):
        def single_ray(rv):
            ac = _ray_circles_alpha(pos, rv, r_max_sq,
                                    scene.circle_centers, scene.circle_radii, scene.circle_valid)
            ar = _ray_rects_alpha(pos, rv, scene.rect_centers, scene.rect_wh,
                                  scene.rect_theta, scene.rect_valid)
            alpha = jnp.minimum(ac, ar)
            ab = _ray_boundary_alpha(pos, rv, scene.area_size)
            alpha = jnp.where(scene.include_boundary_walls, jnp.minimum(alpha, ab), alpha)
            return alpha

        alphas = jax.vmap(single_ray)(ray_vecs)  # (n_rays,)
        hit = alphas <= 1.0
        clamped = jnp.minimum(alphas, 1.0)
        rel = ray_vecs * clamped[:, None]
        ranges = clamped * max_range
        return rel, ranges, hit

    return jax.vmap(single_robot)(positions)


# ---------------------------------------------------------------------------
# Designated Spanning Tree T_* (Euclidean MST with degree bound) & G_LoS check
# ---------------------------------------------------------------------------

def bounded_degree_euclidean_mst(positions: jnp.ndarray, valid_edges: jnp.ndarray,
                                 max_degree: int = 3) -> jnp.ndarray:
    """Prim-style bounded-degree Euclidean MST over valid LoS edges (Paper Sec. V-A & Thm. 2).

    Runs inside JIT for fixed N via lax.fori_loop: starts at robot 0 and adds
    N - 1 shortest valid edges connecting the growing component to outside nodes
    whose endpoint degrees are < max_degree (falling back to unconstrained MST
    edge only if degree-constrained expansion has no edge).
    Returns symmetric boolean adjacency matrix T_* of shape (N, N).
    """
    n = positions.shape[0]
    diff = positions[:, None, :] - positions[None, :, :]
    dist = jnp.linalg.norm(diff, axis=-1)
    eye = jnp.eye(n, dtype=bool)
    allowed = valid_edges & (~eye)
    base_cost = jnp.where(allowed, dist, 1e5 + dist)

    in_tree = jnp.zeros((n,), dtype=bool).at[0].set(True)
    deg = jnp.zeros((n,), dtype=jnp.int32)
    tree = jnp.zeros((n, n), dtype=bool)

    def step(_, carry):
        in_t, d, tr = carry
        cross = in_t[:, None] & (~in_t[None, :])
        deg_ok = (d[:, None] < max_degree) & (d[None, :] < max_degree)
        # Prefer degree-bounded valid edges; fall back to any cross edge so T_* is always a tree
        cost_pref = jnp.where(cross & deg_ok & allowed, base_cost,
                              jnp.where(cross & allowed, base_cost + 1e3,
                                        jnp.where(cross, dist + 1e6, 1e12)))
        flat_idx = jnp.argmin(cost_pref.reshape(-1))
        u = flat_idx // n
        v = flat_idx % n
        tr = tr.at[u, v].set(True).at[v, u].set(True)
        in_t = in_t.at[v].set(True)
        d = d.at[u].add(1).at[v].add(1)
        return in_t, d, tr

    _, _, tree = jax.lax.fori_loop(0, n - 1, step, (in_tree, deg, tree))
    return tree


def is_graph_connected(adj: jnp.ndarray) -> jnp.ndarray:
    """Boolean connectivity of an (N, N) undirected adjacency matrix."""
    n = adj.shape[-1]
    reach = jnp.zeros((n,), dtype=bool).at[0].set(True)
    reach = jax.lax.fori_loop(
        0, n - 1,
        lambda _, seen: seen | jnp.any(seen[:, None] & adj, axis=0),
        reach,
    )
    return jnp.all(reach)
