"""Paired four-agent layouts. No policy outputs are used for map generation."""

import jax
import jax.numpy as jnp
import numpy as np

from los_dgppo.env.geometry import ObstacleScene, pairwise_segment_clearance, point_to_obstacles_dist
from los_dgppo.env.los_lidar_env import EnvConfig, LosLidarEnv


def switchback(rng, level, *, filled=False):
    """An aisle with three lateral traverses between staggered equipment banks."""
    size = 4.4
    width = [0.36, 0.39, 0.41, 0.44][level] + rng.uniform(-.009, .009)
    half = width/2
    # In the filled variant the equipment banks meet along their faces.
    gap = 0. if filled else .04
    x = np.linspace(half, size-half, 4)
    x[1:3] += rng.uniform(-.075, .075, 2)
    y = np.array([1.1, 2.2, 3.3]) + rng.uniform(-.07, .07, 3)
    walls = []
    for j in range(3):
        left = x[j] + half
        right = x[j+1] + half - (gap if j < 2 else 0)
        bottom = y[j] - half
        walls.append([(left+right)/2, bottom/2, right-left, bottom])
        left = x[j] - half + (gap if j else 0)
        right = x[j+1] - half
        top = y[j] + half
        walls.append([(left+right)/2, (size+top)/2, right-left, size-top])
    cols = rng.uniform(-.073, .073, 4)
    start = np.stack([x[0]+cols, .14+rng.uniform(.15,.245)*np.arange(4)], axis=1)
    # The line of workstations extends from just before the last turn to the exit.
    spacing = rng.uniform(.28, .395)
    goal = np.stack([x[-1]+np.array([-spacing,0.,.04,-.04]),
                     y[-1]+np.array([0.,0.,spacing,2*spacing])], axis=1)
    start += rng.uniform(-.01,.01,(4,2))
    goal += rng.uniform(-.01,.01,(4,2))
    # A pair of detached bollards sit on alternate sides of the through route.
    circles = [[(x[0]+x[1])/2, y[0]+half-.13, .06],
               [(x[1]+x[2])/2, y[1]-half+.13, .06]]
    if filled:
        circles.append([x[2]+.36*(x[3]-x[2]), y[2]+half-.13, .06])
    return size, start, goal, circles, walls, width


def filled_switchback(rng, level):
    return switchback(rng, level, filled=True)


def digit_two(rng, level):
    """Four right-angle bends, with staggered bollards in all five runs."""
    size = 4.4
    width = (.36, .39, .41, .44)[level] + rng.uniform(-.009, .009)
    h = width / 2
    middle = size / 2
    span = size - width
    height = middle - 3*h
    walls = [[span/2, (middle+size-h)/2, span, height],
             [size-span/2, (middle+h)/2, span, height]]
    formation = .20 * np.array([[0, 1], [1, 1], [0, 0], [1, 0]])
    start = formation + [.20, size-h-.10]
    goal = formation + [size-.40, h-.10]
    circles = []

    def lateral_offset():
        return h - rng.uniform(.105, .125)

    # Longitudinal jitter preserves the bend entrances and both staging areas.
    def row(y, stations):
        for x, side in stations:
            circles.append([x+rng.uniform(-.065,.065),
                            y+side*lateral_offset(), rng.uniform(.05,.07)])
    row(size-h, [(.95,-1), (1.98,1), (2.72,-1), (3.50,1)])
    row(middle, [(.93,-1), (1.68,1), (2.52,-1), (3.45,1)])
    row(h, [(.71,1), (1.40,-1), (2.19,1), (3.10,-1)])
    for x,y,side in [(size-h,3.14,-1), (h,1.16,1)]:
        circles.append([x+side*lateral_offset(), y+rng.uniform(-.09,.09),
                        rng.uniform(.05,.07)])
    return size, start, goal, circles, walls, width


def inspection(rng, level):
    """Two workstations per inspection team; vary the link between the two teams."""
    size = 2.2
    space = [.25, .30, .35, .39, .43][level]
    start = np.stack([1.1+.175*(np.arange(4)-1.5), [.22,.32,.22,.32]], axis=1)
    goal = np.stack([1.1+np.array([-.24-space/2,-space/2,space/2,.24+space/2]),
                     [1.79,1.935,1.935,1.79]], axis=1)
    start += rng.uniform(-.012, .012, (4,2))
    goal += rng.uniform([-.055, -.035], [.055, .035])
    x, y = rng.uniform(-.05, .05, 2)
    circles = [[.86+x,.85+y,.087],[1.34-x,1.3-y,.087]]
    walls = [[.24,1.,.48,.8],[1.96,1.,.48,.8]]
    return size, start, goal, circles, walls, space


def geometry(case, seed, n):
    rng = np.random.default_rng(seed)
    generator, count = {"Switchback": (switchback, 4), "Inspection": (inspection, 5),
                        "SwitchbackFilled": (filled_switchback, 4),
                        "DigitTwo": (digit_two, 4)}[case]
    records = []
    for i in range(n):
        L, start, goal, circles, walls, level = generator(rng, i % count)
        orientation = 0 if case == "DigitTwo" else (i // count) % 4
        signs = np.array([1 if orientation % 2 == 0 else -1, 1 if orientation < 2 else -1])

        def transform(points):
            return (np.asarray(points) - L/2)*signs + L/2

        c = np.full((max(2,len(circles)),3), [-100., -100., 0.])
        r = np.asarray(walls, dtype=float)
        if circles:
            c[:len(circles)] = circles
            c[:len(circles),:2] = transform(c[:len(circles),:2])
        r[:,:2] = transform(r[:,:2])
        records.append((transform(start), transform(goal), c, r, level))
    start, goal, c, r, levels = [np.array(v, np.float32) for v in zip(*records)]
    scene = ObstacleScene(c[:, :, :2], c[:, :, 2], c[:, :, 2]>0,
                          r[:, :, :2], r[:, :, 2:], np.zeros(r.shape[:2],np.float32),
                          r[:, :, 2]>0, np.full(n, L, np.float32), np.ones(n,bool))
    return start, goal, scene, levels


def obstacle_gap(scene, *, allow_wall_contact=False):
    """Minimum separation over all valid pairs of disks and axis-aligned rectangles."""
    c, rad, v, r, wh, angle, valid, _, _ = jax.device_get(scene)
    assert not angle.any()
    def pairwise(d, mask):
        return np.where(np.triu(mask[:,:,None] & mask[:,None,:],1), d, np.inf).min(initial=np.inf)
    cc = np.linalg.norm(c[:,:,None] - c[:,None,:], axis=-1) - rad[:,:,None] - rad[:,None,:]
    rr = abs(r[:,:,None]-r[:,None,:]) - (wh[:,:,None]+wh[:,None,:])/2
    cr = abs(c[:,:,None]-r[:,None,:]) - wh[:,None,:]/2
    cr = np.linalg.norm(np.maximum(cr,0),axis=-1) - rad[:,:,None]
    wall_gap = pairwise(np.linalg.norm(np.maximum(rr,0),axis=-1),valid)
    if allow_wall_contact:
        # The filled aisle uses shared wall faces. Account for float32 rounding.
        if pairwise(rr.max(axis=-1), valid) < -1e-6:
            raise ValueError("Wall interiors overlap")
        wall_gap = max(0., wall_gap)
    pillar_gap = min(pairwise(cc,v),
                     np.where(v[:,:,None] & valid[:,None,:],cr,np.inf).min(initial=np.inf))
    if allow_wall_contact and pillar_gap <= 0:
        raise ValueError("Pillar touches or overlaps another obstacle")
    return min(wall_gap, pillar_gap)


ENV = LosLidarEnv(EnvConfig(n_obs=14, max_steps=240))
init = jax.jit(jax.vmap(ENV._finalize_initial_state))


def layouts(case, seed, n):
    if case == "DenseClutter":
        def dense(key):
            return ENV._reset_random_clutter(jax.random.split(key)[0])
        states = jax.jit(jax.vmap(dense))(jax.random.split(jax.random.PRNGKey(seed), n))
        return states, np.zeros(n)
    start, goal, scene, levels = geometry(case, seed, n)
    states = init(start, goal, scene)
    return states, levels


def check_geometry(state):
    def at(pos):
        gaps = jax.vmap(lambda p: point_to_obstacles_dist(p, state.scene, include_boundary=True))(pos)
        d = jnp.linalg.norm(pos[:,None]-pos[None,:], axis=-1)
        clr = pairwise_segment_clearance(pos, state.scene)
        return jnp.stack([gaps.min(), (d+jnp.eye(4)).min(), jnp.max(d*state.tree),
                          jnp.where(state.tree, clr, 10.).min()])
    return jnp.stack([at(state.pos), at(state.goal)])


check_all = jax.jit(jax.vmap(check_geometry))
