"""GO2 frontier selection, footprint checks and optional short-step planning.

OccupancyGrid rows increase with map y (not image y). Only zero is traversable.
In full exploration only the target pose is proposed. Nav2 owns the route.
"""
from collections import deque
import math

import numpy as np

from ..control.guard import (CORRIDOR_HALF_WIDTH_M, FORWARD_LIMIT_M, HALF_LENGTH, HALF_WIDTH,
                             MARGIN, TURN_DRIFT_M, TURN_RADIUS_M, body_distance, pivot_gap)
from .vendor.frontier import GridView, anchor_cell, cluster_frontiers, find_frontier_cells

# Only for the bounded short-step diagnostic. Full exploration uses Search.
MAX_ENTRY_M = 1.2


def greedy_score(cluster, travel, clearance, revisited=False):
    penalty = 1.5 if revisited else 0.
    return cluster.size / (travel + penalty + 1.) * min(clearance, .8) / .8


def _numbers(values, n):
    if isinstance(values, (str, bytes)):
        raise ValueError("invalid map coordinates")
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid map coordinates") from exc
    if len(out) != n or not all(map(math.isfinite, out)):
        raise ValueError("invalid map coordinates")
    return out


def _clearance(free, res):
    """Distance to blocked cell rectangles, including map edges, capped at 0.8 m.

    Separable truncated squared Euclidean transform, without scipy. Subtract
    half a cell on each axis to measure to the nearest edge, not its center.
    """
    dist = np.where(np.pad(free, 1), .8**2, 0.)
    for _ in range(2):
        base = dist.T
        dist = base.copy()
        for i in range(1, len(base)):
            d2 = ((i - .5) * res)**2
            if d2 >= .8**2:
                break
            np.minimum(dist[i:], base[:-i] + d2, out=dist[i:])
            np.minimum(dist[:-i], base[i:] + d2, out=dist[:-i])
    return np.sqrt(dist[1:-1, 1:-1])


def _visible(mask, a, b, res):
    """Check all traversed cells, including diagonal corner neighbours."""
    n = max(1, math.ceil(3 * math.dist(a, b) / res))
    x, y = np.floor(np.linspace(a, b, n+1).T / res).astype(int)
    return (mask[y, x].all() and mask[y[:-1], x[1:]].all() and mask[y[1:], x[:-1]].all())


def _search(safe, seed):
    """Shortest four-connected routes. Safe cells include the whole footprint."""
    costs = np.full(safe.shape, np.inf)
    costs[seed[1], seed[0]] = 0
    parents = {seed: None}
    queue = deque([seed])
    while queue:
        x, y = queue.popleft()
        for cell in ((x+1, y), (x, y+1), (x-1, y), (x, y-1)):
            u, v = cell
            # The outermost ring is always excluded by footprint inflation.
            if safe[v, u] and cell not in parents:
                parents[cell] = (x, y)
                costs[v, u] = costs[y, x] + 1
                queue.append(cell)
    return costs, parents


def _anchors(cluster, start, res, heading):
    """A long U-shaped cluster may have its central anchor behind a wall."""
    anchor = anchor_cell(cluster)
    yield anchor
    xy = (cluster.cell_indices + .5) * res - start
    # Fall back to representatives in eight directions, starting ahead.
    for angle in (0, 1, -1, 2, -2, 3, -3, 4):
        yaw = heading + angle * math.pi/4
        dx, dy = math.cos(yaw), math.sin(yaw)
        along = xy[:, 0]*dx + xy[:, 1]*dy
        across = np.abs(xy[:, 1]*dx - xy[:, 0]*dy)
        i = int(np.argmax(along - across))
        if along[i] > across[i]:
            yield tuple(map(int, cluster.cell_indices[i]))


def _goal(anchor, free, costs, res):
    """Stand about 0.8 m short of the frontier, with a known sight line."""
    x, y = anchor
    radius = math.ceil(1.05/res)
    x0, y0 = max(0, x-radius), max(0, y-radius)
    patch = costs[y0:y+radius+1, x0:x+radius+1]
    rows, cols = np.nonzero(np.isfinite(patch))
    xs, ys = cols + x0, rows + y0
    offsets = np.hypot(xs-x, ys-y)*res
    rank = np.abs(offsets-.8) + .1*patch[rows, cols]*res
    front = ((x+.5)*res, (y+.5)*res)
    for i in np.argsort(rank, kind="stable"):
        if offsets[i] > 1.05:
            continue
        goal = ((xs[i]+.5)*res, (ys[i]+.5)*res)
        if _visible(free, goal, front, res):
            return int(xs[i]), int(ys[i])
    return None


def _pivot(grid, free, along, across, res, pose, groups, result, confirmed_origin, dx, dy):
    """One small, stationary observation turn. Never use it to translate.

    An explicitly checked rear blind zone is tied to the original stance only.
    It cannot clear a hit, a new front cell or an unobserved route.
    """
    px, py, yaw = pose
    pad = res/math.sqrt(2)
    near = np.hypot(along, across) <= TURN_RADIUS_M + pad
    x, y = along[near], across[near]
    occupied, unknown = grid[near] > 0, ~free[near] & (grid[near] == -1)
    if confirmed_origin is not None:
        sx, sy, _ = _numbers(confirmed_origin, 3)
        if math.hypot(px-sx, py-sy) <= TURN_DRIFT_M:
            # Only the rear of the operator-checked starting stance. Keep the
            # actual grid unchanged and all new forward space sensor-verified.
            unknown &= x+pad >= 0
    c, s = math.cos(yaw), math.sin(yaw)
    blocked = occupied | unknown
    candidates = []
    for direction, action in ((1, "turn-left"), (-1, "turn-right")):
        gap = pivot_gap(x[blocked], y[blocked], direction, pad)
        if np.any(gap <= 0):
            continue
        targets = []
        for group in groups:
            # A frontier can wrap around both sides. Select a real cell on
            # the side being examined, not a centroid behind the robot.
            ux, vy = group.cell_indices.T
            lateral = -s*dx[ux] + c*dy[vy]
            i = int(np.argmax(direction*lateral))
            u, v = ux[i], vy[i]
            fx, fy = c*dx[u] + s*dy[v], lateral[i]
            if direction*fy <= .1 or math.hypot(fx, fy) < TURN_RADIUS_M:
                continue
            score = greedy_score(group, math.hypot(fx, fy), .8)
            targets.append((score, [float(px+c*fx-s*fy), float(py+s*fx+c*fy)]))
        if targets:
            score, target = max(targets)
            clearance = float(np.min(gap[occupied[blocked]], initial=1.))
            candidates.append((clearance, score, action, direction, target))
    if not candidates:
        return result
    gap, _, action, direction, target = max(candidates)
    return dict(result, action=action, reason="observation_turn", frontier=target,
                turn_rad=direction*.15, sweep_clearance_m=gap, goal=None,
                path=[[float(px), float(py)]])


def departure_distance(grid, pose):
    """Find one short, straight approach on known ground before selecting a new frontier.

    Start with room for the rear corners to leave a tight turn. Shorten the
    goal to leave the existing forward stop distance at the end of the leg.
    Only new ground must be observed. A hit anywhere inside the body still
    vetoes the approach. The regular live checks apply to every command.
    """
    info = grid.info
    res, origin = info.resolution, info.origin.position
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = (x-origin.x)/res, (y-origin.y)/res
    radius = math.ceil((TURN_RADIUS_M+FORWARD_LIMIT_M+CORRIDOR_HALF_WIDTH_M)/res)
    cols = np.arange(int(cx)-radius, int(cx)+radius+1)
    rows = np.arange(int(cy)-radius, int(cy)+radius+1)
    cells = np.frombuffer(grid.data, dtype=np.int8).reshape(info.height, info.width)
    patch = cells[np.ix_(rows.clip(0, info.height-1), cols.clip(0, info.width-1))]
    patch[:, (cols < 0) | (cols >= info.width)] = -1
    patch[(rows < 0) | (rows >= info.height), :] = -1
    j, i = np.nonzero(patch)
    dx, dy = (cols[i]+.5-cx)*res, (rows[j]+.5-cy)*res
    along, across = c*dx+s*dy, np.abs(c*dy-s*dx)
    pad = res/math.sqrt(2)
    occupied = patch[j, i] > 0
    width, length = HALF_WIDTH+MARGIN+pad, HALF_LENGTH+MARGIN+pad
    if np.any(occupied & (body_distance(along, across) <= MARGIN+pad)):
        return 0.
    ahead = (along >= HALF_LENGTH-pad) & (across <= width)
    hits = occupied & (along >= HALF_LENGTH-pad) & (across <= CORRIDOR_HALF_WIDTH_M+pad)
    distance = min(TURN_RADIUS_M, np.min(along[ahead]-length, initial=TURN_RADIUS_M),
                   np.min(along[hits]-pad-FORWARD_LIMIT_M, initial=TURN_RADIUS_M))
    return max(0., math.floor(distance/res)*res)


def turn_touches_obstacle(grid, pose, path, lookahead, threshold):
    """Prefer a start that the rectangular body can turn into on the current map.

    A 2-D global search may fit the centreline through a gap while an
    initial RPP alignment sweeps a corner across an occupied cell. This
    estimate ranks frontier candidates only. It never clears unknown space
    or authorizes a command.
    """
    px, py, yaw = pose
    target = next((p for p in path if math.dist(p, (px, py)) >= lookahead), path[-1])
    angle = math.remainder(math.atan2(target[1]-py, target[0]-px)-yaw, math.tau)
    if abs(angle) <= threshold:
        return False
    info = grid.info
    res, origin = info.resolution, info.origin.position
    cx, cy = (px-origin.x)/res, (py-origin.y)/res
    length, width = HALF_LENGTH+MARGIN, HALF_WIDTH+MARGIN
    radius = math.hypot(length, width)
    span = math.ceil(radius/res)+1
    x0, y0 = max(0, int(cx)-span), max(0, int(cy)-span)
    cells = np.frombuffer(grid.data, dtype=np.int8).reshape(info.height, info.width)
    rows, cols = np.nonzero(cells[y0:int(cy)+span+1, x0:int(cx)+span+1] > 0)
    if not len(rows):
        return False
    dx, dy = (cols+x0+.5-cx)*res, (rows+y0+.5-cy)*res
    # RPP starts translating once the remaining heading error is small.
    turn = angle-math.copysign(threshold, angle)
    angles = np.linspace(yaw, yaw+turn, math.ceil(2*radius*abs(turn)/res)+1)[:, None]
    c, s = np.cos(angles), np.sin(angles)
    gap = body_distance(c*dx+s*dy, c*dy-s*dx)
    return bool(np.any(gap <= MARGIN+res/math.sqrt(2)))


def sweep_clear(grid, pose, v, w, *, confirmed_origin=None, observed=None, conflict=None, verified_pivot=False):
    """Check the next 0.6 s of the padded footprint against the navigation grid.

    Fresh real rays can resolve unknown cells before the next map update.
    The initially confirmed turning area stays fixed in the world. Actual
    hits always take precedence.
    """
    info = grid.info
    res = info.resolution
    px, py, yaw = pose
    origin = info.origin.position
    x, y = (px-origin.x)/res, (py-origin.y)/res
    r = math.ceil(.75/res)
    cols = np.arange(int(x)-r, int(x)+r+1)
    rows = np.arange(int(y)-r, int(y)+r+1)
    cells = np.frombuffer(grid.data, dtype=np.int8).reshape(info.height, info.width)
    patch = cells[np.ix_(rows.clip(0, info.height-1), cols.clip(0, info.width-1))]
    patch[:, (cols < 0) | (cols >= info.width)] = -1
    patch[(rows < 0) | (rows >= info.height), :] = -1
    j, i = np.nonzero(patch)
    if not len(i):
        return True
    dx, dy = (cols[i]+.5-x)*res, (rows[j]+.5-y)*res
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = c*dx+s*dy, c*dy-s*dx
    pad = res/math.sqrt(2)
    length, width = HALF_LENGTH+MARGIN+pad, HALF_WIDTH+MARGIN+pad
    occupied = patch[j, i] > 0

    def touches(along, across, extra=0.):
        # A disk around the cell centre covers the whole cell. Add the
        # physical margin once, including at the corners of the chassis.
        return body_distance(along, across) <= MARGIN+pad+extra

    def blocked(mask, kind):
        if conflict is not None:
            candidates = np.flatnonzero(mask)
            k = candidates[np.argmin(dx[candidates]**2+dy[candidates]**2)]
            conflict.update(kind=kind, col=int(cols[i[k]]), row=int(rows[j[k]]),
                            value=int(patch[j[k], i[k]]), x=float(a[k]), y=float(b[k]))
        return False

    present = occupied & touches(a, b)
    if np.any(present):
        return blocked(present, "occupied")
    if confirmed_origin is not None:
        cx, cy = confirmed_origin[:2]
        # A partially intersecting unknown cell can have its centre outside
        # the confirmed disk. Use containment of the entire rotating body,
        # including the measured centre displacement and radial clearance.
        # The separate odometry drift check still applies to each command.
        corner = math.hypot(HALF_LENGTH, HALF_WIDTH)+MARGIN
        drift = math.hypot(px-cx, py-cy)
        from .search import XY_GOAL_TOLERANCE_M
        if v == 0 and w != 0 and (drift+corner <= TURN_RADIUS_M
                                   or (verified_pivot and drift < XY_GOAL_TOLERANCE_M)):
            check = occupied
        else:
            confirmed = np.hypot(dx+px-cx, dy+py-cy) <= TURN_RADIUS_M
            check = occupied | ~confirmed
    else:
        check = np.ones_like(occupied)
    # On a straight departure the unobserved rear is receding. For turns
    # require evidence around the whole body outside its current footprint.
    if abs(w) < 1e-4:
        swept = (a > HALF_LENGTH-pad) & (a <= length+.6*v) & (np.abs(b) <= width)
    else:
        outside = (np.abs(a)+pad > HALF_LENGTH) | (np.abs(b)+pad > HALF_WIDTH)
        if v > 2*length*abs(w):
            # Both rear corners recede during small steering corrections.
            outside = (a > HALF_LENGTH-pad) | (np.abs(b) > width)
        swept = np.zeros_like(occupied)
        # Bound motion between 20 Hz samples by the fastest corner's
        # travel over half a sample interval, including both endpoints.
        extra = .025*(abs(v)+abs(w)*math.hypot(HALF_LENGTH, HALF_WIDTH))
        for index in range(13):
            t = index*.05
            angle = w*t
            u, z = math.cos(angle), math.sin(angle)
            tx, ty = v*z/w, v*(1-u)/w
            swept |= touches(u*(a-tx)+z*(b-ty), u*(b-ty)-z*(a-tx), extra)
        swept &= occupied | outside
    remaining = swept & check
    if not np.any(remaining):
        return True
    if np.any(remaining & occupied):
        return blocked(remaining & occupied, "occupied")
    if observed is not None:
        coverage = np.asarray(observed(a[remaining], b[remaining], res), dtype=bool)
        if coverage.all():
            return True
        remaining[np.flatnonzero(remaining)] = ~coverage
    return blocked(remaining, "unknown")


def plan(grid: np.ndarray, resolution: float, origin: tuple[float, float],
         pose: tuple[float, float, float], *, visited=(), rescan=False, confirmed_origin=None,
         navigation=False, failed=(), search=None, costmap=None, strategy="frontier_greedy", deferred=(),
         measured_area=None) -> dict:
    """Choose a navigation goal or bounded short action, in meters and radians.

    A missing action is a stop condition, never a claim of complete coverage.
    The origin is the lower left corner of the unrotated grid in the pose frame.
    """
    if (not isinstance(grid, np.ndarray) or grid.ndim != 2 or not grid.size
            or grid.dtype.kind not in "iuf" or not np.isfinite(grid).all()
            or grid.min() < -1 or grid.max() > 100 or (grid.dtype.kind == "f" and
                                                     not np.equal(grid, np.floor(grid)).all())):
        raise ValueError("expected nonempty two-dimensional occupancy grid in [-1, 100]")
    res, = _numbers([resolution], 1)
    if res <= 0 or not 0 < grid.size*res*res < math.inf:
        raise ValueError("resolution must give a positive finite map area")
    ox, oy = _numbers(origin, 2)
    px, py, yaw = _numbers(pose, 3)
    visited = [_numbers(v, 2) for v in visited]
    failed = [_numbers(v, 2) for v in failed]
    start = (px-ox, py-oy)
    h, w = grid.shape

    if navigation:
        from .search import Search
        if search is None:
            search = Search(strategy)
            search.reached.extend(visited)
            search.failed.extend(failed)
        return search.choose(GridView(grid, res, ox, oy, w, h), (px, py, yaw), costmap,
                             deferred=deferred, measured_area=measured_area)

    def cell(point):
        return math.floor(point[0]/res), math.floor(point[1]/res)

    def center(index):
        return ((index[0]+.5)*res, (index[1]+.5)*res)

    def world(point):
        return [float(point[0]+ox), float(point[1]+oy)]

    free = grid == 0
    result = dict(action=None, reason="unsafe_start", frontiers=0,
                  area_m2=float(free.sum())*res*res if measured_area is None else measured_area,
                  frontier=None, goal=None,
                  path=[], step_m=0., turn_rad=0.)
    if not (0 <= start[0] < w*res and 0 <= start[1] < h*res):
        return result
    if not free.any():
        return {**result, "reason": "no_free_space"}

    c, s = math.cos(yaw), math.sin(yaw)
    dx = (np.arange(w)+.5)*res-start[0]
    dy = (np.arange(h)+.5)*res-start[1]
    pad = res/math.sqrt(2)
    radius = TURN_RADIUS_M + pad
    # Bound only the footprint and straight entry checks. The last sampled
    # entry can overshoot MAX_ENTRY_M by one cell. The turning circle also
    # encloses the padded rectangle. All frontier and route searches stay global.
    reach = MAX_ENTRY_M + res + radius
    xs = slice(*np.searchsorted(dx, [-reach, reach+res]))
    ys = slice(*np.searchsorted(dy, [-reach, reach+res]))
    local = grid[ys, xs]
    x, y = dx[xs], dy[ys, None]
    along, across = c*x+s*y, -s*x+c*y
    unknown = local == -1
    # Only the physical body at the observed start demonstrates free space.
    # Never erase an occupied cell or mark the lidar's blind sector as free.
    extent = .5*res*(abs(c)+abs(s))
    free[ys, xs] |= (unknown & (np.abs(along)+extent <= HALF_LENGTH+1e-9)
                     & (np.abs(across)+extent <= HALF_WIDTH+1e-9))
    cells = find_frontier_cells(GridView(np.where(free, 0, grid), res, ox, oy, w, h))
    clusters = cluster_frontiers(cells, min_size=3)
    result["frontiers"] = len(clusters)

    def recover():
        # Do not infer space beyond the edge of the map.
        if (rescan and clusters and min(*start, w*res-start[0], h*res-start[1]) >= TURN_RADIUS_M):
            return _pivot(local, free[ys, xs], along, across, res, (px, py, yaw),
                          clusters, result, confirmed_origin, dx, dy)
        return result

    if ((local > 0) & (x*x+y*y <= radius**2)).any():
        return recover()
    if not clusters:
        return {**result, "reason": "small_frontiers" if len(cells) else "no_frontiers"}

    room = _clearance(free, res)
    # Every point in a safe cell has clearance, including edges between cells.
    safe = room >= radius
    seed = cell(start)
    entry = start
    if not safe[seed[1], seed[0]]:
        # A forward-facing scan can leave the rear unobserved. Only a straight
        # departure into known ground is possible here. Test the swept capsule
        # to the first fully observed turning site, with no blind turn or
        # exception for an actual obstacle. Space behind the start is receding.
        # Some maps end immediately behind the lidar. Every point on the
        # leading semicircle must still lie inside the map at departure.
        for gap, dot in ((start[0], -c), (w*res-start[0], c),
                         (start[1], -s), (h*res-start[1], s)):
            reach = TURN_RADIUS_M * (1 if dot >= 0 else math.sqrt(max(0., 1-dot*dot)))
            if gap < reach:
                return result
        entry = None
        for i in range(1, math.ceil(MAX_ENTRY_M/res)+1):
            length = i*res
            pt = (start[0]+length*c, start[1]+length*s)
            u, v = cell(pt)
            if not (0 <= u < w and 0 <= v < h):
                break
            if safe[v, u]:
                # Obstacles respect the full turning radius. For the straight
                # departure only, test newly swept space with the padded body's
                # leading edge. Unseen ground beside or behind stays unknown.
                swept = (along-np.clip(along, 0, length))**2 + across**2 <= radius**2
                new_ground = ((along+extent > HALF_LENGTH+1e-9)
                              & (along-extent <= length+HALF_LENGTH+MARGIN)
                              & (np.abs(across)-extent <= HALF_WIDTH+MARGIN))
                if not ((local > 0) & swept).any() and not (unknown & new_ground).any():
                    seed, entry = (u, v), pt
                break
        if entry is None:
            return {**result, "reason": "unreachable"}
    costs, parents = _search(safe, seed)
    best = None
    visited_groups = 0
    for group in clusters:
        reached = False
        for anchor in dict.fromkeys(_anchors(group, start, res, yaw)):
            ax, ay = center(anchor)
            if any(math.dist(world((ax, ay)), f) <= 1. for f in failed):
                continue
            if entry != start and (ax-start[0])*c + (ay-start[1])*s <= TURN_RADIUS_M:
                continue
            goal = _goal(anchor, free, costs, res)
            if goal is None:
                continue
            target = center(goal)
            seen = min((math.dist(world(target), v) for v in visited), default=math.inf)
            if seen <= .25:
                reached = True
                continue
            if (math.dist(start, target) < .10
                    or math.dist((ax, ay), target) >= math.dist(start, (ax, ay))):
                continue
            travel = costs[goal[1], goal[0]]*res + math.dist(start, entry)
            score = greedy_score(group, travel, room[goal[1], goal[0]], seen < 1.5)
            if best is None or score > best[0]:
                best = (score, goal, anchor)
            break
        visited_groups += int(reached)
    if best is None:
        reason = "visited" if visited_groups == len(clusters) else "unreachable"
        return {**result, "reason": reason}

    _, goal, anchor = best
    path = []
    node = goal
    while node is not None:
        path.append(center(node))
        node = parents[node]
    # Shortcut the first leg entirely inside inflated free space.
    first = next(i for i, point in enumerate(path) if _visible(safe, entry, point, res))
    path = path[:first+1][::-1]
    if entry != start:
        path.insert(0, entry)
    wx, wy = path[0]
    error = math.remainder(math.atan2(wy-start[1], wx-start[0])-yaw, 2*math.pi)
    result.update(goal=world(center(goal)), frontier=world(center(anchor)),
                  path=[[px, py], *map(world, path)])
    if abs(error) > .12:
        return {**result, "action": "turn-left" if error > 0 else "turn-right",
                "turn_rad": math.copysign(min(abs(error), .2), error), "reason": "align"}
    step = min(.08, math.dist(start, path[0]))
    end = (start[0]+c*step, start[1]+s*step)
    if step < .02 or (entry == start and not _visible(safe, start, end, res)):
        return {**result, "reason": "blocked_step"}
    return {**result, "action": "forward", "step_m": step, "reason": "advance"}
