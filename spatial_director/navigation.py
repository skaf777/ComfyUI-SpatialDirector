"""Deterministic, conservative horizontal navigation for scene entities.

This module is independent of camera placement and does not mutate Entity objects.
"""

import heapq
import math

GRID_STEP = 0.10
SAFETY_GAP = 0.05


def character_radius(entity):
    """Radius enclosing the character's horizontal bounding box at any yaw."""
    return math.hypot(entity.half[0], entity.half[2])


def obstacles_for(character, entities):
    bottom = character.center[1] - character.half[1]
    top = character.center[1] + character.half[1]
    return [e for e in entities if e is not character and e.present
            and e.kind not in ("opening", "placeholder")
            and e.center[1] - e.half[1] < top
            and e.center[1] + e.half[1] > bottom]


def _local(point, entity):
    x, z = point[0] - entity.center[0], point[1] - entity.center[2]
    return (x * entity.right[0] + z * entity.right[2],
            x * entity.forward[0] + z * entity.forward[2])


def segment_clear(start, end, obstacles, radius, gap=SAFETY_GAP):
    """Reject segment intersections with conservative expanded oriented boxes."""
    for entity in obstacles:
        a, b = _local(start, entity), _local(end, entity)
        extent = (entity.half[0] + radius + gap, entity.half[2] + radius + gap)
        lo, hi = 0.0, 1.0
        for i in range(2):
            delta = b[i] - a[i]
            if abs(delta) < 1e-12:
                if abs(a[i]) > extent[i]:
                    break
            else:
                t1, t2 = (-extent[i] - a[i]) / delta, (extent[i] - a[i]) / delta
                lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
                if lo > hi:
                    break
        else:
            return False
    return True


def _bounds(start, goal, obstacles, radius, step, margin):
    xs, zs = [start[0], goal[0]], [start[1], goal[1]]
    for e in obstacles:
        bound = math.hypot(e.half[0], e.half[2]) + radius + SAFETY_GAP
        xs.extend((e.center[0] - bound, e.center[0] + bound))
        zs.extend((e.center[2] - bound, e.center[2] + bound))
    return (math.floor((min(xs) - margin) / step), math.ceil((max(xs) + margin) / step),
            math.floor((min(zs) - margin) / step), math.ceil((max(zs) + margin) / step))


def _simplify(raw, obstacles, radius, gap):
    result = [raw[0]]
    index = 0
    while index < len(raw) - 1:
        end = len(raw) - 1
        while end > index + 1 and not segment_clear(raw[index], raw[end], obstacles, radius, gap):
            end -= 1
        result.append(raw[end])
        index = end
    return result


def find_path(start, goal, obstacles, radius, step=GRID_STEP, margin=2.0, max_nodes=200000,
              gap=SAFETY_GAP):
    """Return a collision-free polyline, or None when no route was found.

    Search is bounded around both endpoints and obstacles. Every grid edge and every
    shortcut is checked continuously, including diagonal edges. The search limit
    deliberately fails closed rather than returning an unverified route.
    """
    if step <= 0 or radius < 0 or margin < 0:
        raise ValueError("step must be positive; radius and margin must be nonnegative")
    start, goal = tuple(start), tuple(goal)
    obstacles = tuple(obstacles)
    if not segment_clear(start, start, obstacles, radius, gap):
        return None
    if segment_clear(start, goal, obstacles, radius, gap):
        return [start, goal]
    if not segment_clear(goal, goal, obstacles, radius, gap):
        return None
    xmin, xmax, zmin, zmax = _bounds(start, goal, obstacles, radius, step, margin)
    def point(node):
        return node[0] * step, node[1] * step
    def neighbors_at(p):
        x, z = p[0] / step, p[1] / step
        return [(i, j) for i in (math.floor(x), math.ceil(x)) for j in (math.floor(z), math.ceil(z))]
    goals = set(n for n in neighbors_at(goal) if segment_clear(point(n), goal, obstacles, radius, gap))
    queue, costs, previous = [], {}, {}
    for node in sorted(set(neighbors_at(start))):
        p = point(node)
        if segment_clear(start, p, obstacles, radius, gap):
            cost = math.dist(start, p)
            costs[node] = cost
            previous[node] = None
            heapq.heappush(queue, (cost + math.dist(p, goal), cost, node))
    found = None
    visited = 0
    while queue and visited < max_nodes:
        _, cost, node = heapq.heappop(queue)
        if cost != costs.get(node):
            continue
        visited += 1
        if node in goals:
            found = node
            break
        for dx, dz in ((-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)):
            nxt = node[0] + dx, node[1] + dz
            if not (xmin <= nxt[0] <= xmax and zmin <= nxt[1] <= zmax):
                continue
            if not segment_clear(point(node), point(nxt), obstacles, radius, gap):
                continue
            new = cost + step * math.hypot(dx, dz)
            if new < costs.get(nxt, math.inf):
                costs[nxt], previous[nxt] = new, node
                heapq.heappush(queue, (new + math.dist(point(nxt), goal), new, nxt))
    if found is None:
        return None
    nodes = []
    while found is not None:
        nodes.append(point(found))
        found = previous[found]
    raw = [start] + list(reversed(nodes)) + [goal]
    return _simplify(raw, obstacles, radius, gap)


def nearest_reachable(start, goal, obstacles, radius, step=GRID_STEP, margin=2.0, max_nodes=200000,
                      gap=SAFETY_GAP):
    """Return a collision-free polyline to the reachable point closest to an unreachable goal.

    The bounded grid is searched exhaustively, so when the goal is inside geometry or behind
    a closed wall the result ends at the closest verified point instead of at an unverified
    goal. Each candidate is checked continuously and the final approach is extended only
    along a clear straight segment. Returns None when the start itself is blocked.
    """
    if step <= 0 or radius < 0 or margin < 0:
        raise ValueError("step must be positive; radius and margin must be nonnegative")
    start, goal = tuple(start), tuple(goal)
    obstacles = tuple(obstacles)
    if not segment_clear(start, start, obstacles, radius, gap):
        return None
    if segment_clear(start, goal, obstacles, radius, gap):
        return [start, goal]
    xmin, xmax, zmin, zmax = _bounds(start, goal, obstacles, radius, step, margin)
    def point(node):
        return node[0] * step, node[1] * step
    def neighbors_at(p):
        x, z = p[0] / step, p[1] / step
        return [(i, j) for i in (math.floor(x), math.ceil(x)) for j in (math.floor(z), math.ceil(z))]
    queue, costs, previous = [], {}, {}
    best = (math.dist(start, goal), start, None)
    for node in sorted(set(neighbors_at(start))):
        p = point(node)
        if segment_clear(start, p, obstacles, radius, gap):
            cost = math.dist(start, p)
            costs[node] = cost
            previous[node] = None
            heapq.heappush(queue, (cost, node))
    visited = 0
    while queue and visited < max_nodes:
        cost, node = heapq.heappop(queue)
        if cost != costs.get(node):
            continue
        visited += 1
        p = point(node)
        distance = math.dist(p, goal)
        if distance < best[0]:
            best = (distance, p, node)
        for dx, dz in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            nxt = node[0] + dx, node[1] + dz
            if not (xmin <= nxt[0] <= xmax and zmin <= nxt[1] <= zmax):
                continue
            if not segment_clear(p, point(nxt), obstacles, radius, gap):
                continue
            new = cost + step * math.hypot(dx, dz)
            if new < costs.get(nxt, math.inf):
                costs[nxt], previous[nxt] = new, node
                heapq.heappush(queue, (new, nxt))
    if best[2] is None:
        return [start]
    nodes = []
    node = best[2]
    while node is not None:
        nodes.append(point(node))
        node = previous[node]
    raw = [start] + list(reversed(nodes))
    approach = raw[-1]
    dx, dz = goal[0] - approach[0], goal[1] - approach[1]
    run = math.hypot(dx, dz)
    if run > 1e-9:
        direction = (dx / run, dz / run)
        reach = 0.0
        while reach + 0.05 <= run - 1e-9:
            trial = reach + 0.05
            point_at = (approach[0] + direction[0] * trial, approach[1] + direction[1] * trial)
            if not segment_clear(approach, point_at, obstacles, radius, gap):
                break
            reach = trial
        if reach > 1e-9:
            raw.append((approach[0] + direction[0] * reach, approach[1] + direction[1] * reach))
    return _simplify(raw, obstacles, radius, gap)

