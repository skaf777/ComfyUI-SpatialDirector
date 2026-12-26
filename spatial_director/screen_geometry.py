"""Measurements of the existing calibrated raster; no scene geometry is changed."""
import numpy as np
from .projection import project_point
from .render import WIDTH, HEIGHT, _warp_indices


def rays(pose):
    iw, ih, sy, sx = _warp_indices(WIDTH, HEIGHT, pose.distortion)
    x = ((sx + .5) * 2 / iw - 1) * pose.tan_half * (ih / HEIGHT) * (iw / ih)
    y = (1 - (sy + .5) * 2 / ih) * pose.tan_half * (ih / HEIGHT)
    return (np.asarray(pose.forward)[None, None, :] + x[..., None] * np.asarray(pose.right)
            + y[..., None] * np.asarray(pose.up))


def opening(pose, entity, ids, depth, physical, direction=None):
    """Intersect each raster ray with the rectangular centre plane of the proxy."""
    if direction is None:
        direction = rays(pose)
    normal = np.asarray(entity.forward)
    origin = np.asarray(pose.position)
    centre = np.asarray(entity.center)
    denom = direction @ normal
    with np.errstate(divide='ignore', invalid='ignore'):
        t = ((centre - origin) @ normal) / denom
    t = np.where(np.isfinite(t), t, -1)
    point = origin + t[..., None] * direction
    local = point - centre
    mask = ((t > .05) & np.isfinite(t) &
            (np.abs(local @ np.asarray(entity.right)) <= entity.half[0]) &
            (np.abs(local[..., 1]) <= entity.half[1]))
    if not mask.any():
        return None
    y, x = np.nonzero(mask)
    bounds = [round(x.min()/WIDTH, 3), round(y.min()/HEIGHT, 3),
              round((x.max()+1)/WIDTH, 3), round((y.max()+1)/HEIGHT, 3)]
    corners = [project_point(pose, centre + sx * entity.half[0] * np.asarray(entity.right)
                             + np.array([0, sy * entity.half[1], 0]), WIDTH / HEIGHT)
               for sx in (-1, 1) for sy in (-1, 1)]
    raw = None if any(c is None for c in corners) else [round(min(c[0] for c in corners), 3),
          round(min(c[1] for c in corners), 3), round(max(c[0] for c in corners), 3),
          round(max(c[1] for c in corners), 3)]
    # Depth is inverse camera-space Z, the same parameter t used by these rays.
    inverse_z = 1 / np.maximum(t, 1e-9)
    behind = mask & (ids > 0) & (depth > 0) & (depth < inverse_z - 1e-6)
    visibility = {}
    if entity.kind == 'placeholder':
        # A nonphysical landmark owns no ID pixels. Test its projected plane
        # against the same inverse-depth buffer used for the through-plane rays.
        blocked = mask & (depth > inverse_z + 1e-6)
        count = np.count_nonzero(blocked)
        visibility['reference_visibility'] = (
            'visible_sampled' if not count else
            'fully_occluded_sampled' if count == len(x) else 'partly_occluded_sampled')
        visibility['occluders'] = [physical[int(i)-1].key for i in np.unique(ids[blocked]) if i > 0]
    observed = {}
    for value in np.unique(ids[behind]):
        select = behind & (ids == value)
        distances = 1 / depth[select] - t[select]
        observed[physical[int(value)-1].key] = [round(float(distances.min()), 2), round(float(distances.max()), 2)]
    return {'bounds': bounds, 'unclipped_bounds': raw,
            # Retain sub-display precision so a nonzero raster area is not stored as zero.
            'visible_width_pct': round(100*(bounds[2]-bounds[0]), 3),
            'visible_height_pct': round(100*(bounds[3]-bounds[1]), 3),
            'visible_frame_area_pct': round(100*mask.sum()/mask.size, 4),
            'frame_edges': [n for n, hit in [('left', mask[:, 0].any()), ('right', mask[:, -1].any()),
                                             ('top', mask[0].any()), ('bottom', mask[-1].any())] if hit],
            'observed': observed, **visibility}


def body_coverage(pose, entity, rendered, isolated, isolated_depth, direction=None):
    """Approximate vertical bands of the rendered mannequin, not human anatomy."""
    if direction is None:
        direction = rays(pose)
    with np.errstate(divide='ignore', invalid='ignore'):
        y = pose.position[1] + direction[..., 1] / isolated_depth
    height = 2 * entity.half[1]
    base = entity.center[1] - entity.half[1]
    result = {}
    bands = [('head', .84, 1.), ('neck and shoulders', .78, .84),
             ('chest', .64, .78), ('abdomen and waist', .47, .64),
             ('pelvis', .40, .47), ('thighs', .25, .40),
             ('knees', .20, .25), ('lower legs', .04, .20), ('feet', 0., .04)]
    for name, low, high in bands:
        projected = [project_point(pose, (entity.center[0] + sx * entity.half[0] * entity.right[0] + sz * entity.half[2] * entity.forward[0],
                     base + h * height, entity.center[2] + sx * entity.half[0] * entity.right[2] + sz * entity.half[2] * entity.forward[2]), WIDTH / HEIGHT)
                     for h in (low, high) for sx in (-1, 1) for sz in (-1, 1)]
        valid = [p for p in projected if p is not None]
        if not valid:
            result[name] = 'outside or behind camera'
            continue
        xs, ys = [p[0] for p in valid], [p[1] for p in valid]
        if max(xs) < 0 or min(xs) > 1 or max(ys) < 0 or min(ys) > 1:
            result[name] = 'outside frame'
            continue
        band = isolated & (y >= base + low * height) & (y < base + high * height)
        seen = band & rendered
        cropped = len(valid) < len(projected) or min(xs) < 0 or max(xs) > 1 or min(ys) < 0 or max(ys) > 1
        if not band.any():
            status = 'unresolved at raster resolution'
        elif not seen.any():
            status = 'occluded'
        elif (band & ~rendered).any():
            status = 'partially occluded'
        else:
            status = 'visible'
        if cropped:
            status += ', proxy band intersects frame boundary'
        result[name] = status
    return result
