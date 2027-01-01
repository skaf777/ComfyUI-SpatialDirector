"""The heads and trunks of the mannequins: which side is the face must be plain at a glance and from every side.

No eyes, no mouth: MiniMax H3 copies small features of a guide video into the picture. A few hewn planes and two greys do it instead: the face
is light, with the ledge of the brow, the wedge of the nose and the chin; the hair is one dark block over the crown, the back of the head and the
nape; the chest stands forward, the back is flat and darker. Standard library only.
"""

HEAD, TRUNK = (0.100, 0.138, 0.120), (0.235, 0.36, 0.135)   # width, height, depth as shares of the standing height


def _front(width, depth, back=0.0, corner=0.6, side=0.5):
    """A level ring that is flat behind and cut at the front corners, as (right, forward)."""
    return [(-width, back), (-width, depth * side), (-width * corner, depth), (width * corner, depth), (width, depth * side), (width, back)]


def _rear(width, depth, front=0.0, corner=0.68):
    return [(width, front), (width, -depth * 0.55), (width * corner, -depth), (-width * corner, -depth), (-width, -depth * 0.55), (-width, front)]


def _stack(levels):
    """Skin over level rings [(height, ring)] from below to above, closed at both ends; wound outwards in the axes right, up, back."""
    points, triangles, count = [], [], len(levels[0][1])
    for height, ring in levels:
        points += [[x, height, -forward] for x, forward in ring]
    for k in range(len(levels) - 1):
        for n in range(count):
            a, b = k * count + n, k * count + (n + 1) % count
            triangles += [[a, b, b + count], [a, b + count, a + count]]
    last = (len(levels) - 1) * count
    for n in range(1, count - 1):
        triangles += [[0, n + 1, n], [last, last + n, last + n + 1]]
    volume = sum(points[a][0] * (points[b][1] * points[c][2] - points[b][2] * points[c][1]) + points[a][1] * (points[b][2] * points[c][0] - points[b][0] * points[c][2])
                 + points[a][2] * (points[b][0] * points[c][1] - points[b][1] * points[c][0]) for a, b, c in triangles)
    return points, triangles if volume > 0 else [t[::-1] for t in triangles]


def _joined(*meshes):
    points, triangles = [], []
    for mesh, faces in meshes:
        triangles += [[n + len(points) for n in face] for face in faces]
        points += mesh
    return points, triangles


# Shares of the box of a head or trunk, measured from its middle.
FACE = _joined(
    _stack([(-0.50, _front(0.26, 0.34)), (-0.36, _front(0.36, 0.45)), (-0.10, _front(0.46, 0.40)), (0.05, _front(0.48, 0.33)), (0.14, _front(0.48, 0.34)),
            (0.19, _front(0.49, 0.48)), (0.36, _front(0.47, 0.45))]),
    _stack([(-0.16, [(-0.13, 0.30), (-0.02, 0.59), (0.02, 0.59), (0.13, 0.30)]), (-0.11, [(-0.12, 0.30), (-0.02, 0.59), (0.02, 0.59), (0.12, 0.30)]),
            (0.16, [(-0.06, 0.30), (-0.02, 0.45), (0.02, 0.45), (0.06, 0.30)])]))
HAIR = _joined(
    _stack([(-0.42, _rear(0.33, 0.34)), (-0.12, _rear(0.50, 0.50, 0.03)), (0.18, _rear(0.53, 0.55, 0.05)), (0.36, _rear(0.52, 0.53, 0.06))]),
    _stack([(height, [(-wide, -rear * 0.55), (-wide, front * 0.6), (-wide * 0.62, front), (wide * 0.62, front), (wide, front * 0.6), (wide, -rear * 0.55), (wide * 0.68, -rear), (-wide * 0.68, -rear)])
            for height, wide, front, rear in ((0.335, 0.50, 0.455, 0.53), (0.45, 0.45, 0.39, 0.46), (0.53, 0.28, 0.20, 0.28))]))
CHEST = _stack([(-0.50, _front(0.41, 0.36)), (-0.22, _front(0.38, 0.38)), (0.14, _front(0.48, 0.66, corner=0.5)), (0.36, _front(0.50, 0.50)), (0.50, _front(0.40, 0.26))])
BACK = _stack([(-0.50, _rear(0.41, 0.40)), (-0.22, _rear(0.38, 0.40)), (0.18, _rear(0.50, 0.47)), (0.40, _rear(0.50, 0.44)), (0.50, _rear(0.40, 0.28))])


def sized(mesh, size, place=(0.0, 0.0, 0.0)):
    """A part in metres in the axes right, up, back."""
    return [[p[k] * size[k] + place[k] for k in range(3)] for p in mesh[0]], mesh[1]


def body(tall):
    """(face, hair, chest, back) for somebody who walks, about the middle of the head and of the trunk."""
    head, trunk = [v * tall for v in HEAD], [v * tall for v in TRUNK]
    return [sized(FACE, head), sized(HAIR, head), sized(CHEST, trunk), sized(BACK, trunk)]


def _box(x, y, z, w, h, d):
    """A plain limb; z runs forward."""
    return _stack([(y + side * h / 2, [(x - w / 2, z - d / 2), (x - w / 2, z + d / 2), (x + w / 2, z + d / 2), (x + w / 2, z - d / 2)]) for side in (-1, 1)])


def sitting(top, seat, floor):
    """(light, dark) mesh of somebody whose body box hangs at seat height: thighs forward, feet on the floor, hands on the knees."""
    tall = (top - floor) / 0.77
    knee, head, neck = seat + 0.05 * tall, 0.135 * tall, 0.03 * tall
    trunk = top - head - neck - seat
    size, at = [v * tall for v in HEAD], (0.0, top - head / 2, -0.01 * tall)
    core, mid = [TRUNK[0] * tall, trunk, TRUNK[2] * tall], (0.0, seat + trunk / 2, 0.0)
    light = [sized(FACE, size, at), sized(CHEST, core, mid), _box(0, top - head - neck / 2, 0, 0.05 * tall, neck * 1.4, 0.05 * tall)]
    for side in (-1, 1):
        x, arm = side * 0.065 * tall, side * 0.145 * tall
        light += [_box(x, knee, 0.15 * tall, 0.085 * tall, 0.085 * tall, 0.27 * tall), _box(x, (knee + floor) / 2, 0.26 * tall, 0.065 * tall, max(0.02, knee - floor), 0.07 * tall),
                  _box(x, floor + 0.02 * tall, 0.30 * tall, 0.065 * tall, 0.04 * tall, 0.14 * tall), _box(arm, seat + 0.62 * trunk, 0.01 * tall, 0.055 * tall, 0.72 * trunk, 0.06 * tall),
                  _box(side * 0.12 * tall, knee + 0.07 * tall, 0.11 * tall, 0.045 * tall, 0.045 * tall, 0.2 * tall)]
    return _joined(*light), _joined(sized(HAIR, size, at), sized(BACK, core, mid))
