"""Find cloth edges entering the convex Panda collision shapes."""

import warp as wp


@wp.kernel
def clip_robot_edges(
    cloth: wp.array[wp.vec3],
    edges: wp.array2d[wp.int64],
    first_body: wp.array[wp.vec3],
    next_body: wp.array[wp.vec3],
    body_faces: wp.array2d[wp.int32],
    face_offsets: wp.array[wp.int32],
    bounds_lo: wp.array2d[wp.float32],
    bounds_hi: wp.array2d[wp.float32],
    offset: int,
    points: wp.array2d[wp.vec3],
    displacement: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
):
    edge, shape = wp.tid()
    a, b = cloth[edges[edge, 0]], cloth[edges[edge, 1]]
    for axis in range(3):
        if wp.min(a[axis], b[axis]) >= bounds_hi[shape, axis] or wp.max(a[axis], b[axis]) <= bounds_lo[shape, axis]:
            return
    enter, leave = float(0.0), float(1.0)
    first, last = face_offsets[shape], face_offsets[shape + 1]
    direction = b - a
    for face in range(first, last):
        p = next_body[body_faces[face, 0]]
        q = next_body[body_faces[face, 1]]
        r = next_body[body_faces[face, 2]]
        n = wp.normalize(wp.cross(q - p, r - p))
        gap = wp.dot(a - p, n)
        slope = wp.dot(direction, n)
        if slope > 0.0:
            leave = wp.min(leave, -gap / slope)
        elif slope < 0.0:
            enter = wp.max(enter, -gap / slope)
        elif gap >= 0.0:
            return
        if enter >= leave:
            return
    witness = a + direction * ((enter + leave) * 0.5)
    worst, chosen = float(-1.0e8), int(-1)
    normal = wp.vec3(0.0)
    for face in range(first, last):
        p = next_body[body_faces[face, 0]]
        q = next_body[body_faces[face, 1]]
        r = next_body[body_faces[face, 2]]
        n = wp.normalize(wp.cross(q - p, r - p))
        gap = wp.dot(witness - p, n)
        if gap > worst:
            worst, chosen, normal = gap, face, n
    midpoint = (a + b) * 0.5
    index = offset + edge
    if chosen < 0 or worst >= 0.0 or worst >= wp.dot(midpoint - points[index, shape], normals[index, shape]):
        return
    i, j, k = body_faces[chosen, 0], body_faces[chosen, 1], body_faces[chosen, 2]
    origin = next_body[i]
    second = next_body[j]
    third = next_body[k]
    pq, pr = second - origin, third - origin
    delta = witness - origin - worst * normal
    d00, d01, d11 = wp.dot(pq, pq), wp.dot(pq, pr), wp.dot(pr, pr)
    d20, d21 = wp.dot(delta, pq), wp.dot(delta, pr)
    det = d00 * d11 - d01 * d01
    if det <= 1.0e-24:
        return
    v, w = (d11 * d20 - d01 * d21) / det, (d00 * d21 - d01 * d20) / det
    points[index, shape] = midpoint - worst * normal
    displacement[index, shape] = ((origin - first_body[i]) * (1.0 - v - w)
                                  + (second - first_body[j]) * v + (third - first_body[k]) * w)
    normals[index, shape] = normal
