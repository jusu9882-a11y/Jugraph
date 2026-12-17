"""Wavefront OBJ mesh import and export."""

from pathlib import Path
import math

from ._native import Mesh, Vec2, Vec3, Vertex


def _number(token, path, line_number):
    try:
        value = float(token)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_number}: invalid numeric value {token!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{path}:{line_number}: numeric values must be finite")
    return value


def _resolve_index(token, count, path, line_number, kind):
    try:
        index = int(token)
    except ValueError as exc:
        raise ValueError(f"{path}:{line_number}: invalid {kind} index {token!r}") from exc
    if index == 0:
        raise ValueError(f"{path}:{line_number}: OBJ indices are never zero")
    resolved = index - 1 if index > 0 else count + index
    if resolved < 0 or resolved >= count:
        raise ValueError(f"{path}:{line_number}: {kind} index {index} is out of range")
    return resolved


def _triangulate_face(face, vertices, path, line_number):
    """Triangulate a simple planar polygon with ear clipping."""
    points = [vertices[index].position for index in face]
    normal = Vec3()
    for current, following in zip(points, points[1:] + points[:1]):
        normal.x += (current.y - following.y) * (current.z + following.z)
        normal.y += (current.z - following.z) * (current.x + following.x)
        normal.z += (current.x - following.x) * (current.y + following.y)
    components = (abs(normal.x), abs(normal.y), abs(normal.z))
    dominant = components.index(max(components))
    normal_length = normal.length()
    if normal_length <= 1e-12:
        raise ValueError(f"{path}:{line_number}: cannot triangulate a degenerate polygon")

    # OBJ polygon faces are expected to be planar. Reject warped faces instead
    # of silently flattening them during 2D ear clipping.
    unit_normal = normal / normal_length
    extent = max(
        max(point.x for point in points) - min(point.x for point in points),
        max(point.y for point in points) - min(point.y for point in points),
        max(point.z for point in points) - min(point.z for point in points),
        1.0,
    )
    planarity_tolerance = extent * 1e-6
    origin = points[0]
    if any(abs((point - origin).dot(unit_normal)) > planarity_tolerance for point in points[1:]):
        raise ValueError(f"{path}:{line_number}: polygon face is not planar")

    if dominant == 0:
        projected = [(point.y, point.z) for point in points]
    elif dominant == 1:
        projected = [(point.x, point.z) for point in points]
    else:
        projected = [(point.x, point.y) for point in points]

    area_twice = sum(
        current[0] * following[1] - following[0] * current[1]
        for current, following in zip(projected, projected[1:] + projected[:1])
    )
    if abs(area_twice) <= 1e-12:
        raise ValueError(f"{path}:{line_number}: cannot triangulate a zero-area polygon")
    orientation = 1.0 if area_twice > 0.0 else -1.0
    remaining = list(range(len(face)))
    triangles = []

    def cross2(a, b, c):
        return ((b[0] - a[0]) * (c[1] - a[1])
                - (b[1] - a[1]) * (c[0] - a[0]))

    def inside_triangle(point, a, b, c):
        epsilon = 1e-12
        return (
            orientation * cross2(a, b, point) >= -epsilon
            and orientation * cross2(b, c, point) >= -epsilon
            and orientation * cross2(c, a, point) >= -epsilon
        )

    while len(remaining) > 3:
        ear_found = False
        for offset, current_index in enumerate(remaining):
            previous_index = remaining[offset - 1]
            next_index = remaining[(offset + 1) % len(remaining)]
            a = projected[previous_index]
            b = projected[current_index]
            d = projected[next_index]
            corner = orientation * cross2(a, b, d)
            if corner <= 1e-12:
                continue
            if any(
                inside_triangle(projected[candidate], a, b, d)
                for candidate in remaining
                if candidate not in (previous_index, current_index, next_index)
            ):
                continue
            triangles.append((
                face[previous_index], face[current_index], face[next_index]
            ))
            del remaining[offset]
            ear_found = True
            break
        if not ear_found:
            raise ValueError(
                f"{path}:{line_number}: polygon is self-intersecting or cannot be triangulated"
            )

    triangles.append(tuple(face[index] for index in remaining))
    return triangles


def load_obj(path):
    """Load a Wavefront OBJ file into a triangulated :class:`Mesh`.

    Supports positions, UV coordinates, normals, polygon faces, and positive
    or negative OBJ indices. Materials, groups, and object names are ignored.
    """
    source = Path(path)
    try:
        lines = source.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise OSError(f"Unable to read OBJ file {source}: {exc}") from exc

    positions = []
    texcoords = []
    normals = []
    vertices = []
    indices = []
    vertex_map = {}
    needs_normals = False
    missing_normal_vertices = []

    for line_number, raw_line in enumerate(lines, 1):
        line = raw_line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        kind, values = fields[0], fields[1:]
        if kind == "v":
            if len(values) < 3:
                raise ValueError(f"{source}:{line_number}: vertex requires at least 3 values")
            positions.append(Vec3(*(_number(v, source, line_number) for v in values[:3])))
        elif kind == "vt":
            if len(values) < 2:
                raise ValueError(f"{source}:{line_number}: texture coordinate requires 2 values")
            texcoords.append(Vec2(*(_number(v, source, line_number) for v in values[:2])))
        elif kind == "vn":
            if len(values) < 3:
                raise ValueError(f"{source}:{line_number}: normal requires 3 values")
            normals.append(Vec3(*(_number(v, source, line_number) for v in values[:3])))
        elif kind == "f":
            if len(values) < 3:
                raise ValueError(f"{source}:{line_number}: face requires at least 3 vertices")
            face = []
            for spec in values:
                parts = spec.split("/")
                if len(parts) > 3 or not parts[0]:
                    raise ValueError(f"{source}:{line_number}: malformed face vertex {spec!r}")
                p_index = _resolve_index(parts[0], len(positions), source, line_number, "position")
                t_index = None
                n_index = None
                if len(parts) >= 2 and parts[1]:
                    t_index = _resolve_index(parts[1], len(texcoords), source, line_number, "texture")
                if len(parts) == 3 and parts[2]:
                    n_index = _resolve_index(parts[2], len(normals), source, line_number, "normal")
                if n_index is None:
                    needs_normals = True
                key = (p_index, t_index, n_index)
                vertex_index = vertex_map.get(key)
                if vertex_index is None:
                    position = positions[p_index]
                    uv = texcoords[t_index] if t_index is not None else Vec2()
                    normal = normals[n_index] if n_index is not None else Vec3()
                    vertex_index = len(vertices)
                    vertex_map[key] = vertex_index
                    vertices.append(Vertex(position, normal, uv))
                    missing_normal_vertices.append(n_index is None)
                face.append(vertex_index)
            for triangle in _triangulate_face(face, vertices, source, line_number):
                indices.extend(triangle)

    if not indices:
        raise ValueError(f"OBJ file {source} contains no faces")
    mesh = Mesh(vertices, indices)
    if needs_normals:
        mesh.recalculate_normals()
        recalculated_vertices = mesh.vertices
        original_vertices = vertices
        for index, missing in enumerate(missing_normal_vertices):
            if missing:
                original_vertices[index].normal = recalculated_vertices[index].normal
        mesh = Mesh(original_vertices, indices)
    return mesh


def save_obj(mesh, path):
    """Write a :class:`Mesh` as a Wavefront OBJ file.

    Vertex positions, normals, UV coordinates, and triangle indices are
    exported. The OBJ file stores one position/UV/normal record per mesh vertex.
    """
    if not isinstance(mesh, Mesh):
        raise TypeError("mesh must be a jugraph.Mesh")
    if mesh.empty:
        raise ValueError("Cannot export an empty mesh")
    destination = Path(path)
    lines = ["# Exported by JUGRAPH"]
    for vertex in mesh.vertices:
        lines.append(f"v {vertex.position.x:.9g} {vertex.position.y:.9g} {vertex.position.z:.9g}")
    for vertex in mesh.vertices:
        lines.append(f"vt {vertex.uv.x:.9g} {vertex.uv.y:.9g}")
    for vertex in mesh.vertices:
        lines.append(f"vn {vertex.normal.x:.9g} {vertex.normal.y:.9g} {vertex.normal.z:.9g}")
    for offset in range(0, len(mesh.indices), 3):
        face = []
        for index in mesh.indices[offset:offset + 3]:
            obj_index = index + 1
            face.append(f"{obj_index}/{obj_index}/{obj_index}")
        lines.append("f " + " ".join(face))
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as output:
            output.write("\n".join(lines) + "\n")
    except OSError as exc:
        raise OSError(f"Unable to write OBJ file {destination}: {exc}") from exc
    return destination
