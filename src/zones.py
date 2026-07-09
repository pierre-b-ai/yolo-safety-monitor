from typing import List, Optional, Tuple


Point = Tuple[int, int]
Polygon = List[Point]
Box = Tuple[int, int, int, int]


def _polygon_from_points_object(obj: dict) -> Optional[Polygon]:
    points = obj.get("points", [])
    if len(points) < 3:
        return None

    left = obj.get("left", 0)
    top = obj.get("top", 0)
    path_offset = obj.get("pathOffset", {"x": 0, "y": 0})

    polygon: Polygon = []

    for point in points:
        x = left + point["x"] - path_offset.get("x", 0)
        y = top + point["y"] - path_offset.get("y", 0)
        polygon.append((int(round(x)), int(round(y))))

    return polygon


def _polygon_from_path_object(obj: dict) -> Optional[Polygon]:
    """
    Extracts polygon coordinates from a Fabric.js path object.

    Important:
    Path coordinates are often already expressed in canvas coordinates.
    We do not add left/top here to avoid shifting the polygon.
    """
    path = obj.get("path", [])
    if not path:
        return None

    polygon: Polygon = []

    for command in path:
        if len(command) >= 3 and command[0] in ["M", "L"]:
            x = command[1]
            y = command[2]
            polygon.append((int(round(x)), int(round(y))))

    if len(polygon) >= 2 and polygon[0] == polygon[-1]:
        polygon = polygon[:-1]

    if len(polygon) >= 3:
        return polygon

    return None


def _polygon_from_rect_object(obj: dict) -> Optional[Polygon]:
    left = int(round(obj.get("left", 0)))
    top = int(round(obj.get("top", 0)))
    width = int(round(obj.get("width", 0) * obj.get("scaleX", 1)))
    height = int(round(obj.get("height", 0) * obj.get("scaleY", 1)))

    if width <= 0 or height <= 0:
        return None

    return [
        (left, top),
        (left + width, top),
        (left + width, top + height),
        (left, top + height),
    ]


def _extract_from_object(obj: dict) -> Optional[Polygon]:
    obj_type = obj.get("type")

    if obj_type == "polygon":
        return _polygon_from_points_object(obj)

    if obj_type == "path":
        return _polygon_from_path_object(obj)

    if obj_type == "rect":
        return _polygon_from_rect_object(obj)

    return None


def extract_polygon_from_canvas(canvas_json: dict) -> Optional[Polygon]:
    """
    Extracts the latest valid polygon-like object from the canvas JSON output.
    """
    if not canvas_json:
        return None

    objects = canvas_json.get("objects", [])
    if not objects:
        return None

    for obj in reversed(objects):
        polygon = _extract_from_object(obj)

        if polygon is not None and len(polygon) >= 3:
            return polygon

    return None


def point_on_segment(point: Point, a: Point, b: Point) -> bool:
    """
    Returns True if point lies exactly on segment AB.
    Useful for boundary cases: a foot point on the zone border should count as inside.
    """
    px, py = point
    ax, ay = a
    bx, by = b

    cross = (py - ay) * (bx - ax) - (px - ax) * (by - ay)
    if abs(cross) > 1e-9:
        return False

    return min(ax, bx) <= px <= max(ax, bx) and min(ay, by) <= py <= max(ay, by)


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """
    Ray casting algorithm.
    Points on the polygon border are considered inside.
    """
    x, y = point
    inside = False

    n = len(polygon)
    if n < 3:
        return False

    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]

        if point_on_segment(point, a, b):
            return True

    p1x, p1y = polygon[0]

    for i in range(n + 1):
        p2x, p2y = polygon[i % n]

        if min(p1y, p2y) < y <= max(p1y, p2y):
            if x <= max(p1x, p2x):
                if p1y != p2y:
                    x_intersection = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                else:
                    x_intersection = p1x

                if p1x == p2x or x <= x_intersection:
                    inside = not inside

        p1x, p1y = p2x, p2y

    return inside


def get_bottom_box_points(box_xyxy: Box) -> List[Point]:
    """
    Returns three bottom points of a bounding box:
    bottom-left, bottom-center, bottom-right.

    This is more conservative than using only the bottom-center point.
    """
    x1, y1, x2, y2 = box_xyxy

    return [
        (x1, y2),
        (int((x1 + x2) / 2), y2),
        (x2, y2),
    ]


def get_box_corners(box_xyxy: Box) -> Polygon:
    x1, y1, x2, y2 = box_xyxy

    return [
        (x1, y1),
        (x2, y1),
        (x2, y2),
        (x1, y2),
    ]


def segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    """
    Returns True if segment AB intersects segment CD.
    """

    def orientation(p: Point, q: Point, r: Point) -> int:
        value = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])

        if abs(value) < 1e-9:
            return 0

        return 1 if value > 0 else 2

    o1 = orientation(a, b, c)
    o2 = orientation(a, b, d)
    o3 = orientation(c, d, a)
    o4 = orientation(c, d, b)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and point_on_segment(c, a, b):
        return True

    if o2 == 0 and point_on_segment(d, a, b):
        return True

    if o3 == 0 and point_on_segment(a, c, d):
        return True

    if o4 == 0 and point_on_segment(b, c, d):
        return True

    return False


def polygons_intersect(poly_a: Polygon, poly_b: Polygon) -> bool:
    """
    Returns True if two polygons overlap or touch.
    """
    if len(poly_a) < 3 or len(poly_b) < 3:
        return False

    # A point of A inside B
    for point in poly_a:
        if point_in_polygon(point, poly_b):
            return True

    # A point of B inside A
    for point in poly_b:
        if point_in_polygon(point, poly_a):
            return True

    # Edges intersect
    for i in range(len(poly_a)):
        a1 = poly_a[i]
        a2 = poly_a[(i + 1) % len(poly_a)]

        for j in range(len(poly_b)):
            b1 = poly_b[j]
            b2 = poly_b[(j + 1) % len(poly_b)]

            if segments_intersect(a1, a2, b1, b2):
                return True

    return False


def box_intersects_polygon(box_xyxy: Box, polygon: Polygon) -> bool:
    """
    Returns True if a bounding box intersects a polygonal zone.
    """
    box_polygon = get_box_corners(box_xyxy)
    return polygons_intersect(box_polygon, polygon)