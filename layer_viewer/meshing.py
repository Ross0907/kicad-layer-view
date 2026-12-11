"""Pure NumPy/Shapely meshing kernel: polygons in, triangle arrays out.

This module deliberately imports neither VTK nor PyVista, so worker processes
start quickly. ``geometry`` wraps these arrays in PolyData for display.
Triangulation/slab construction adapted from KiPI by Drew Maatman,
GPL-3.0-or-later, https://github.com/drewsum/KiPI. Coordinates are mm, with
KiCad Y flipped in mesh output.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, Point
from shapely.geometry.base import BaseGeometry

# Keep the original full 64-side circle quality. Speedups come from batching and
# reusing geometry, rather than reducing the visible detail.
CIRCLE_QUAD_SEGS = 16
# Adjacent wall facets turning by less than this share a smoothed normal.
SMOOTH_WALL_COS = math.cos(math.radians(40.))
# Non-axis-aligned edges shorter than this are curve facets, never artwork edges.
LONG_EDGE_MM = .25
# An outer foil (resist-coated) is the longest mesh job of a board. Above this
# many vertices its copper islands are meshed in up to COATED_THREADS groups at
# once; GEOS, earcut and most NumPy work release the GIL. Islands never share
# vertices, so the groups' meshes simply concatenate.
COATED_SPLIT_VERTICES = 40_000
COATED_THREADS = 4


def iter_polygons(geometry):
    if isinstance(geometry, Polygon):
        if not geometry.is_empty:
            yield geometry
    else:
        for part in getattr(geometry, "geoms", []):
            yield from iter_polygons(part)


def poly_to_shapely(poly):
    if len(poly.outline) < 3:
        return Polygon()
    geom = Polygon(poly.outline, [hole for hole in poly.holes if len(hole) >= 3])
    return geom if geom.is_valid else shapely.make_valid(geom)


def polys_to_shapely(polys):
    """Vectorized ``poly_to_shapely`` for many polygons; same validity repair.

    Building rings and polygons in two GEOS calls avoids per-ring Python object
    construction, which otherwise holds the GIL and serializes layer workers.
    """
    coords, ring_of_point, poly_of_ring, kept = [], [], [], 0
    ring = 0
    for poly in polys:
        if len(poly.outline) < 3:
            continue
        for points in (poly.outline, *(hole for hole in poly.holes if len(hole) >= 3)):
            coords.append(np.asarray(points, dtype=np.float64)[:, :2])
            ring_of_point.append(np.full(len(points), ring, dtype=np.int64))
            poly_of_ring.append(kept)
            ring += 1
        kept += 1
    if not kept:
        return []
    rings = shapely.linearrings(np.concatenate(coords), indices=np.concatenate(ring_of_point))
    result = shapely.polygons(rings, indices=np.asarray(poly_of_ring, dtype=np.int64))
    invalid = ~shapely.is_valid(result)
    if invalid.any():
        result[invalid] = shapely.make_valid(result[invalid])
    return list(result)


def polygon_union(geometries):
    return shapely.union_all([p for geom in geometries for p in iter_polygons(geom)])


def disjoint_union(geometries):
    """Union of shapes that usually do not touch (drill holes): exact and fast.

    When no two polygons intersect, their union is simply the MultiPolygon of
    them, which avoids GEOS's cascaded union entirely. Otherwise fall back.
    """
    polygons = [p for geom in geometries for p in iter_polygons(geom)]
    if len(polygons) < 2:
        return shapely.union_all(polygons)
    tree = shapely.STRtree(polygons)
    first, second = tree.query(polygons, predicate="intersects")
    if np.any(first != second):
        return shapely.union_all(polygons)
    return shapely.multipolygons(polygons)


def _triangulate_geos(geom: BaseGeometry) -> Tuple[np.ndarray, np.ndarray]:
    """Constrained Delaunay triangulation of a (multi)polygon.

    Returns ``(points[N,2], triangles[M,3])`` with shared vertices merged.
    """
    # GEOS can triangulate the complete polygon array in one call. Extract its
    # coordinates directly, avoiding thousands of temporary triangle objects
    # and a separate structured NumPy sort for each copper island/drill hole.
    triangles = shapely.constrained_delaunay_triangles(list(iter_polygons(geom)))
    coords, owners = shapely.get_coordinates(triangles, return_index=True)
    if not len(coords):
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64)
    coords = coords.reshape(-1, 4, 2)[:, :3, :].reshape(-1, 2)
    owners = owners.reshape(-1, 4)[:, :3].ravel()
    # Match the previous per-polygon lexicographic vertex order exactly. Include
    # polygon ownership so islands touching at one point never become welded.
    order = np.lexsort((coords[:, 1], coords[:, 0], owners))
    sorted_coords, sorted_owners = coords[order], owners[order]
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = ((sorted_owners[1:] != sorted_owners[:-1])
                | np.any(sorted_coords[1:] != sorted_coords[:-1], axis=1))
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.cumsum(keep) - 1
    return sorted_coords[keep], inverse.reshape(-1, 3)


def _weld(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact duplicate-vertex merge; same order as ``np.unique(axis=0)``, but faster."""
    if len(points) < 2:
        return points, np.arange(len(points), dtype=np.int64)
    order = np.lexsort((points[:, 1], points[:, 0]))
    ordered = points[order]
    keep = np.ones(len(ordered), dtype=bool)
    keep[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    inverse = np.empty(len(ordered), dtype=np.int64)
    inverse[order] = np.cumsum(keep) - 1
    return ordered[keep], inverse


def conform(points, triangles, labels=None, groups=None, seams=None):
    """Remove T-junctions: split any triangle whose edge passes over a vertex.

    Earcut may leave an edge running exactly through a vertex that other
    triangles use (holes bridged along a collinear edge, dropped collinear ring
    vertices, removed zero-area slivers, or two polygons sharing a boundary).
    Extruding such a mesh grows a stray internal wall along that edge. Only
    untwinned edges can be affected, and only where vertices are exactly
    collinear, which earcut itself requires before skipping one (typically the
    straight edges of pads and apertures).
    Every boundary vertex lying exactly on such an edge splits its triangle, so
    shape and area are unchanged. ``groups`` gives each vertex's polygon/island:
    separate islands may touch at a point and must never be stitched together.
    ``seams`` marks vertices made by cutting a polygon into tiles: they can
    sit on any loose edge, short or diagonal, so edges near them are checked too.
    Returns ``(triangles, labels)``; ``labels`` follow their triangle.
    """
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3).copy()
    count = len(points)
    # Twin edges only pair up when every triangle winds the same way.
    p0, p1, p2 = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    clockwise = ((p1[:, 0]-p0[:, 0])*(p2[:, 1]-p0[:, 1]) - (p1[:, 1]-p0[:, 1])*(p2[:, 0]-p0[:, 0])) < 0
    triangles[clockwise] = triangles[clockwise][:, ::-1]
    for _ in range(64):  # until conforming; each round splits a triangle once
        size = len(triangles)
        if not size:
            break
        edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
        key = edges[:, 0] * count + edges[:, 1]
        reverse = np.sort(edges[:, 1] * count + edges[:, 0])
        at = reverse.searchsorted(key)
        untwinned = at == len(reverse)
        inside = ~untwinned
        untwinned[inside] = reverse[at[inside]] != key[inside]
        loose = np.flatnonzero(untwinned)
        if not len(loose):
            break
        start, end = edges[loose, 0], edges[loose, 1]
        a, b = points[start], points[end]
        # Boundary vertices inside each loose edge's bounding box, then an
        # exact collinearity test: the same zero-area test earcut applies.
        span = b - a
        axis_aligned = (span[:, 0] == 0) | (span[:, 1] == 0)
        # Curves are short facets; only straight artwork edges can hide a vertex.
        wanted = axis_aligned | (np.einsum("ij,ij->i", span, span) > LONG_EDGE_MM ** 2)
        if seams is not None and seams.any():
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            boxes = shapely.STRtree(shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1]))
            wanted[boxes.query(shapely.points(points[seams]), predicate="intersects")[1]] = True
        selected = np.flatnonzero(wanted)
        if not len(selected):
            break
        vertices = np.unique(np.concatenate([start, end]))
        tree = shapely.STRtree(shapely.points(points[vertices]))
        low, high = np.minimum(a, b)[selected], np.maximum(a, b)[selected]
        which, hit = tree.query(shapely.box(low[:, 0], low[:, 1], high[:, 0], high[:, 1]),
                                predicate="intersects")
        edge, hit = selected[which], vertices[hit]
        offset = points[hit] - a[edge]
        direction = span[edge]
        along = np.einsum("ij,ij->i", offset, direction)
        cross = direction[:, 0] * offset[:, 1] - direction[:, 1] * offset[:, 0]
        length2 = np.einsum("ij,ij->i", direction, direction)
        on_line = cross == 0
        if seams is not None:
            # Seam vertices were snapped onto the cut and may sit an ulp of
            # the board coordinate off the edge they split. Allow 1 nm of
            # distance (cross / length) whatever the facet length: short arc
            # facets are exactly where an edge-relative bound is too tight.
            on_line |= seams[hit] & (cross * cross <= 1e-18 * length2)
        interior = on_line & (along > 0) & (along < length2)
        # Leave slivers alone: when a triangle's own apex already lies along its
        # loose edge, that edge is the flattened outline, not a hidden junction.
        apex = points[triangles[loose % size].sum(axis=1) - start - end] - a
        flat = np.abs(span[:, 0] * apex[:, 1] - span[:, 1] * apex[:, 0]) <= 1e-12 * np.einsum("ij,ij->i", span, span)
        interior &= ~flat[edge]
        if groups is not None:
            interior &= groups[hit] == groups[start[edge]]
        edge, hit, along = edge[interior], hit[interior], along[interior]
        if not len(edge):
            break
        order = np.lexsort((along, edge))
        edge, hit, along = edge[order], hit[order], along[order]
        breaks = np.flatnonzero(np.diff(edge)) + 1
        updated = triangles
        used, extra, extra_labels = set(), [], []
        for group_edge, chain, distance in zip(edge[np.concatenate([[0], breaks])].tolist(),
                                               np.split(hit, breaks), np.split(along, breaks)):
            triangle = int(loose[group_edge]) % size
            if triangle in used:
                continue  # a second edge of this triangle is handled next round
            used.add(triangle)
            # Coincident vertices of touching islands collapse to one split point.
            keep = np.concatenate([[True], np.diff(distance) > 0])
            first, last = int(start[group_edge]), int(end[group_edge])
            apex = int(updated[triangle].sum()) - first - last
            path = [first, *chain[keep].tolist(), last]
            updated[triangle] = [path[0], path[1], apex]
            for position in range(1, len(path) - 1):
                extra.append([path[position], path[position + 1], apex])
                extra_labels.append(triangle)
        triangles = np.concatenate([updated, np.asarray(extra, dtype=np.int64).reshape(-1, 3)])
        if labels is not None:
            labels = np.concatenate([labels, np.asarray(labels)[extra_labels]])
    return triangles, labels


def _outline_matches(points, triangles, cross, perimeter):
    """True when the triangles' open edges trace exactly the polygon outline.

    A triangulation with a T-junction has an extra unpaired interior edge,
    which makes its open-edge length exceed the polygon's perimeter.
    """
    oriented = triangles.copy()
    flip = cross < 0
    oriented[flip] = oriented[flip][:, ::-1]
    edges = np.concatenate([oriented[:, [0, 1]], oriented[:, [1, 2]], oriented[:, [2, 0]]])
    count = len(points)
    keys = edges[:, 0].astype(np.int64) * count + edges[:, 1]
    reverse = np.sort(edges[:, 1].astype(np.int64) * count + edges[:, 0])
    at = np.minimum(reverse.searchsorted(keys), len(reverse) - 1)
    open_edges = edges[reverse[at] != keys]
    delta = points[open_edges[:, 1]] - points[open_edges[:, 0]]
    return math.isclose(float(np.hypot(delta[:, 0], delta[:, 1]).sum()), perimeter,
                        rel_tol=1e-9, abs_tol=1e-9)


# Earcut bridges every hole into the outline, which gets slow with hundreds of
# holes (a ground pour around every via). Larger polygons are split first.
EARCUT_HOLE_LIMIT = 48


def _split_for_earcut(polygon, cuts):
    """Split a polygon with many holes into pieces with few holes each.

    Cuts are axis-aligned; each is recorded in ``cuts`` as (axis, value) so the
    seam vertices can be snapped exactly onto the cut line afterwards.
    """
    holes = polygon.interiors
    if len(holes) <= EARCUT_HOLE_LIMIT:
        return [polygon]
    minx, miny, maxx, maxy = polygon.bounds
    centers = np.array([ring.coords[0] for ring in holes])
    axis = 0 if maxx - minx >= maxy - miny else 1
    cut = float(np.median(centers[:, axis]))
    cuts.append((axis, cut))
    pad = 1. + max(maxx - minx, maxy - miny)
    half = (shapely.box(minx - pad, miny - pad, cut, maxy + pad) if axis == 0
            else shapely.box(minx - pad, miny - pad, maxx + pad, cut))
    parts = [p for side in (shapely.intersection(polygon, half), shapely.difference(polygon, half))
             for p in iter_polygons(side)]
    if len(parts) < 2 or any(len(p.interiors) >= len(holes) for p in parts):
        return [polygon]  # no progress (degenerate cut); earcut copes, just slower
    return [tile for part in parts for tile in _split_for_earcut(part, cuts)]


def _earcut_polygon(polygon):
    """Earcut one polygon exactly, falling back to GEOS when earcut is unsure."""
    import mapbox_earcut
    rings = [np.asarray(ring.coords, dtype=np.float64)[:-1]
             for ring in (polygon.exterior, *polygon.interiors)]
    points = np.concatenate(rings)
    ends = np.cumsum([len(ring) for ring in rings], dtype=np.uint32)
    triangles = mapbox_earcut.triangulate_float64(points, ends).reshape(-1, 3)
    points, inverse = _weld(points)
    triangles = inverse[triangles]
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    cross = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    # A zero-area triangle means earcut met (nearly) collinear vertices;
    # removing it would leave a T-junction that a float-exact repair cannot
    # always see, so use the constrained triangulation for that polygon.
    degenerate = bool((cross == 0).any())
    triangles = triangles[cross != 0]
    if not math.isclose(float(np.abs(cross).sum()) / 2, polygon.area, rel_tol=1e-9, abs_tol=1e-9) or (
            degenerate and not _outline_matches(points, triangles, cross[cross != 0], polygon.length)):
        points, triangles = _triangulate_geos(polygon)
    return points, triangles


def triangulate(geom: BaseGeometry, conforming: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Triangulate exact boundary vertices, avoiding costly Delaunay refinement.

    Earcut handles holes using the same full-detail polygon rings; polygons
    with many holes are first split into tiles. Every result is checked
    against the polygon area; exceptional shapes use GEOS instead. Vertices
    are welded exactly, without coordinate rounding or simplification, and the
    result is conforming: no triangle edge passes over another vertex.
    """
    points, triangles, seams, groups = triangulate_tiles(geom)
    if not conforming or not len(triangles):
        return points, triangles
    return points, conform(points, triangles, groups=groups, seams=seams)[0]


def triangulate_tiles(geom: BaseGeometry):
    """Non-conforming triangulation: ``(points, triangles, seams, groups)``.

    ``seams`` marks vertices lying on a tile cut, ``groups`` gives each
    vertex's polygon; both feed :func:`conform`.
    """
    vertices, indices, seam_masks, offset = [], [], [], 0
    for polygon in iter_polygons(geom):
        cuts = []
        tiles = [_earcut_polygon(tile) for tile in _split_for_earcut(polygon, cuts)]
        tiles = [(p, t) for p, t in tiles if len(t)]
        for p, _ in tiles:
            # Intersection points on a seam can differ from the cut value by an
            # ulp; put them exactly on it so the conforming pass can join the
            # two sides (the shapes move by at most a nanometre).
            for axis, value in cuts:
                near = np.abs(p[:, axis] - value) <= 1e-9 * max(1., abs(value))
                p[near, axis] = value
        if not tiles:
            continue
        if len(tiles) == 1:
            points, triangles = tiles[0]
        else:
            # Weld the tiles of one polygon back together along their seams.
            starts = np.cumsum([0] + [len(p) for p, _ in tiles[:-1]])
            stacked = np.concatenate([p for p, _ in tiles])
            for axis, value in cuts:
                # Both sides of a cut get their crossing points from separate
                # GEOS operations, which can differ by an ulp along the cut.
                # Merge seam vertices closer than 1 nm so the tiles weld.
                on = np.flatnonzero(stacked[:, axis] == value)
                if len(on) < 2:
                    continue
                along = stacked[on, 1 - axis]
                order = np.argsort(along, kind="stable")
                ordered = along[order]
                start = np.concatenate([[True], np.diff(ordered) > 1e-9 * np.maximum(1., np.abs(ordered[1:]))])
                stacked[on[order], 1 - axis] = ordered[start][np.cumsum(start) - 1]
            points, inverse = _weld(stacked)
            triangles = inverse[np.concatenate([t + start for (_, t), start in zip(tiles, starts)])]
            triangles = triangles[(triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2])
                                  & (triangles[:, 0] != triangles[:, 2])]
        seam = np.zeros(len(points), dtype=bool)
        for axis, value in cuts:
            seam |= points[:, axis] == value
        vertices.append(points)
        indices.append(triangles + offset)
        seam_masks.append(seam)
        offset += len(points)
    if not indices:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)
    groups = np.repeat(np.arange(len(vertices)), [len(chunk) for chunk in vertices])
    return np.concatenate(vertices), np.concatenate(indices), np.concatenate(seam_masks), groups


def slab_arrays(pts2: np.ndarray, tris: np.ndarray, z_bottom: float, thickness: float,
                smooth: bool = True):
    """Closed slab from a 2D triangulation in KiCad coordinates (y is flipped here).

    Bottom and top faces reuse the triangles; side walls are quads on the boundary
    edges (edges used by exactly one triangle). Winding is made consistent so all
    normals point outward, which keeps shading and volume correct.

    Returns ``(points, triangles, normals, source)``: ``source`` gives, for each
    output face, the index of the input triangle, so
    per-triangle data can be carried onto the slab. Face order is always bottom
    caps, top caps, then walls. The first ``2 * len(pts2)`` points are the cap
    vertices (bottom copy then top copy).

    With ``smooth`` (tall walls: board edges, holes, barrels, fills), side walls
    own separate vertices with horizontal normals, averaged across gentle
    corners (round holes, arcs) and split at sharp ones, so curved walls shade
    smoothly like KiCad's own viewer while flat faces stay crisp. The surface
    stays geometrically closed. Without it (35 µm copper foils, where smoothing
    is invisible), walls share the cap vertices and ``normals`` is None, keeping
    the vertex count and GPU memory at half.
    """
    # Mesh coordinates flip y, so make triangles counter-clockwise in (x, -y).
    xy = np.column_stack([pts2[:, 0], -pts2[:, 1]])
    a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    tris = tris.copy()
    cw = cross < 0
    tris[cw] = tris[cw][:, ::-1]
    n = len(xy)
    m = len(tris)
    pts = np.vstack([np.column_stack([xy, np.full(n, z_bottom)]),
                     np.column_stack([xy, np.full(n, z_bottom + thickness)])])
    bottom = tris[:, ::-1]                       # faces down
    top = tris + n                               # faces up
    # Directed edges of CCW triangles; boundary edges have no reversed twin.
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e_tri = np.tile(np.arange(m), 3)
    key = e[:, 0].astype(np.int64) * n + e[:, 1]
    rkey = e[:, 1].astype(np.int64) * n + e[:, 0]
    # Sorting only the reverse keys avoids np.isin's duplicate elimination and
    # combined sort, while retaining identical membership for repeated edges.
    reverse = np.sort(rkey)
    matches = reverse.searchsorted(key)
    is_boundary = matches == len(reverse)
    in_range = ~is_boundary
    is_boundary[in_range] = reverse[matches[in_range]] != key[in_range]
    boundary = e[is_boundary]
    wall_tri = e_tri[is_boundary]
    i, j = boundary[:, 0], boundary[:, 1]
    source = np.concatenate([np.arange(m), np.arange(m), wall_tri, wall_tri])
    if not smooth:
        # Outward wall for a CCW boundary edge i->j: (i, j, j+n) and (i, j+n, i+n).
        walls = np.concatenate([np.column_stack([i, j, j + n]), np.column_stack([i, j + n, i + n])])
        return pts, np.concatenate([bottom, top, walls]), None, source
    count = len(boundary)
    # Outward normal of a CCW boundary edge i->j is (dy, -dx).
    delta = xy[j] - xy[i]
    length = np.hypot(delta[:, 0], delta[:, 1])
    edge_normal = np.column_stack([delta[:, 1], -delta[:, 0]])
    edge_normal /= np.where(length > 0, length, 1.)[:, None]
    # The edge leaving vertex j continues this edge's wall when the boundary is
    # a simple loop there (one edge in, one out) and the turn is gentle.
    outgoing = np.bincount(i, minlength=n)
    incoming = np.bincount(j, minlength=n)
    order = np.argsort(i, kind="stable")
    following = order[np.minimum(np.searchsorted(i[order], j), max(count - 1, 0))] if count else order
    smooth = ((outgoing[j] == 1) & (incoming[j] == 1) & (length > 0)
              & (i[following] == j) if count else np.zeros(0, dtype=bool))
    smooth[smooth] = np.einsum("ij,ij->i", edge_normal[smooth],
                               edge_normal[following[smooth]]) >= SMOOTH_WALL_COS
    smooth[smooth] = length[following[smooth]] > 0
    # Wall vertex k sits at the start of edge k. A sharp end gets its own vertex.
    sharp = np.flatnonzero(~smooth)
    end = np.empty(count, dtype=np.int64)
    end[smooth] = following[smooth]
    end[sharp] = count + np.arange(len(sharp))
    wall_xy = np.concatenate([xy[i], xy[j[sharp]]])
    wall_normal = np.concatenate([edge_normal, edge_normal[sharp]])
    np.add.at(wall_normal, following[smooth], edge_normal[smooth])
    norm = np.hypot(wall_normal[:, 0], wall_normal[:, 1])
    wall_normal /= np.where(norm > 0, norm, 1.)[:, None]
    w = len(wall_xy)
    pts = np.vstack([pts,
                     np.column_stack([wall_xy, np.full(w, z_bottom)]),
                     np.column_stack([wall_xy, np.full(w, z_bottom + thickness)])])
    start_bottom = 2 * n + np.arange(count)
    end_bottom = 2 * n + end
    walls = np.concatenate([np.column_stack([start_bottom, end_bottom, end_bottom + w]),
                            np.column_stack([start_bottom, end_bottom + w, start_bottom + w])])
    allf = np.concatenate([bottom, top, walls])
    normals = np.zeros((len(pts), 3), dtype=np.float32)
    normals[:n, 2] = -1.
    normals[n:2 * n, 2] = 1.
    normals[2 * n:2 * n + w, :2] = wall_normal
    normals[2 * n + w:, :2] = wall_normal
    return pts, allf, normals, source


def _island_groups(islands, count):
    """Split islands into at most ``count`` groups of similar vertex count."""
    weights = shapely.get_num_coordinates(islands)
    groups, loads = [[] for _ in range(count)], [0] * count
    for index in np.argsort(-weights, kind="stable"):
        target = loads.index(min(loads))
        groups[target].append(islands[index])
        loads[target] += int(weights[index])
    return [shapely.multipolygons(group) for group in groups if group]


def coated_slab_arrays(geom: BaseGeometry, z_bottom: float, thickness: float,
                       coatings: dict, check_cancel=None, smooth: bool = False):
    """One copper solid with exact resist coverage on its outward faces.

    Partition the planar triangulation along mask apertures before extrusion,
    welding the shared boundary so the partition never becomes an internal
    wall or an overlapping cap. Opposite faces remain ordinary metal. Keeping
    this on cells preserves full-detail edges without a sampled material map.
    Large multi-island foils are meshed as island groups in parallel threads.
    """
    islands = list(iter_polygons(geom))
    if not islands:
        return None
    # One dominant island (a board-wide mask) is tiled instead of grouped.
    if (len(islands) < 2 or shapely.get_num_coordinates(geom) < COATED_SPLIT_VERTICES
            or _tile_partition(islands, coatings)):
        return _coated_slab_arrays(geom, islands, z_bottom, thickness, coatings, check_cancel, smooth)
    from concurrent.futures import ThreadPoolExecutor
    groups = _island_groups(islands, COATED_THREADS)
    # GEOS builds a prepared geometry's indexes lazily and not thread-safely:
    # every further thread gets its own exact (WKB round-trip) prepared copy.
    encoded = {name: shapely.to_wkb(mask) for name, mask in coatings.items()}

    def own_coatings(index):
        if index == 0:
            return coatings
        copies = {name: shapely.from_wkb(data) for name, data in encoded.items()}
        shapely.prepare(list(copies.values()))
        return copies

    def mesh_group(index):
        group = groups[index]
        return _coated_slab_arrays(group, list(iter_polygons(group)), z_bottom, thickness,
                                   own_coatings(index), check_cancel, smooth, tile=False)

    with ThreadPoolExecutor(len(groups), thread_name_prefix="coated-foil") as pool:
        results = [r for r in pool.map(mesh_group, range(len(groups))) if r is not None]
    if not results:
        return None
    offsets = np.cumsum([0] + [len(r[0]) for r in results[:-1]])
    points = np.concatenate([r[0] for r in results])
    triangles = np.concatenate([r[1] + offset for r, offset in zip(results, offsets)])
    normals = None if results[0][2] is None else np.concatenate([r[2] for r in results])
    coverage = {name: np.concatenate([r[3][name] for r in results]) for name in coatings}
    return points, triangles, normals, coverage


def _piece_tiles(pieces):
    """``triangulate_tiles`` of every piece, in order; threads for many pieces."""
    if len(pieces) < 64:
        return [triangulate_tiles(piece) for piece in pieces]
    from concurrent.futures import ThreadPoolExecutor
    chunks = [pieces[i::COATED_THREADS] for i in range(COATED_THREADS)]
    with ThreadPoolExecutor(COATED_THREADS, thread_name_prefix="coated-tiles") as pool:
        done = list(pool.map(lambda chunk: [triangulate_tiles(piece) for piece in chunk], chunks))
    result = [None] * len(pieces)
    for start, chunk in enumerate(done):
        result[start::COATED_THREADS] = chunk
    return result


def _partition(geom, coatings, check_cancel, prepared=True):
    """``{flags: region}``: ``geom`` split by every coating (bit i = coating i covers)."""
    groups = {0: geom}
    for index, mask in enumerate(coatings.values()):
        if check_cancel is not None:
            check_cancel()
        partition = {}
        for flags, region in groups.items():
            if prepared and mask.covers(region):
                partition[flags | (1 << index)] = region
            elif prepared and mask.disjoint(region):
                partition[flags] = region
            else:
                for part, covered in ((shapely.intersection(region, mask), 1 << index),
                                      (shapely.difference(region, mask), 0)):
                    if not part.is_empty:
                        partition[flags | covered] = part
        groups = partition
    return groups


# A single region with more vertices than this (a board-wide solder mask) is
# partitioned in TILE_GRID x TILE_GRID tiles on threads: GEOS overlays run one
# core each and release the GIL.
TILED_PARTITION_VERTICES = 40_000
TILE_GRID = 4


def _tile_partition(islands, coatings):
    """One island dominates and the overlay against the coatings is large."""
    sizes = shapely.get_num_coordinates(islands)
    work = int(sizes.sum()) + sum(int(shapely.get_num_coordinates(mask)) for mask in coatings.values())
    return work > TILED_PARTITION_VERTICES and sizes.max() * 2 > sizes.sum()


def _tiled_partition(geom, coatings, check_cancel):
    """``_partition`` per tile, in parallel. Returns ``(groups list, cut xs, cut ys)``."""
    from concurrent.futures import ThreadPoolExecutor
    x0, y0, x1, y1 = geom.bounds
    xs = np.linspace(x0, x1, TILE_GRID + 1)
    ys = np.linspace(y0, y1, TILE_GRID + 1)
    # Cuts sit exactly on these coordinates; outer edges are padded so the
    # board boundary is never cut.
    edges_x = [x0 - 1.] + list(xs[1:-1]) + [x1 + 1.]
    edges_y = [y0 - 1.] + list(ys[1:-1]) + [y1 + 1.]
    boxes = [shapely.box(edges_x[i], edges_y[j], edges_x[i + 1], edges_y[j + 1])
             for i in range(TILE_GRID) for j in range(TILE_GRID)]
    encoded = {name: shapely.to_wkb(mask) for name, mask in coatings.items()}

    def tile(box):
        if check_cancel is not None:
            check_cancel()
        region = shapely.intersection(geom, box)
        if region.is_empty:
            return {}
        # Each thread clips its own copies: prepared GEOS indexes are not
        # thread-safe, and clipped coatings make the overlays small.
        local = {name: shapely.intersection(shapely.from_wkb(data), box) for name, data in encoded.items()}
        return _partition(region, local, None, prepared=False)

    with ThreadPoolExecutor(min(COATED_THREADS * 2, len(boxes)), thread_name_prefix="mask-tiles") as pool:
        results = list(pool.map(tile, boxes))
    return results, np.asarray(edges_x[1:-1]), np.asarray(edges_y[1:-1])


def _snap_to_cuts(points, values, cuts, tolerance=1e-7):
    """Move coordinates within ``tolerance`` of a tile cut exactly onto it."""
    if not len(cuts):
        return np.zeros(len(points), dtype=bool)
    nearest = cuts[np.abs(values[:, None] - cuts[None, :]).argmin(axis=1)]
    near = np.abs(values - nearest) <= tolerance
    values[near] = nearest[near]
    return near


def _coated_slab_arrays(geom, islands, z_bottom, thickness, coatings, check_cancel, smooth, tile=True):
    names = tuple(coatings)
    # Partition the whole layer once per coating. Two overlays of the complete
    # foil are far cheaper than hundreds of per-island overlays against the
    # board-sized mask, and they node shared boundaries identically.
    cut_x = cut_y = None
    if tile and _tile_partition(islands, coatings):
        tiles, cut_x, cut_y = _tiled_partition(geom, coatings, check_cancel)
    else:
        tiles = [_partition(geom, coatings, check_cancel)]
    pieces, piece_flags = [], []
    for groups in tiles:
        for flags, region in groups.items():
            polygons = list(iter_polygons(region))
            pieces.extend(polygons)
            piece_flags.extend([flags] * len(polygons))
    if check_cancel is not None:
        check_cancel()
    # Each piece lies inside exactly one original island; islands never share area.
    owner = np.zeros(len(pieces), dtype=np.int64)
    if len(islands) > 1:
        probe, hit = shapely.STRtree(islands).query(shapely.point_on_surface(pieces),
                                                     predicate="intersects")
        owner[probe[::-1]] = hit[::-1]  # first match wins for points on a shared vertex
    points, triangles, labels, owners, seams = [], [], [], [], []
    offset = 0
    # Pieces of one partitioned island share boundary vertices; the conforming
    # pass after welding ties them together, so fast earcut serves every piece.
    for k, (vertices, faces, seam, _) in enumerate(_piece_tiles(pieces)):
        if not len(faces):
            continue
        points.append(vertices)
        seams.append(seam)
        triangles.append(faces + offset)
        labels.append(np.full(len(faces), piece_flags[k], dtype=np.uint8))
        owners.append(np.full(len(vertices), owner[k], dtype=np.int64))
        offset += len(vertices)
    if not triangles:
        return None
    # Weld within each original copper island only: separate islands that
    # touch at one point must not become a non-manifold vertex.
    raw, island = np.concatenate(points), np.concatenate(owners)
    if cut_x is not None:
        # Both sides of a tile cut must weld: put their vertices exactly on it
        # and let conform() check the loose edges there.
        raw = np.array(raw, dtype=np.float64)
        on_cut = _snap_to_cuts(raw, raw[:, 0], cut_x) | _snap_to_cuts(raw, raw[:, 1], cut_y)
        seams = [np.concatenate(seams) | on_cut]
    order = np.lexsort((raw[:, 1], raw[:, 0], island))
    ordered, ordered_island = raw[order], island[order]
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = (ordered_island[1:] != ordered_island[:-1]) | np.any(ordered[1:] != ordered[:-1], axis=1)
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.cumsum(keep) - 1
    faces, flags = inverse[np.concatenate(triangles)], np.concatenate(labels)
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    seam = np.zeros(int(keep.sum()), dtype=bool)
    seam[inverse[np.flatnonzero(np.concatenate(seams))]] = True
    faces, flags = conform(ordered[keep], faces[valid], flags[valid], groups=ordered_island[keep], seams=seam)
    if not len(faces):
        return None
    points, triangles, normals, _ = slab_arrays(ordered[keep], faces, z_bottom, thickness, smooth)
    count = len(faces)
    coverage = {}
    for index, name in enumerate(names):
        values = np.zeros(len(triangles), dtype=np.uint8)
        start = count if name.startswith("F.") else 0
        values[start:start + count] = (flags & (1 << index)) != 0
        coverage[name] = values
    return points, triangles, normals, coverage


def circle(position, radius):
    return Point(position).buffer(radius, quad_segs=CIRCLE_QUAD_SEGS)


def pad_hole(pad, expansion=0.0):
    """Drill slot, rotated about the pad's actual drill origin."""
    dx, dy = pad.drill_mm
    if min(dx, dy) <= 0:
        return Polygon()
    radius = min(dx, dy) / 2
    half = (max(dx, dy) - min(dx, dy)) / 2
    angle = math.radians(pad.angle_deg or 0)
    ux, uy = (math.cos(angle), -math.sin(angle)) if dx >= dy else (math.sin(angle), math.cos(angle))
    x, y = pad.position
    return LineString([(x-half*ux,y-half*uy), (x+half*ux,y+half*uy)]).buffer(radius+expansion, quad_segs=CIRCLE_QUAD_SEGS)


def board_outline(snapshot):
    return polygon_union(polys_to_shapely(snapshot.outline))


def _circles(centers, radii):
    """Vectorized 64-segment disks, identical to ``circle`` for each entry."""
    if not len(centers):
        return []
    return list(shapely.buffer(shapely.points(np.asarray(centers, dtype=float)),
                               np.asarray(radii, dtype=float), quad_segs=CIRCLE_QUAD_SEGS))


def _track_shapes(tracks):
    """Buffer every track in one GEOS call (straight and arc), releasing the GIL."""
    from .extract import _arc_points
    if not tracks:
        return []
    lines = [LineString([track.start] + (_arc_points(track.start, track.mid, track.end)
                                         if track.mid else [track.end])) for track in tracks]
    return list(shapely.buffer(lines, np.asarray([track.width_mm / 2 for track in tracks]),
                               quad_segs=CIRCLE_QUAD_SEGS))


def drilled_pad_holes(snapshot):
    """Union of every drilled pad hole; identical for all copper layers."""
    return disjoint_union(pad_hole(pad) for pad in snapshot.pads if min(pad.drill_mm) > 0)


def layer_inputs(snapshot, layer_id):
    """The minimal per-layer inputs: tracks, conductor polygons and spanning vias."""
    tracks = [track for track in snapshot.tracks if track.layer == layer_id]
    polys = ([p for item in snapshot.pads for p in item.shapes.get(layer_id, [])]
             + [p for item in snapshot.zones for p in item.filled.get(layer_id, [])])
    vias = [via for via in snapshot.vias if layer_id in via.layers]
    return tracks, polys, vias


def copper_layer_geometry(layer_id, tracks, polys, vias, outline, pad_holes):
    """Union one layer's conductors, then subtract drill holes and clip to the board."""
    parts = _track_shapes(tracks)
    parts.extend(polys_to_shapely(polys))
    disk_centers, disk_radii, hole_centers, hole_radii = [], [], [], []
    for via in vias:
        if layer_id not in via.layers:
            continue
        cap = via.capped and layer_id in (via.layers[0], via.layers[-1])
        if via.copper_layers is None or layer_id in via.copper_layers:
            disk_centers.append(via.position)
            disk_radii.append(via.diameters_mm.get(layer_id, via.diameter_mm)/2)
        elif cap:
            # Removing an unused annulus must not remove the bore's copper cap.
            disk_centers.append(via.position)
            disk_radii.append(via.drill_mm/2)
        if via.drill_mm > 0 and not cap:
            hole_centers.append(via.position)
            hole_radii.append(via.drill_mm/2)
    parts.extend(_circles(disk_centers, disk_radii))
    geom = polygon_union(parts)
    # NPTH holes cut every layer, even when the pad has no copper definition.
    holes = _circles(hole_centers, hole_radii)
    if pad_holes is not None and not pad_holes.is_empty:
        holes.append(pad_holes)
    if holes:
        geom = geom.difference(disjoint_union(holes))
    if outline is not None and not outline.is_empty:
        geom = geom.intersection(outline)
    # Both boolean operations already return a unioned, valid polygonal result.
    return geom


def copper_geometry(snapshot, layer_id, *, outline=None, pad_holes=None):
    """Union every same-layer conductor before meshing; subtract real drill holes.

    Capped vias close only the two endpoint copper surfaces. Filled but uncapped
    vias retain a copper opening, with a separate non-copper filler material.
    ``outline`` and ``pad_holes`` may be supplied to share work between layers.
    """
    return copper_layer_geometry(
        layer_id, *layer_inputs(snapshot, layer_id),
        board_outline(snapshot) if outline is None else outline,
        drilled_pad_holes(snapshot) if pad_holes is None else pad_holes)


def mesh_mask_layer(task):
    """Worker entry point: one outer solder mask with its over-copper faces tagged.

    pcb2blender colors resist lighter where copper lies beneath it. The mask is
    partitioned by the copper of its side so its outward faces carry an exact
    ``Cu`` coverage tag. Returns ``(points, triangles, normals, coverage)``.
    """
    copper = copper_layer_geometry(task["layer_id"], task["tracks"], task["polys"], task["vias"],
                                   task["outline"], task["pad_holes"])
    mask = task["mask"]
    if mask.is_empty or task["thickness"] <= 0:
        return None
    from types import SimpleNamespace
    from .via_surfaces import split_cap_surfaces
    # Capped (POFV) vias: the plating over the fill is a little proud of the
    # foil, so the resist over it is thinner and lighter still.
    caps = split_cap_surfaces(SimpleNamespace(vias=task["vias"]), task["layer_id"], copper)[1]
    shapely.prepare([copper, caps])
    prefix = "F." if task["front"] else "B."  # tags the outward face
    result = coated_slab_arrays(mask, task["z_bottom"], task["thickness"],
                                {prefix + "Mask": copper, prefix + "Cap": caps})
    if result is None:
        return None
    points, triangles, normals, coverage = result
    return points, triangles.astype(np.int32), normals, {"Cu": coverage[prefix + "Mask"],
                                                         "Cap": coverage[prefix + "Cap"]}


def mesh_copper_layer(task):
    """Worker entry point: one copper foil and its cap patch, as plain arrays.

    ``task`` holds only this layer's inputs plus shared outline/hole/mask
    geometry. Returns ``(base, base_area, patch, patch_area)`` where each mesh
    is ``(points, triangles, normals, coverage)`` or None.
    """
    from types import SimpleNamespace
    from .via_surfaces import split_cap_surfaces
    layer_id = task["layer_id"]
    geom = copper_layer_geometry(layer_id, task["tracks"], task["polys"], task["vias"],
                                 task["outline"], task["pad_holes"])
    base, patch = split_cap_surfaces(SimpleNamespace(vias=task["vias"]), layer_id, geom)
    coatings = task["coatings"]
    for mask in coatings.values():
        shapely.prepare(mask)

    def arrays(region):
        if region.is_empty:
            return None
        if coatings:
            result = coated_slab_arrays(region, task["z_bottom"], task["thickness"], coatings)
        else:
            points, triangles = triangulate(region)
            if not len(triangles):
                return None
            if task["thickness"] <= 0:
                return None
            result = (*slab_arrays(points, triangles, task["z_bottom"], task["thickness"], False)[:3], {})
        if result is None:
            return None
        points, triangles, normals, coverage = result
        # Compact transport: the parent widens indices for VTK.
        return points, triangles.astype(np.int32), normals, coverage

    return arrays(base), base.area, arrays(patch), patch.area
