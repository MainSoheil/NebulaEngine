#!/usr/bin/env python3
"""Generate assets/models/nebula-sample.gltf, Nebula's glTF importer sample.

Standard library only, fully deterministic: the same script always produces
byte-identical output, so the generated .gltf can live in git as text and
regenerating it is a no-op diff.

The sample is small but exercises most of the importer:
  * a node hierarchy (SampleRoot -> Crate, Prism) with TRS transforms
  * three primitives across two meshes, three materials
  * data-URI buffer (float positions/normals/UVs, ubyte vertex colours,
    uint16 indices) and data-URI PNG textures
  * a packed occlusion/roughness/metallic texture (R=occlusion 200,
    G=roughness 128, B=metallic 26) shared by occlusionTexture and
    metallicRoughnessTexture, the standard ORM packing
  * normal map + scale, emissive map + KHR_materials_emissive_strength
  * a BLEND, double-sided glass material with an alpha base-colour map
  * a 2x2 quadrant base-colour image (top row red/green, bottom blue/white)
    so tests can pin down the UV/texture-flip convention

Usage: python3 tools/generate_sample_model.py [output.gltf]
"""

import base64
import json
import math
import struct
import sys
import zlib
from pathlib import Path


# --------------------------------------------------------------------------
# Minimal PNG writer (RGBA8, no filtering): enough for tiny test textures.
# --------------------------------------------------------------------------

def png_bytes(width, height, rows):
    """rows: list of `height` lists of (r, g, b, a) tuples, top row first."""
    raw = b"".join(
        b"\x00" + b"".join(struct.pack("4B", *px) for px in row) for row in rows
    )

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(
            ">I", zlib.crc32(body) & 0xFFFFFFFF
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def solid_png(rgba):
    return png_bytes(2, 2, [[rgba, rgba], [rgba, rgba]])


# --------------------------------------------------------------------------
# Geometry helpers. Each returns (positions, normals, uvs, indices).
# Winding is counter-clockwise seen from outside (glTF front face).
# --------------------------------------------------------------------------

def box(sx, sy, sz, cy=0.0):
    x, y, z = sx / 2, sy / 2, sz / 2
    # (normal, four corners CCW from outside); UVs (0,0) top-left per glTF.
    faces = [
        ((0, 0, 1), [(-x, y, z), (x, y, z), (x, -y, z), (-x, -y, z)]),      # front
        ((0, 0, -1), [(x, y, -z), (-x, y, -z), (-x, -y, -z), (x, -y, -z)]),  # back
        ((1, 0, 0), [(x, y, z), (x, y, -z), (x, -y, -z), (x, -y, z)]),      # right
        ((-1, 0, 0), [(-x, y, -z), (-x, y, z), (-x, -y, z), (-x, -y, -z)]),  # left
        ((0, 1, 0), [(-x, y, -z), (x, y, -z), (x, y, z), (-x, y, z)]),      # top
        ((0, -1, 0), [(-x, -y, z), (x, -y, z), (x, -y, -z), (-x, -y, -z)]),  # bottom
    ]
    positions, normals, uvs, indices = [], [], [], []
    for normal, corners in faces:
        base = len(positions)
        for (px, py, pz), uv in zip(
            corners, [(0, 0), (1, 0), (1, 1), (0, 1)]
        ):
            positions.append((px, py + cy, pz))
            normals.append(normal)
            uvs.append(uv)
        indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    return positions, normals, uvs, indices


def prism():
    """Triangular prism: triangle in XY extruded along Z."""
    a, b, c = (-0.5, 0.0), (0.5, 0.0), (0.0, 0.8)
    zf, zb = 0.5, -0.5
    tris = [
        # front (+Z), back (-Z)
        ([(a, zf), (b, zf), (c, zf)], (0, 0, 1)),
        ([(b, zb), (a, zb), (c, zb)], (0, 0, -1)),
    ]
    quads = [
        [(a, zf), (a, zb), (b, zb), (b, zf)],  # bottom
        [(b, zf), (b, zb), (c, zb), (c, zf)],  # right slope
        [(c, zf), (c, zb), (a, zb), (a, zf)],  # left slope
    ]
    positions, normals, uvs, indices = [], [], [], []

    def flat_normal(p0, p1, p2):
        ux, uy, uz = (p1[i] - p0[i] for i in range(3))
        vx, vy, vz = (p2[i] - p0[i] for i in range(3))
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        return (nx / length, ny / length, nz / length)

    def add_face(corners, normal=None):
        pts = [(xy[0], xy[1], z) for xy, z in corners]
        n = normal or flat_normal(pts[0], pts[1], pts[2])
        base = len(positions)
        face_uvs = [(0, 0), (1, 0), (1, 1), (0, 1)][: len(pts)]
        for p, uv in zip(pts, face_uvs):
            positions.append(p)
            normals.append(n)
            uvs.append(uv)
        if len(pts) == 3:
            indices.extend([base, base + 1, base + 2])
        else:
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    for corners, normal in tris:
        add_face(corners, normal)
    for corners in quads:
        add_face(corners)
    return positions, normals, uvs, indices


# --------------------------------------------------------------------------
# Buffer/accessor assembly
# --------------------------------------------------------------------------

class BufferBuilder:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def add(self, raw, component_type, gltf_type, count, normalized=False,
            min_max=None):
        while len(self.data) % 4:  # keep every view 4-byte aligned
            self.data.append(0)
        view_index = len(self.views)
        self.views.append(
            {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        )
        self.data += raw
        accessor = {
            "bufferView": view_index,
            "componentType": component_type,
            "count": count,
            "type": gltf_type,
        }
        if normalized:
            accessor["normalized"] = True
        if min_max:
            accessor["min"], accessor["max"] = min_max
        self.accessors.append(accessor)
        return len(self.accessors) - 1


FLOAT, USHORT, UBYTE = 5126, 5123, 5121


def add_primitive(builder, geometry, material, vertex_color=None):
    positions, normals, uvs, indices = geometry
    mins = [min(p[i] for p in positions) for i in range(3)]
    maxs = [max(p[i] for p in positions) for i in range(3)]
    attributes = {
        "POSITION": builder.add(
            b"".join(struct.pack("<3f", *p) for p in positions),
            FLOAT, "VEC3", len(positions), min_max=(mins, maxs),
        ),
        "NORMAL": builder.add(
            b"".join(struct.pack("<3f", *n) for n in normals),
            FLOAT, "VEC3", len(normals),
        ),
        "TEXCOORD_0": builder.add(
            b"".join(struct.pack("<2f", *uv) for uv in uvs),
            FLOAT, "VEC2", len(uvs),
        ),
    }
    if vertex_color is not None:
        attributes["COLOR_0"] = builder.add(
            struct.pack("4B", *vertex_color) * len(positions),
            UBYTE, "VEC4", len(positions), normalized=True,
        )
    return {
        "attributes": attributes,
        "indices": builder.add(
            struct.pack("<%dH" % len(indices), *indices),
            USHORT, "SCALAR", len(indices),
        ),
        "material": material,
    }


def data_uri(mime, raw):
    return "data:%s;base64,%s" % (mime, base64.b64encode(raw).decode("ascii"))


def build():
    builder = BufferBuilder()
    crate = add_primitive(
        builder, box(1.0, 1.0, 1.0), material=0,
        vertex_color=(255, 128, 0, 255),
    )
    trim = add_primitive(builder, box(1.1, 0.2, 1.1, cy=0.6), material=1)
    glass = add_primitive(builder, prism(), material=2)

    images = [
        # 0: crate base colour, 2x2 quadrants (top row first in the PNG).
        ("CrateBase", png_bytes(2, 2, [
            [(255, 0, 0, 255), (0, 255, 0, 255)],
            [(0, 0, 255, 255), (255, 255, 255, 255)],
        ])),
        # 1: packed ORM: R occlusion, G roughness, B metallic.
        ("CrateORM", solid_png((200, 128, 26, 255))),
        # 2: flat tangent-space normal.
        ("CrateNormal", solid_png((128, 128, 255, 255))),
        # 3: emissive.
        ("TrimEmissive", solid_png((255, 64, 0, 255))),
        # 4: glass base colour with alpha.
        ("GlassBase", solid_png((180, 220, 255, 128))),
    ]

    return {
        "asset": {"version": "2.0", "generator": "Nebula generate_sample_model.py"},
        "extensionsUsed": ["KHR_materials_emissive_strength"],
        "scene": 0,
        "scenes": [{"name": "Sample", "nodes": [0]}],
        "nodes": [
            {"name": "SampleRoot", "translation": [0.0, 0.5, 0.0],
             "children": [1, 2]},
            {"name": "Crate", "translation": [-1.0, 0.0, 0.0], "mesh": 0},
            {"name": "Prism", "translation": [1.0, 0.25, 0.0],
             "scale": [1.0, 1.5, 1.0], "mesh": 1},
        ],
        "meshes": [
            {"name": "CrateMesh", "primitives": [crate, trim]},
            {"name": "PrismMesh", "primitives": [glass]},
        ],
        "materials": [
            {
                "name": "CrateWood",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.6, 0.4, 1.0],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.8,
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 1},
                },
                "normalTexture": {"index": 2, "scale": 0.75},
                "occlusionTexture": {"index": 1, "strength": 0.6},
            },
            {
                "name": "MetalTrim",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.9, 0.95, 1.0],
                    "metallicFactor": 0.9,
                    "roughnessFactor": 0.35,
                },
                "emissiveFactor": [1.0, 0.4, 0.1],
                "emissiveTexture": {"index": 3},
                "extensions": {
                    "KHR_materials_emissive_strength": {"emissiveStrength": 2.5}
                },
            },
            {
                "name": "Glass",
                "alphaMode": "BLEND",
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.4, 0.7, 1.0, 0.35],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.15,
                    "baseColorTexture": {"index": 4},
                },
            },
        ],
        "textures": [{"source": i} for i in range(len(images))],
        "images": [
            {"name": name, "mimeType": "image/png",
             "uri": data_uri("image/png", raw)}
            for name, raw in images
        ],
        "buffers": [
            {"byteLength": len(builder.data),
             "uri": data_uri("application/octet-stream", bytes(builder.data))}
        ],
        "bufferViews": builder.views,
        "accessors": builder.accessors,
    }


def main():
    default = Path(__file__).resolve().parent.parent / "assets" / "models" / \
        "nebula-sample.gltf"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(build(), indent=2) + "\n"
    out.write_text(text, encoding="utf-8")
    print("wrote %s (%d bytes)" % (out, len(text)))


if __name__ == "__main__":
    main()
