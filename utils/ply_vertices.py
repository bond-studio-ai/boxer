# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Binary little-endian PLY vertex access shared by replay and fusion."""

import os

import numpy as np

_PLY_DTYPES = {
    "char": "i1",
    "uchar": "u1",
    "int8": "i1",
    "uint8": "u1",
    "short": "<i2",
    "ushort": "<u2",
    "int16": "<i2",
    "uint16": "<u2",
    "int": "<i4",
    "uint": "<u4",
    "int32": "<i4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


def read_ply_vertices(path: str) -> np.memmap:
    """Map a complete, packed XYZ vertex element without reading faces."""
    properties = []
    vertex_count = None
    encoding = None
    with open(path, "rb") as source:
        if source.readline().strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        in_vertices = False
        for line in source:
            match line.decode("ascii").split():
                case ["format", encoding_name, "1.0"] if encoding is None:
                    encoding = encoding_name
                case ["format", *_]:
                    raise ValueError(f"Invalid PLY format declaration: {path}")
                case ["element", "vertex", count] if vertex_count is None:
                    vertex_count = int(count)
                    in_vertices = True
                case ["element", "vertex", _]:
                    raise ValueError(f"PLY contains multiple vertex elements: {path}")
                case ["element", _, count]:
                    if vertex_count is None and int(count) != 0:
                        raise ValueError(
                            f"PLY vertices must precede other data: {path}"
                        )
                    in_vertices = False
                case ["property", type_name, name] if in_vertices:
                    dtype = _PLY_DTYPES.get(type_name)
                    if dtype is None:
                        raise ValueError(
                            f"Unsupported PLY vertex property: {type_name}"
                        )
                    properties.append((name, dtype))
                case ["property", *_] if in_vertices:
                    raise ValueError("List or malformed PLY vertex property")
                case ["end_header"]:
                    break
        else:
            raise ValueError(f"PLY header has no end_header: {path}")
        if encoding != "binary_little_endian":
            raise ValueError(
                f"Only binary little-endian PLY files are supported: {path}"
            )
        if vertex_count is None or vertex_count < 1:
            raise ValueError(f"PLY has no vertices: {path}")
        dtype = np.dtype(properties)
        if not {"x", "y", "z"}.issubset(dtype.names or ()):
            raise ValueError(f"PLY vertex XYZ fields are missing: {path}")
        offset = source.tell()
        if os.fstat(source.fileno()).st_size < offset + vertex_count * dtype.itemsize:
            raise ValueError(f"PLY vertex data is truncated: {path}")
        return np.memmap(
            source, dtype=dtype, mode="r", offset=offset, shape=(vertex_count,)
        )
