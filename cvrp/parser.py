"""Parser for standard TSPLIB-style CVRP ``.vrp`` files.

Supports single-depot CVRP instances with ``EDGE_WEIGHT_TYPE: EUC_2D`` and the
sections NODE_COORD_SECTION, DEMAND_SECTION and DEPOT_SECTION.  Node IDs do not
have to be contiguous and the depot does not have to be node 1.  Fields may be
separated by any mix of spaces and tabs.

Internally nodes are re-indexed so that index 0 is the depot and indices
1..n-1 are the customers in the order they appear in NODE_COORD_SECTION.
``Instance.node_ids`` maps an internal index back to the original file ID.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

SUPPORTED_EDGE_WEIGHT_TYPES = ("EUC_2D",)
REQUIRED_SECTIONS = ("NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION")


class VRPFormatError(ValueError):
    """Raised when a .vrp input is malformed or unsupported."""


@dataclass(frozen=True)
class Instance:
    name: str
    capacity: int
    dimension: int
    edge_weight_type: str
    node_ids: Tuple[int, ...]            # internal index -> original node ID (index 0 = depot)
    coords: Tuple[Tuple[float, float], ...]
    demands: Tuple[int, ...]             # internal index -> demand (depot = 0)
    depot_id: int
    comment: str = ""

    @property
    def n_customers(self) -> int:
        return len(self.node_ids) - 1

    @property
    def total_demand(self) -> int:
        return int(sum(self.demands))

    @property
    def customer_ids(self) -> Tuple[int, ...]:
        return self.node_ids[1:]

    def id_to_index(self) -> Dict[int, int]:
        return {nid: i for i, nid in enumerate(self.node_ids)}

    def with_changes(self, **kwargs) -> "Instance":
        return dataclasses.replace(self, **kwargs)


def _is_number(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _to_int(tok: str, what: str, lineno: int) -> int:
    try:
        return int(tok)
    except ValueError:
        try:
            val = float(tok)
        except ValueError:
            raise VRPFormatError(f"line {lineno}: {what} '{tok}' is not a number") from None
        if not val.is_integer():
            raise VRPFormatError(f"line {lineno}: {what} '{tok}' must be an integer")
        return int(val)


def _to_float(tok: str, what: str, lineno: int) -> float:
    try:
        return float(tok)
    except ValueError:
        raise VRPFormatError(f"line {lineno}: {what} '{tok}' is not a number") from None


def _preview(ids, limit: int = 10) -> str:
    ids = sorted(ids)
    s = ", ".join(str(i) for i in ids[:limit])
    return s + (f", ... ({len(ids)} total)" if len(ids) > limit else "")


def parse_vrp_text(text: str, source_name: str = "<input>") -> Instance:
    """Parse the text of a .vrp file."""
    header: Dict[str, str] = {}
    coords: Dict[int, Tuple[float, float]] = {}
    coord_order: List[int] = []
    demands: Dict[int, int] = {}
    depots: List[int] = []
    seen_sections = set()
    section = None

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        first = line.split()[0]
        key = first.split(":")[0].strip().upper()
        if key == "EOF":
            break
        if key.endswith("_SECTION"):
            if key in REQUIRED_SECTIONS:
                section = key
                seen_sections.add(key)
            else:
                section = "IGNORED"          # e.g. DISPLAY_DATA_SECTION: not needed
            continue
        if _is_number(first):
            toks = line.split()
            if section is None:
                raise VRPFormatError(f"line {lineno}: numeric data outside of any section: '{line}'")
            if section == "IGNORED":
                continue
            if section == "NODE_COORD_SECTION":
                if len(toks) < 3:
                    raise VRPFormatError(f"line {lineno}: NODE_COORD_SECTION needs 'id x y', got '{line}'")
                nid = _to_int(toks[0], "node ID", lineno)
                if nid in coords:
                    raise VRPFormatError(f"line {lineno}: duplicate node ID {nid} in NODE_COORD_SECTION")
                coords[nid] = (_to_float(toks[1], "x coordinate", lineno),
                               _to_float(toks[2], "y coordinate", lineno))
                coord_order.append(nid)
            elif section == "DEMAND_SECTION":
                if len(toks) < 2:
                    raise VRPFormatError(f"line {lineno}: DEMAND_SECTION needs 'id demand', got '{line}'")
                nid = _to_int(toks[0], "node ID", lineno)
                if nid in demands:
                    raise VRPFormatError(f"line {lineno}: duplicate node ID {nid} in DEMAND_SECTION")
                demands[nid] = _to_int(toks[1], "demand", lineno)
            elif section == "DEPOT_SECTION":
                for tok in toks:
                    val = _to_int(tok, "depot ID", lineno)
                    if val == -1:
                        section = "IGNORED"   # DEPOT_SECTION terminated by -1
                        break
                    depots.append(val)
            continue
        # header line  "KEY : value"  or  "KEY value"
        if ":" in line:
            k, v = line.split(":", 1)
        else:
            k, v = first, line[len(first):]
        header[k.strip().upper()] = v.strip()
        section = None

    # ---- header checks -------------------------------------------------
    ptype = header.get("TYPE")
    if ptype is not None and ptype.upper() != "CVRP":
        raise VRPFormatError(f"unsupported problem TYPE '{ptype}' (only CVRP is supported)")
    ewt = header.get("EDGE_WEIGHT_TYPE")
    if ewt is None:
        raise VRPFormatError("missing EDGE_WEIGHT_TYPE (expected EUC_2D)")
    ewt = ewt.upper()
    if ewt not in SUPPORTED_EDGE_WEIGHT_TYPES:
        raise VRPFormatError(f"unsupported EDGE_WEIGHT_TYPE '{ewt}' (only EUC_2D is supported)")
    if "CAPACITY" not in header:
        raise VRPFormatError("missing CAPACITY")
    capacity = _to_int(header["CAPACITY"], "CAPACITY", 0)
    if capacity <= 0:
        raise VRPFormatError(f"CAPACITY must be positive, got {capacity}")

    missing = [s for s in REQUIRED_SECTIONS if s not in seen_sections]
    if missing:
        raise VRPFormatError("missing section(s): " + ", ".join(missing))
    if not coords:
        raise VRPFormatError("NODE_COORD_SECTION is empty")

    # ---- ID consistency ------------------------------------------------
    cset, dset = set(coords), set(demands)
    if cset != dset:
        parts = []
        if cset - dset:
            parts.append("IDs without demand: " + _preview(cset - dset))
        if dset - cset:
            parts.append("IDs without coordinates: " + _preview(dset - cset))
        raise VRPFormatError("node IDs in NODE_COORD_SECTION and DEMAND_SECTION do not match; " + "; ".join(parts))
    if "DIMENSION" in header:
        dim = _to_int(header["DIMENSION"], "DIMENSION", 0)
        if dim != len(coords):
            raise VRPFormatError(f"DIMENSION is {dim} but {len(coords)} nodes were given")
    else:
        dim = len(coords)

    if not depots:
        raise VRPFormatError("DEPOT_SECTION lists no depot")
    if len(set(depots)) > 1:
        raise VRPFormatError(f"multiple depots {depots} given; only single-depot CVRP is supported")
    depot = depots[0]
    if depot not in coords:
        raise VRPFormatError(f"depot ID {depot} does not appear in NODE_COORD_SECTION")
    if demands[depot] != 0:
        raise VRPFormatError(f"depot {depot} has non-zero demand {demands[depot]}")

    neg = [i for i, d in demands.items() if d < 0]
    if neg:
        raise VRPFormatError("negative demand for node(s): " + _preview(neg))
    over = [i for i, d in demands.items() if d > capacity]
    if over:
        raise VRPFormatError(f"customer demand exceeds vehicle capacity {capacity} for node(s): " + _preview(over))

    order = [depot] + [i for i in coord_order if i != depot]
    if len(order) < 2:
        raise VRPFormatError("instance has no customers")

    name = header.get("NAME") or Path(source_name).stem or "instance"
    return Instance(
        name=name,
        capacity=capacity,
        dimension=dim,
        edge_weight_type=ewt,
        node_ids=tuple(order),
        coords=tuple(coords[i] for i in order),
        demands=tuple(demands[i] for i in order),
        depot_id=depot,
        comment=header.get("COMMENT", ""),
    )


def parse_vrp_bytes(data: bytes, source_name: str = "<upload>") -> Instance:
    """Parse a .vrp file given as raw bytes (e.g. an in-memory upload)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return parse_vrp_text(text, source_name)


def parse_vrp_file(path: Union[str, os.PathLike]) -> Instance:
    p = Path(path)
    return parse_vrp_bytes(p.read_bytes(), p.name)


def parse_vrp(source) -> Instance:
    """Parse from a path, raw bytes, a text string or a binary file-like object."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return parse_vrp_bytes(bytes(source))
    if isinstance(source, os.PathLike):
        return parse_vrp_file(source)
    if isinstance(source, str):
        if "\n" in source:
            return parse_vrp_text(source)
        return parse_vrp_file(source)
    if hasattr(source, "read"):
        data = source.read()
        name = getattr(source, "name", "<upload>")
        if isinstance(data, str):
            return parse_vrp_text(data, name)
        return parse_vrp_bytes(data, name)
    raise TypeError(f"cannot parse .vrp from object of type {type(source).__name__}")
