"""Query-time metadata filters.

A :class:`MetadataFilter` restricts retrieval to chunks whose document id and/or
document metadata match. Filters are applied *inside* each first-stage retriever
(pre-filtering), not to the fused top-k afterwards, so a selective filter still
returns ``k`` results when ``k`` matching chunks exist.

Semantics (identical for the in-memory path and the Qdrant payload filter):

- ``doc_ids``: the chunk's document id is one of these.
- ``equals[key]``: the metadata value equals one of the given values. When the
  stored value is a list, any element may match (e.g. ``tags``).
- ``ranges[key]``: the numeric metadata value lies within the bounds (any element,
  for lists). Non-numeric and missing values never match.

All conditions must hold (AND); values within one ``equals`` key are OR-ed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

Scalar = str | int | bool
"""Values an equality condition may name (floats only through ranges, as in Qdrant)."""


@dataclass(frozen=True, slots=True)
class Range:
    gt: float | None = None
    gte: float | None = None
    lt: float | None = None
    lte: float | None = None

    def __post_init__(self) -> None:
        if self.gt is None and self.gte is None and self.lt is None and self.lte is None:
            raise ValueError("a range needs at least one of gt, gte, lt, lte")

    def contains(self, value: float) -> bool:
        return (
            (self.gt is None or value > self.gt)
            and (self.gte is None or value >= self.gte)
            and (self.lt is None or value < self.lt)
            and (self.lte is None or value <= self.lte)
        )


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _values(stored: object) -> list[object]:
    return list(stored) if isinstance(stored, list | tuple) else [stored]


def _scalar_equal(a: object, b: Scalar) -> bool:
    # bool is an int subclass in Python: keep True != 1, as JSON/Qdrant do.
    return type(a) is type(b) and a == b if isinstance(a, bool) or isinstance(b, bool) else a == b


@dataclass(frozen=True, slots=True)
class MetadataFilter:
    doc_ids: frozenset[str] | None = None
    equals: tuple[tuple[str, tuple[Scalar, ...]], ...] = ()
    ranges: tuple[tuple[str, Range], ...] = field(default=())

    @property
    def is_empty(self) -> bool:
        return self.doc_ids is None and not self.equals and not self.ranges

    def matches(self, doc_id: str, metadata: Mapping[str, Any]) -> bool:
        if self.doc_ids is not None and doc_id not in self.doc_ids:
            return False
        for key, allowed in self.equals:
            if key not in metadata:
                return False
            if not any(_scalar_equal(v, a) for v in _values(metadata[key]) for a in allowed):
                return False
        for key, rng in self.ranges:
            if key not in metadata:
                return False
            if not any(_is_number(v) and rng.contains(float(v)) for v in _values(metadata[key])):  # type: ignore[arg-type]
                return False
        return True

    @classmethod
    def build(
        cls,
        doc_ids: list[str] | None = None,
        metadata: Mapping[str, Scalar | list[Scalar] | Mapping[str, float]] | None = None,
    ) -> MetadataFilter | None:
        """Build from the API's JSON shape; returns ``None`` for an empty filter.

        ``metadata`` maps a key to a scalar (equality), a list (any of), or an object
        with ``gt``/``gte``/``lt``/``lte`` (numeric range).
        """
        equals: list[tuple[str, tuple[Scalar, ...]]] = []
        ranges: list[tuple[str, Range]] = []
        for key, cond in sorted((metadata or {}).items()):
            if not key or key.startswith("_"):
                raise ValueError(f"invalid metadata key {key!r}")
            if isinstance(cond, Mapping):
                unknown = set(cond) - {"gt", "gte", "lt", "lte"}
                if unknown:
                    raise ValueError(f"unknown range operator(s) for {key!r}: {sorted(unknown)}")
                bounds = {}
                for op, bound in cond.items():
                    if not _is_number(bound):
                        raise ValueError(f"range bound {key}.{op} must be a number")
                    bounds[op] = float(bound)
                ranges.append((key, Range(**bounds)))
            elif isinstance(cond, list):
                if not cond:
                    raise ValueError(f"empty value list for {key!r}")
                equals.append((key, tuple(_check_scalar(key, v) for v in cond)))
            else:
                equals.append((key, (_check_scalar(key, cond),)))
        flt = cls(
            doc_ids=frozenset(doc_ids) if doc_ids is not None else None,
            equals=tuple(equals),
            ranges=tuple(ranges),
        )
        return None if flt.is_empty else flt

    def to_dict(self) -> dict[str, Any]:
        meta: dict[str, Any] = {k: list(v) if len(v) > 1 else v[0] for k, v in self.equals}
        for k, r in self.ranges:
            meta[k] = {op: getattr(r, op) for op in ("gt", "gte", "lt", "lte") if getattr(r, op) is not None}
        out: dict[str, Any] = {"metadata": meta}
        if self.doc_ids is not None:
            out["doc_ids"] = sorted(self.doc_ids)
        return out


def combine(a: MetadataFilter | None, b: MetadataFilter | None) -> MetadataFilter | None:
    """A filter matching exactly what both ``a`` and ``b`` match (``None`` matches everything).

    Conditions on the same key are kept side by side, never merged, so neither filter can
    widen the other.
    """
    if a is None or b is None:
        return b if a is None else a
    if a.doc_ids is None or b.doc_ids is None:
        doc_ids = b.doc_ids if a.doc_ids is None else a.doc_ids
    else:
        doc_ids = a.doc_ids & b.doc_ids
    return MetadataFilter(
        doc_ids=doc_ids,
        equals=tuple(dict.fromkeys(a.equals + b.equals)),
        ranges=tuple(dict.fromkeys(a.ranges + b.ranges)),
    )


def _check_scalar(key: str, value: object) -> Scalar:
    if isinstance(value, str | int | bool) and not isinstance(value, float):
        return value
    raise ValueError(f"filter value for {key!r} must be a string, integer or boolean (use a range for floats)")


def parse_cli_filter(items: list[str]) -> MetadataFilter | None:
    """Parse ``key=value`` / ``key>=n`` / ``doc_id=x`` CLI arguments into a filter.

    Repeating a key with ``=`` ORs the values; numbers and ``true``/``false`` are typed.
    """
    doc_ids: list[str] | None = None
    meta: dict[str, Any] = {}
    for item in items:
        for op, name in ((">=", "gte"), ("<=", "lte"), (">", "gt"), ("<", "lt"), ("=", None)):
            if op in item:
                key, raw = item.split(op, 1)
                key = key.strip()
                if name is None:
                    if key == "doc_id":
                        doc_ids = [*(doc_ids or []), raw]
                    else:
                        prev = meta.get(key)
                        value = _coerce(raw)
                        meta[key] = value if prev is None else [*_values(prev), value]
                else:
                    rng = meta.setdefault(key, {})
                    if not isinstance(rng, dict):
                        raise ValueError(f"cannot mix equality and range conditions for {key!r}")
                    rng[name] = float(raw)
                break
        else:
            raise ValueError(f"filter {item!r} must look like key=value, key>=number or key<number")
    return MetadataFilter.build(doc_ids, meta)


def _coerce(raw: str) -> Scalar:
    if raw in ("true", "false"):
        return raw == "true"
    try:
        return int(raw)
    except ValueError:
        return raw
