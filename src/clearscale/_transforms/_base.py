import functools
from abc import ABC, abstractmethod
from collections import Counter, defaultdict, deque, OrderedDict
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field, replace, fields
from itertools import chain
from typing import (
    Callable,
    Optional,
    Tuple,
    Dict,
    Mapping,
    Iterable,
    TypeVar,
    Union,
    Any,
    List,
    Generic,
    TypeGuard,
    cast,
    FrozenSet,
    Iterator,
)

from clearscale._axis_values import (
    _AxisMapping,
    AxisKey,
    OrderedAxes,
    Unit,
)
from clearscale._errors import NoSuchCoordinateSystemError, MismatchingMultiscaleError
from clearscale._services.display import list_truncated
from clearscale._services.matrices import AxisIndices
from clearscale._services.units import is_same_unit
from clearscale._services.axis_links import AxisLink, AxisLinks
from clearscale.types import Json, CoordinateSystemName

RelativePath = str  # 0.6: scene["coordinateTransformations"][]["input"]["path"]
NodesByPath = Mapping[RelativePath, "TransformGraphNode"]
TransformGraphNodeT = TypeVar("TransformGraphNodeT", bound="TransformGraphNode", covariant=True)
_TransformSelf = TypeVar("_TransformSelf", bound="Transform")
_TransformSequenceSelf = TypeVar("_TransformSequenceSelf", bound="TransformSequence")
_RefT = TypeVar("_RefT")

AxisDependencies = Tuple[AxisIndices, ...]
"""One entry per target axis (in target order), with the indices of the source axes it depends on."""
AxisLineage = Tuple[Optional[int], ...]
"""One entry per target axis, with the index of the source axis it continues or None for a new axis."""
PRE_TRANSFORMS_VERSIONS = ("0.1", "0.2", "0.3", "0.4", "0.5")
TRANSFORM_GRAPH_VERSIONS = ("0.6", "0.9.dev2")
"""Versions that store coordinate systems and transformations as a graph, which can be written."""


def require_inline_transform_payloads(
    metadata: Union[List[Mapping[str, Any]], Mapping[str, Any], None], location: str = "coordinateTransformations"
) -> None:
    """Reject if any transforms are backed by external payloads (path).

    Centralised here so it can be reduced or removed when we implement a public API for dealing with path-defined types
    (coordinates, displacements) and path-backed variants of usually inline types (affine and friends).

    Args:
        metadata: Either transform dict, or a list of them
    """
    if isinstance(metadata, list):
        for index, transform in enumerate(metadata):
            require_inline_transform_payloads(transform, f"{location}[{index}]")
        return
    if not isinstance(metadata, MappingABC):
        return
    transform_type = metadata.get("type")
    path = metadata.get("path")
    if isinstance(path, str) and path:
        is_missing_payload = transform_type in ("scale", "translation", "rotation", "affine") and (
            transform_type not in metadata or not metadata[transform_type]
        )
        if transform_type in ("coordinates", "displacements") or is_missing_payload:
            raise ValueError(
                f"Transforms with external data are currently unsupported: {transform_type!r} transform at {location} requires payload at path {path!r}. This Multiscale or Scene cannot be read safely without support for transferring its external transform data."
            )
    if transform_type == "sequence":
        require_inline_transform_payloads(metadata.get("transformations"), f"{location}.transformations")
    elif transform_type == "bijection":
        for direction in ("forward", "inverse"):
            require_inline_transform_payloads(metadata.get(direction), f"{location}.{direction}")
    elif transform_type == "byDimension":
        children = metadata.get("transformations")
        if isinstance(children, list):
            for index, child in enumerate(children):
                if isinstance(child, MappingABC):
                    require_inline_transform_payloads(
                        child.get("transformation"), f"{location}.transformations[{index}].transformation"
                    )


@dataclass(frozen=True, slots=True)
class _EndpointDimensionConstraints:
    """Descriptions of a transform's source and target dimensionality as can be inferred from the transform's payload.

    This class only validates that different given properties are consistent with each other, and that no property is
    empty when given others imply it.
    Caller's responsibility to provide all values, even when the required value is obvious (e.g. source and target are
    given -> delta is implied, but caller must still specify it; like `.exact` does).
    In the most common case, i.e. exact source and target ndim, all properties are specified (use `.exact()`).
    The special cases are:

    - ProjectAxis: knows delta, and may know source_min and/or target_min. source, target and *_max are None.
    - Coordinates: fully unconstrained. All None.
    - Displacements: knows delta=0, otherwise unconstrained. All except delta are None.
    - ByDimension: knows only target and source_min. source, source_max and delta are None.
    """

    source: Optional[int] = None
    """Exact source dimensionality. If given, then source == source_min == source_max."""
    target: Optional[int] = None
    """Exact target dimensionality. If given, then target == target_min == target_max."""
    source_min: Optional[int] = None
    """Minimum source dimensionality. If min and max given, min <= max."""
    target_min: Optional[int] = None
    """Minimum target dimensionality. If min and max given, min <= max."""
    source_max: Optional[int] = None
    """Maximum source dimensionality. If min and max given, then max >= min."""
    target_max: Optional[int] = None
    """Maximum target dimensionality. If min and max given, then max >= min."""
    delta: Optional[int] = None
    """Known ndim difference. If exact source and target are given, then delta == target - source."""

    def __post_init__(self):
        dimensions = {
            "source": self.source,
            "target": self.target,
            "source_min": self.source_min,
            "target_min": self.target_min,
            "source_max": self.source_max,
            "target_max": self.target_max,
        }
        for name, value in dimensions.items():
            assert (
                value is None or isinstance(value, int) and not isinstance(value, bool) and value >= 0
            ), f"{name} must be a non-negative integer or None, not {value!r}"
        assert (
            self.delta is None or isinstance(self.delta, int) and not isinstance(self.delta, bool)
        ), f"delta must be an integer or None, not {self.delta!r}"
        assert (
            self.source_min is None or self.source_max is None or self.source_min <= self.source_max
        ), f"{self.source_min} > {self.source_max}"
        assert self.source is None or self.source == self.source_min, f"{self.source} != {self.source_min}"
        assert self.source is None or self.source == self.source_max, f"{self.source} != {self.source_max}"
        assert (
            self.target_min is None or self.target_max is None or self.target_min <= self.target_max
        ), f"{self.target_min} > {self.target_max}"
        assert self.target is None or self.target == self.target_min, f"{self.target} != {self.target_min}"
        assert self.target is None or self.target == self.target_max, f"{self.target} != {self.target_max}"

        assert (
            self.source is None or self.target is None or self.delta == self.target - self.source
        ), f"{self.delta} != {self.target} - {self.source}"
        if self.delta is not None and (self.source is None or self.target is None):
            source_min = self.source_min or 0
            target_min = self.target_min or 0
            feasible_source_min = max(source_min, target_min - self.delta, 0)
            feasible_source_max_candidates = []
            if self.source_max is not None:
                feasible_source_max_candidates.append(self.source_max)
            if self.target_max is not None:
                feasible_source_max_candidates.append(self.target_max - self.delta)
            if feasible_source_max_candidates and feasible_source_min > min(feasible_source_max_candidates):
                raise ValueError("Endpoint dimensionality constraints are inconsistent with delta.")

    def __bool__(self):
        """Truthy if this Constraint object specifies any constraints at all."""
        return not self.is_unconstrained()

    @classmethod
    def exact(cls, *, source: int, target: int) -> "_EndpointDimensionConstraints":
        return cls(
            source=source,
            target=target,
            source_min=source,
            target_min=target,
            source_max=source,
            target_max=target,
            delta=target - source,
        )

    def is_unconstrained(self) -> bool:
        return self == type(self)()


@dataclass(frozen=True, slots=True)
class OmeZarrAxis:
    # Candidate for being moved out of _transforms, if the value type for CoordinateSystem
    # ever needs to diverge from OmeZarrAxis to reflect a clearscale-internal axis representation.
    """Exact representation of the OME-Zarr axis object (for users who know the spec).

    Only the longName property is pythonized as long_name.
    `.discrete` and `.long_name` were introduced in OME-Zarr 0.6 and are omitted when writing older versions.

    `axis.name` is autofilled inside `ome_zarr.Axes` mappings. It is always a str, and equals `str(key)` for the key
    that the axis is stored under."""
    name: Optional[str] = None
    discrete: Optional[bool] = None
    type: Optional[str] = None
    unit: Optional[str] = None
    long_name: Optional[str] = None

    @classmethod
    def from_ome_zarr(cls, axis_dict: Mapping[str, Any]) -> "OmeZarrAxis":
        return cls(
            name=axis_dict.get("name"),
            discrete=axis_dict.get("discrete"),
            type=axis_dict.get("type"),
            unit=axis_dict.get("unit"),
            long_name=axis_dict.get("longName"),
        )

    def __repr__(self):
        # Omit None fields
        items = (f"{f.name}={getattr(self, f.name)!r}" for f in fields(self) if getattr(self, f.name) is not None)
        return f"{self.__class__.__name__}({', '.join(items)})"

    def with_fields_overridden_by(self, override: Optional["OmeZarrAxis"]) -> "OmeZarrAxis":
        """Override with non-None fields from `override`.

        `.name` must already match.
        """
        if override is None:
            return self
        result = self
        assert override.name is None or override.name == self.name, "don't override with mismatching axis obj"
        result = replace(
            result,
            **{
                f: value
                for f in ("discrete", "type", "unit", "long_name")
                if (value := getattr(override, f)) is not None
            },
        )
        return result

    def to_ome_zarr(self, *, version: str) -> Dict[str, Json]:
        axis_dict: Dict[str, Json] = {"name": str(self.name)}
        if self.type:
            axis_dict["type"] = self.type
        if self.unit:
            axis_dict["unit"] = self.unit
        if version not in PRE_TRANSFORMS_VERSIONS:
            if self.long_name:
                axis_dict["longName"] = self.long_name
            if self.discrete is not None:
                axis_dict["discrete"] = self.discrete
        return axis_dict


def _ensure_axis_keys_and_names_synced(mapping: "OrderedDict[AxisKey, OmeZarrAxis]") -> None:
    """Mutates `mapping` in place: fills OmeZarrAxis.name from its key if unset, raises on mismatch."""
    for key, axis in mapping.items():
        if axis.name is None:
            mapping[key] = replace(axis, name=str(key))
        elif axis.name != str(key):
            raise ValueError(
                f"OmeZarrAxis.name {axis.name!r} does not match its axis key {key!r}, whose str() is {str(key)!r}. "
                "Either omit `name` or set it equal to the str() of the key."
            )


class OmeZarrAxes(_AxisMapping[AxisKey, OmeZarrAxis]):
    # Candidate for being moved out of _transforms along with OmeZarrAxis if
    # CoordinateSystem and OmeZarrAxes ever need different value types.
    # At that point, CoordinateSystem.from/to_ome_zarr would need some adapter logic.
    """Dict-like equivalent to OME-Zarr's `axes` list within multiscale (0.4, 0.5), respectively coordinateSystem (0.6) objects.

    Works like `{axis_dict['name'] : ome_zarr.Axis.from_ome_zarr(axis_dict) for axis_dict in json['axes']}`"""

    @staticmethod
    def _default(key: AxisKey):
        return OmeZarrAxis(name=str(key))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _ensure_axis_keys_and_names_synced(self._mapping)

    @classmethod
    def fromkeys(cls, axes: OrderedAxes) -> "OmeZarrAxes":
        return cls([(a, cls._default(a)) for a in axes])

    def with_axes(self, axes: OrderedAxes, *, infer_inserted_types: bool = True) -> "OmeZarrAxes":
        """Order like axes. Insert a blank OmeZarrAxis for target axes not already present.

        Args:
            infer_inserted_types: If True, infer types *only for newly inserted axes*.
                If you want to infer for all axes, call `.with_types_inferred` on the result.
        """
        if not axes:
            raise ValueError(f"Cannot create empty OmeZarrAxes. Attempted reorder to: {axes!r}")
        if list(axes) == list(self.keys()):
            return self
        inserts_items = [(a, self._default(a)) for a in axes if a not in self]
        if not infer_inserted_types or not inserts_items:
            return self.__class__([(a, self[a] if a in self else self._default(a)) for a in axes])
        inserts = self.__class__(inserts_items).with_types_inferred()
        new_axes = self.__class__([(a, self[a] if a in self else inserts[a]) for a in axes])
        return new_axes

    def _with_axes_carried_over(self, target_axes: OrderedAxes, links: AxisLinks) -> "OmeZarrAxes":
        """Build axes for `target_axes` from `self`, sourcing properties according to `links`
        (see SpatialRelation._axis_links).

        - A target without sources is an insert (-> blank).
        - An exact target *is* its source: It carries all properties, except for the unit if the scale is not +-1.
          (A unit tells how large a step in the axis is, which scaling changes.)
        - Any other target is the result of mixing. Its unit cannot be known, and one with untraced coupling (mixed with
          axes that cannot be traced) carries nothing. Otherwise `discrete`, `type` and `long_name` are carried over if they
          agree between all sources. A source without a value counts as disagreeing.
        """
        target_axes = tuple(target_axes)
        assert links.target_axes == target_axes, f"Received links for {links.target_axes!r}, not {target_axes!r}."

        def carry_forward(target: AxisKey, link: AxisLink) -> OmeZarrAxis:
            if not link.sources:
                return self._default(target)
            if link.exact is not None:
                source = self[link.exact[0]]
                return replace(source, name=str(target), unit=source.unit if not link.is_scaled else None)
            if link.has_untraced_coupling:
                return self._default(target)
            source_props = [self[d] for d in link.sources]
            agreed = {
                field: (values.pop() if len(values := {getattr(src, field) for src in source_props}) == 1 else None)
                for field in ("discrete", "type", "long_name")
            }
            return OmeZarrAxis(name=str(target), **agreed)

        return self.__class__((axis, carry_forward(axis, link)) for axis, link in zip(target_axes, links.links))

    def _with_unit_merged(self, unit: Unit) -> "OmeZarrAxes":
        """Override any .unit property on self.values with provided (only for axes where provided has non-empty string)."""
        aligned = unit.with_axes(self.keys())
        replaced = self.__class__((a, replace(ax, unit=aligned[a]) if aligned[a] else ax) for a, ax in self.items())
        return replaced if replaced != self else self

    def with_types_inferred(self) -> "OmeZarrAxes":
        """Infer `type` for any axis where `type` is None and the key is recognized.

        Recognized keys are: t, time, timestep, timepoint, c, ch, channel, channels, z, y, x
        Inferred types are: "time", "channel", "space"
        """
        inferred_types = {
            "t": "time",
            "time": "time",
            "timestep": "time",
            "timepoint": "time",
            "c": "channel",
            "ch": "channel",
            "channel": "channel",
            "channels": "channel",
            "z": "space",
            "y": "space",
            "x": "space",
        }
        items = []
        for a, existing in self.items():
            if existing.type is not None or str(a) not in inferred_types:
                items.append((a, existing))
                continue
            items.append((a, replace(existing, type=inferred_types[str(a)])))
        return self.__class__(items)

    def with_blanks_filled_from(self, other: "OmeZarrAxes") -> "OmeZarrAxes":
        """Return `self`, with any None field filled from `other`'s value for the same axis key.
        Self is authoritative: any field self has already set is kept unchanged, regardless of `other`."""
        aligned_other = other.with_axes(self.keys())
        result = self.__class__((a, aligned_other[a].with_fields_overridden_by(self[a])) for a in self)
        return result if result != self else self

    def _conflicts_with_unit(self, unit: Unit) -> Dict[AxisKey, Tuple[str, str]]:
        """Return {axis: (self_unit, other_unit)} for axes where both self and `unit` state a non-blank,
        disagreeing unit. Different spellings of the same unit ("nm" and "nanometer") do not disagree.
        Empty (falsy) if there's no conflict; axes present on only one side never conflict."""
        aligned = unit.with_axes(self.keys())
        conflicts = {}

        for a in self:
            self_unit = self[a].unit
            other_unit = aligned[a]
            if self_unit and other_unit and not is_same_unit(self_unit, other_unit):
                conflicts[a] = (self_unit, other_unit)

        return conflicts

    def get_unit(self) -> Unit:
        return Unit([(a, ax.unit or "") for a, ax in self.items()])


class TransformGraphNode(ABC):
    """Mixin for classes that can own coordinate-system refs inside a TransformGraph."""

    @property
    @abstractmethod
    def axes(self) -> Tuple[AxisKey, ...]: ...

    @abstractmethod
    def _axes_of(self, name: CoordinateSystemName) -> Tuple[AxisKey, ...]:
        """Axes of the coordinate system this node exposes under `name`.
        Not necessarily `self.axes`: a Multiscale exposes several systems, only one of which is intrinsic."""
        ...

    @abstractmethod
    def _as_ref(self, name: CoordinateSystemName) -> "ResolvedRef":
        """_as_ref is considered package-private, not class-private.
        Not a problem on CoordinateSystem (itself not part of the public API),
        but "Multiscale.as_ref" could raise consumer question marks."""
        ...


@dataclass(frozen=True, slots=True)
class NodeRef(Generic[TransformGraphNodeT]):
    """Essentially a fancy tuple to act like dict-keys for selecting nodes inside transform graphs.

    This solves multiple problems:

    - nodes can be of different types (Multiscale or CoordinateSystem -- TransformGraphNode subclasses),
    - nodes can be absent entirely (_UnresolvedRef),
    - and node referencing must be possible via object identity and/or name
      (Scenes must be able to identify coordinate systems by name within child Multiscales,
      i.e. selection by (Multiscale or Scene, CoordinateSystemName) as a combined key)
    """

    name: CoordinateSystemName
    owner: TransformGraphNodeT
    """The Multiscale or CoordinateSystem that produced this, for identity."""

    def __post_init__(self):
        if not self.name:
            raise ValueError("Coordinate systems must always be referenced at least by name.")

    def __eq__(self, other):
        """Identity-based equality and hash.
        Two transform endpoints in a TransformGraph are only the same endpoint if they reference the same object
        instance by the same name (or reference the same name within the object)."""
        if type(self) is not type(other):
            return NotImplemented
        return self.name == other.name and self.owner is other.owner

    def __hash__(self):
        return hash((type(self), self.name, id(self.owner)))

    @property
    def axes(self) -> Tuple[AxisKey, ...]:
        """Axes of the coordinate system this ref points at.
        Trivial for NodeRef[CoordinateSystem]: `self.axes == self.owner.axes`.
        For NodeRef[Multiscale]: the two can differ when `self.name != self.owner._intrinsic_ref.name`."""
        return self.owner._axes_of(self.name)

    def __repr__(self):
        return f"NodeRef(name='{self.name}', owner={type(self.owner).__name__}<id={id(self.owner)}, axes={self.axes})>"

    def to_ome_zarr(self, *, version: str, path: Optional[str] = None) -> Dict[str, Json]:
        return _UnresolvedRef(name=self.name, path=path or None).to_ome_zarr(version=version)

    def to_signature(self, rename: Mapping["NodeRef", str]) -> "NodeSignature":
        """Return a value-comparable representation of self."""
        return NodeSignature(name=rename.get(self, self.name), owner=self.owner)


@dataclass(frozen=True, slots=True)
class _UnresolvedRef:
    """Degenerate placeholder reference without an owner.
    Enables round-trip serialization and graph traversal without fully resolved scene metadata.
    Also used for the awkwardness that multiscale-datasets have an actual zarr-array as input (path-only ref)."""

    name: Optional[CoordinateSystemName]
    """name is required. Optional only to accommodate one specific case inside OME-Zarr 0.6
    dataset['coordinateTransformations'][]['input'], where name must be null/omitted.
    """
    path: Optional[str] = None
    """Path to the referenced zarr array or group, relative to the group whose metadata holds this reference."""

    def __post_init__(self):
        if not self.name and not self.path:
            raise ValueError("_UnresolvedRef requires at least one of: name, path")
        if self.path is not None and (not isinstance(self.path, str) or not self.path):
            raise ValueError(f"Path must be a non-empty string: {self.path!r}")

    @classmethod
    def from_ome_zarr(cls, ref_dict: Mapping[str, Any]) -> Optional["_UnresolvedRef"]:
        """Parse the {"name", "path"} object of a transform's input or output. None if it specifies neither."""
        path = ref_dict.get("path")
        name = ref_dict.get("name")
        name = name if isinstance(name, str) else None
        if path is not None and not isinstance(path, str):
            # Don't ignore a path we don't understand: A remaining name could silently resolve to the wrong node.
            raise ValueError(f"Invalid transform endpoint: path must be a string. Received: {path!r}")
        if path is None and not name:
            return None
        return cls(name=name, path=path)

    def to_ome_zarr(self, *, version: str) -> Dict[str, Json]:
        if version not in TRANSFORM_GRAPH_VERSIONS:
            raise ValueError(
                f"Unsupported OME-Zarr version {version!r}. Transform endpoints can only be written to "
                f"{' and '.join(map(repr, TRANSFORM_GRAPH_VERSIONS))}."
            )
        d: Dict[str, Json] = {}
        if self.name:
            d["name"] = self.name
        if self.path is not None:
            d["path"] = self.path
        return d

    def to_signature(self, rename: Mapping["NodeRef", str]) -> "_UnresolvedRef":
        """Unlike NodeRef, UnresolvedRef is value-comparable (no conversion needed)."""
        return self


@dataclass(frozen=True, slots=True)
class NodeSignature:
    """Eq-comparable equivalent to a NodeRef, because NodeRef uses identity-based eq.
    This only works as long as all TransformGraphNode implement a purely value-based eq (not identity-based)"""

    name: CoordinateSystemName
    owner: TransformGraphNode


ResolvedRef = NodeRef[TransformGraphNode]
AnyRef = Union[ResolvedRef, _UnresolvedRef]
AnyRefSignature = Union[NodeSignature, _UnresolvedRef]


@dataclass(frozen=True, slots=True)
class TransformSignature:
    """Value-comparable equivalent to a Transform.
    Transform.source/target can be NodeRef, whose identity-based eq would degrade comparing
    it to other Transforms by type and values."""

    source: AnyRefSignature
    target: AnyRefSignature
    transform: "Transform"
    """The original Transform, unbound so it can be eq-compared"""


class CoordinateSystem(_AxisMapping[AxisKey, OmeZarrAxis], TransformGraphNode):
    """Fulfills two functions:

    - Representation specifically of OME-Zarr 0.6 coordinateSystem object
    - 'Virtual' graph node representing a space without attached data, as OME-Zarr 0.6 coordinateSystems are

    Kept separate from OmeZarrAxes to separate private graph implementation concerns from the public axis-property concerns.
    Also to avoid confusion, because the public "coordinate_system" concept isn't quite the same as this CoordinateSystem.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _ensure_axis_keys_and_names_synced(self._mapping)

    @property
    def axes(self) -> Tuple[AxisKey, ...]:
        return tuple(self.keys())

    def _axes_of(self, name: CoordinateSystemName) -> Tuple[AxisKey, ...]:
        return self.axes

    def _as_ref(self, name: CoordinateSystemName) -> NodeRef["CoordinateSystem"]:
        """For CoordinateSystem, making a ref means giving the coordinate system a name."""
        return NodeRef(str(name), self)

    @classmethod
    def fromkeys(cls, axes: OrderedAxes) -> "CoordinateSystem":
        return cls([(a, OmeZarrAxis(name=str(a))) for a in axes])

    @classmethod
    def from_ome_zarr(cls, system_or_multiscale_dict: Mapping[str, Any]):
        axis_dicts = system_or_multiscale_dict.get("axes")
        if not axis_dicts:
            # v0.1 and v0.2 did not have any axis metadata
            return cls(OmeZarrAxes.fromkeys(["t", "c", "z", "y", "x"]).with_types_inferred())
        if not isinstance(axis_dicts, list):
            raise ValueError(f"Invalid axis metadata. Expected list, received: {system_or_multiscale_dict!r}")
        if all(isinstance(axis_dict, str) for axis_dict in axis_dicts):
            # v0.3 allowed specifying a subset of tczyx, e.g. ["t", "c", "y", "x"]
            return cls(OmeZarrAxes.fromkeys(axis_dicts).with_types_inferred())
        items = []
        seen_axes = set()
        for axis_dict in axis_dicts:
            if (
                not isinstance(axis_dict, MappingABC)
                or not isinstance(axis_dict.get("name"), str)
                or not axis_dict["name"]
            ):
                raise ValueError(f"Invalid axis metadata: Missing/bad axis name. Received: {system_or_multiscale_dict}")
            if axis_dict["name"] in seen_axes:
                raise ValueError(f"Invalid axis metadata: Two axes named {axis_dict['name']!r} in {axis_dicts!r}")
            seen_axes.add(axis_dict["name"])
            items.append((axis_dict["name"], OmeZarrAxis.from_ome_zarr(axis_dict)))
        return cls(items)

    def to_ome_zarr(self, *, name: CoordinateSystemName, version: str) -> Dict[str, Json]:
        if not name and version not in PRE_TRANSFORMS_VERSIONS:
            raise ValueError(f"Cannot store coordinate system without name in OME-Zarr version {version}.")
        return {
            "axes": [axis.to_ome_zarr(version=version) for axis in self.values()],
            **({"name": name} if name else {}),
        }

    def get_unit(self) -> Unit:
        return Unit([(a, ax.unit or "") for a, ax in self.items()])


@dataclass(frozen=True, slots=True)
class Transform(ABC):
    """Coordinate transformation with OME-Zarr convention for source/target coordinates:
    `source_coords x t = target_coords`

    This convention prioritises *technical simplicity*, not mathematical theory.
    Transforming array indices or slicings to meaningful physical coordinates is simple:
    `[0, 124, 124] x Scale(1, 0.2, 0.2) = [0, 24.8, 24.8]`.

    The responsibility split is: AxisValues handle all semantic operations and arithmetic related
    to the values and concepts they represent.
    Transforms should only be concerned with managing endpoints (source, target).
    They should ideally remain an implementation detail for serializing image processing concepts like
    Multiscale and Scene (spatial relationships between Multiscales) to OME-Zarr; not part of the package API.

    For example, PixelSize has to/from vigra converters and arithmetic interactions with e.g. Factor.
    ScaleTransform conceptually corresponds to pixel size, but knows nothing about axes and does not do arithmetic
    outside of e.g. dimensionality-validating its endpoints and composing inside a TransformSequence.
    """

    _ome_zarr_name: Optional[str] = field(default=None, kw_only=True)
    source: Optional[AnyRef] = field(default=None, kw_only=True)
    """The transform graph node (coordinate system) whose coordinates this transform acts on"""
    target: Optional[AnyRef] = field(default=None, kw_only=True)
    """The transform graph node (coordinate system) whose coordinates this transform produces"""

    @property
    @abstractmethod
    def is_invertible(self) -> bool: ...
    @abstractmethod
    def inverted(self) -> "Transform": ...
    @abstractmethod
    def composed_with(self, earlier: "Transform") -> Optional["Transform"]:
        """Return one transform equivalent to applying `earlier` and then `self`.

        Composition preserves the most specific transform type that can represent the
        result without inspecting whether its payload happens to be an identity or a
        special case of another type. For example, composing two scale transforms
        returns a scale transform, including when their factors multiply to one.

        Return `None` when the transforms cannot be represented by one transform,
        their payload values are unavailable, or their dimensions or bound endpoints
        do not chain. Use `simplified` separately when a canonical, less general
        representation is wanted.
        """
        ...

    @abstractmethod
    def simplified(self) -> "Transform":
        """Return the simplest supported representation of this transform's payload.

        Inspect `self` (recursively for container transforms) and return another transform type,
        such as identity for a unit scale or a scale/translation sequence for an affine that can be
        decomposed as such.
        Return `self` when no simpler representation is available or payload values are unavailable.
        """
        ...

    def _simplified_preserving_lineages(self, originals: Tuple["Transform", ...]) -> "Transform":
        """Like `simplified()`, for a transform that was composed from the steps `originals` (in order, including
        this transform's own pieces). Override if the steps hold information that the composed payload lost, such as
        which input axis each output axis continues. By default, they are ignored."""
        return self.simplified()

    def canonicalized(self) -> "Transform":
        """Return the canonical form: Adjacent transforms composed, and each result simplified.

        A single transform has nothing to compose, so this is its simplified form. `TransformSequence` overrides it
        to compose runs and keep what the original steps say about axes."""
        return self.simplified()

    @abstractmethod
    def _ndim_by_payload(self) -> _EndpointDimensionConstraints:
        """Endpoint dimensionality constraints implied by this transform's payload."""
        ...

    def _axis_lineage(self, source_ndim: int) -> Optional[AxisLineage]:
        """For every output axis, the index of the input axis that it continues, or None if it is a new axis.

        Returns None if that is not known: Mixing transforms continue an input axis only if they say so, like
        affines, which keep the axes in place (see AffineTransform).
        """
        dependencies = self._axis_dependencies(source_ndim)
        if dependencies is None or any(len(sources) > 1 for sources in dependencies):
            return None
        return tuple(sources[0] if sources else None for sources in dependencies)

    def _axis_dependencies(self, source_ndim: int) -> Optional[AxisDependencies]:
        """For a source with `source_ndim` axes, tell which source axes each target axis depends on.

        Returns:
            One tuple per target axis, in target order, holding the indices of the source axes whose coordinates
            influence that target axis:

            - `()`: newly created axis (depends on nothing).
            - `(i,)`: the target axis descends from source axis `i` alone (it may still be scaled, flipped, or shifted by a constant).
            - `(i, j, ...)`: the target axis mixes several source axes (e.g. rotations).

            Source axes that no entry mentions are dropped.
            None if this can't be determined from the payload alone: default; path-backed payloads; and transforms
            whose dependence lives in array contents (displacements, coordinates).

        Raises:
            ValueError: Subclasses raise if `source_ndim` does not fit their payload.
        """
        return None

    @abstractmethod
    def _get_subtype_ome_zarr_properties(self, version: str) -> Dict[str, Json]:
        """Must return the OME-Zarr object properties that are specific to the respective Transform type.
        At a minimum, this includes {'type': '<ome-zarr type name>'}.
        The common properties (input/output) are handled in the base class."""
        pass

    def __post_init__(self) -> None:
        if self._ome_zarr_name is not None and (not isinstance(self._ome_zarr_name, str) or not self._ome_zarr_name):
            raise ValueError(f"Transform name must be a non-empty string. Received: {self._ome_zarr_name!r}")
        self._validate_bound_axes()

    def __repr__(self):
        # Omit None fields
        items = (f"{f.name}={getattr(self, f.name)!r}" for f in fields(self) if getattr(self, f.name) is not None)
        return f"{self.__class__.__name__}({', '.join(items)})"

    def to_ome_zarr(self, version: str, *, nodes_by_path: Optional[NodesByPath] = None) -> Dict[str, Json]:
        ome_zarr_transform_dict = self._get_subtype_ome_zarr_properties(version)
        if version in PRE_TRANSFORMS_VERSIONS:
            return ome_zarr_transform_dict
        if self._ome_zarr_name is not None:
            ome_zarr_transform_dict["name"] = self._ome_zarr_name
        source = self.source
        target = self.target
        if source is None or target is None:
            return ome_zarr_transform_dict
        input_dict = {}
        output_dict = {}
        for path, node in (nodes_by_path or {}).items():
            if node is None:
                continue
            if isinstance(source, NodeRef) and source.owner is node:
                input_dict = source.to_ome_zarr(version=version, path=path)
            if isinstance(target, NodeRef) and target.owner is node:
                output_dict = target.to_ome_zarr(version=version, path=path)
            if input_dict and output_dict:
                break
        input_dict = input_dict or source.to_ome_zarr(version=version)
        output_dict = output_dict or target.to_ome_zarr(version=version)
        ome_zarr_transform_dict.update({"input": input_dict, "output": output_dict})
        return ome_zarr_transform_dict

    @property
    def is_fully_bound(self) -> bool:
        return self.source is not None and self.target is not None

    @property
    def is_fully_unbound(self) -> bool:
        return self.source is None and self.target is None

    @property
    def is_fully_resolved(self) -> bool:
        return isinstance(self.source, NodeRef) and isinstance(self.target, NodeRef)

    @property
    def is_fully_unresolved(self) -> bool:
        return (self.source is None or isinstance(self.source, _UnresolvedRef)) and (
            self.target is None or isinstance(self.target, _UnresolvedRef)
        )

    def bound(self: _TransformSelf, source: Optional[AnyRef], target: Optional[AnyRef]) -> _TransformSelf:
        # binding required to use the Transform in a TransformGraph
        if source is not None and not isinstance(source, (NodeRef, _UnresolvedRef)):
            raise TypeError(f"can only bind to ref, not {source}")
        if target is not None and not isinstance(target, (NodeRef, _UnresolvedRef)):
            raise TypeError(f"can only bind to ref, not {target}")
        if source is self.source and target is self.target:
            return self
        return replace(self, source=source, target=target)

    def unbound(self: _TransformSelf) -> _TransformSelf:
        if self.is_fully_unbound:
            return self
        return replace(self, source=None, target=None)

    def with_resolved(self: _TransformSelf, path_nodes: Optional[NodesByPath]) -> _TransformSelf:
        """Resolve path-addressed _UnresolvedRef endpoints against the provided graph nodes."""
        if self.is_fully_resolved or not path_nodes:
            return self
        new_source = self._resolve_ref_by_path(self.source, path_nodes)
        new_target = self._resolve_ref_by_path(self.target, path_nodes)
        if new_source is self.source and new_target is self.target:
            return self
        return replace(self, source=new_source, target=new_target)

    def with_resolved_by_name(self: _TransformSelf, named_refs: Iterable[NodeRef]) -> _TransformSelf:
        """Resolve name-only _UnresolvedRef endpoints against refs from the same metadata batch.

        This is only for OME-Zarr parsing when coordinateSystems and coordinateTransformations
        were declared together in one metadata object. Coordinate-system names are not globally
        unique, so Scene resolution must use `with_resolved` with path-addressed Multiscales instead.
        """
        named_refs = tuple(named_refs)
        if self.is_fully_resolved or not named_refs:
            return self
        new_source = self._resolve_ref_by_name(self.source, named_refs)
        new_target = self._resolve_ref_by_name(self.target, named_refs)
        if new_source is self.source and new_target is self.target:
            return self
        return replace(self, source=new_source, target=new_target)

    @staticmethod
    def _resolve_ref_by_path(ref: Optional[AnyRef], path_nodes: NodesByPath) -> Optional[AnyRef]:
        if not isinstance(ref, _UnresolvedRef) or ref.path is None:
            return ref
        new_node = path_nodes.get(ref.path)
        if new_node is not None and ref.name is not None:
            try:
                return new_node._as_ref(ref.name)
            except NoSuchCoordinateSystemError:
                raise MismatchingMultiscaleError(path=ref.path, name=ref.name)
        return ref

    @staticmethod
    def _resolve_ref_by_name(ref: Optional[AnyRef], named_refs: Iterable[NodeRef]) -> Optional[AnyRef]:
        if not isinstance(ref, _UnresolvedRef) or not ref.name or ref.path is not None:
            return ref
        name_matches = [other for other in named_refs if other.name == ref.name]
        if len(name_matches) > 1:
            raise ValueError(
                f"Cannot resolve transform: Received multiple coordinate systems named '{ref.name}': "
                ", ".join([r.name for r in named_refs])
            )
        elif name_matches:
            return name_matches[0]
        return ref

    @classmethod
    def from_ome_zarr(cls, ome_dict: Mapping[str, Any]) -> "Transform":
        if not isinstance(ome_dict, MappingABC):
            raise ValueError(f"Invalid transform metadata. Expected mapping, received: {ome_dict!r}")
        t_type = ome_dict.get("type")
        if t_type == "identity":
            source, target = cls._parse_source_and_target(ome_dict)
            return IdentityTransform(_ome_zarr_name=cls._parse_name(ome_dict), source=source, target=target)
        elif t_type == "scale":
            from clearscale._transforms._transform_types import ScaleTransform

            return ScaleTransform.from_ome_zarr(ome_dict)
        elif t_type == "translation":
            from clearscale._transforms._transform_types import TranslationTransform

            return TranslationTransform.from_ome_zarr(ome_dict)
        elif t_type == "rotation":
            from clearscale._transforms._transform_types import RotationTransform

            return RotationTransform.from_ome_zarr(ome_dict)
        elif t_type == "affine":
            from clearscale._transforms._transform_types import AffineTransform

            return AffineTransform.from_ome_zarr(ome_dict)
        elif t_type == "coordinates":
            from clearscale._transforms._transform_types import CoordinatesTransform

            return CoordinatesTransform.from_ome_zarr(ome_dict)
        elif t_type == "displacements":
            from clearscale._transforms._transform_types import DisplacementsTransform

            return DisplacementsTransform.from_ome_zarr(ome_dict)
        elif t_type == "mapAxis":
            from clearscale._transforms._transform_types import MapAxisTransform

            return MapAxisTransform.from_ome_zarr(ome_dict)
        elif t_type == "projectAxis":
            from clearscale._transforms._transform_types import ProjectAxisTransform

            return ProjectAxisTransform.from_ome_zarr(ome_dict)
        elif t_type == "sequence":
            source, target = cls._parse_source_and_target(ome_dict)
            return TransformSequence(
                transforms=tuple(Transform.from_ome_zarr(td) for td in ome_dict["transformations"]),
                _ome_zarr_name=cls._parse_name(ome_dict),
                source=source,
                target=target,
            )
        elif t_type == "bijection":
            from clearscale._transforms._transform_types import BijectionTransform

            return BijectionTransform.from_ome_zarr(ome_dict)
        elif t_type == "byDimension":
            from clearscale._transforms._transform_types import ByDimensionTransform

            return ByDimensionTransform.from_ome_zarr(ome_dict)
        else:
            raise ValueError(f"Unknown transform type: {t_type!r}")

    @staticmethod
    def _parse_source_and_target(ome_dict: Mapping[str, Any]):
        endpoints: Dict[str, Optional[AnyRef]] = {"input": None, "output": None}
        for side in endpoints.keys():
            ref = ome_dict.get(side, {})
            if isinstance(ref, str) and ref:
                endpoints[side] = _UnresolvedRef(name=ref)
                continue
            if not isinstance(ref, dict):
                raise ValueError(f"Invalid transform endpoint metadata. Received: {ome_dict!r}")
            endpoints[side] = _UnresolvedRef.from_ome_zarr(ref)
        if bool(endpoints["input"]) != bool(endpoints["output"]):
            raise ValueError(f"Invalid transform (in/out must either both be undefined or both defined): {ome_dict!r}")
        source = endpoints["input"]
        target = endpoints["output"]
        return source, target

    @staticmethod
    def _parse_name(ome_dict: Mapping[str, Any]) -> Optional[str]:
        name = ome_dict.get("name")
        if not name:
            return None
        if not isinstance(name, str):
            raise ValueError(f"Invalid metadata: Name must be string. Received: {name!r}")
        return name

    def _validate_bound_axes(self) -> None:
        source_axes = self.source.axes if isinstance(self.source, NodeRef) else None
        target_axes = self.target.axes if isinstance(self.target, NodeRef) else None
        self._validate_ndims_compatible_with_payload(
            len(source_axes) if source_axes is not None else None,
            len(target_axes) if target_axes is not None else None,
            source_axes=source_axes,
            target_axes=target_axes,
        )

    def _validate_ndims_compatible_with_payload(
        self,
        source_ndim: Optional[int],
        target_ndim: Optional[int],
        *,
        source_axes: Optional[OrderedAxes] = None,
        target_axes: Optional[OrderedAxes] = None,
    ) -> None:
        ndim = self._ndim_by_payload()
        if ndim.is_unconstrained():
            return

        source_axes_suffix = f": {list(source_axes)}" if source_axes is not None else ""
        target_axes_suffix = f": {list(target_axes)}" if target_axes is not None else ""

        if source_ndim is not None:
            if ndim.source is not None:
                assert ndim.source_min == ndim.source_max == ndim.source, "enforced by constraint-object"
                if source_ndim != ndim.source:
                    raise ValueError(
                        f"{self.__class__.__name__} expects {ndim.source} source axes, but its source "
                        f"coordinate system has {source_ndim}{source_axes_suffix}"
                    )
            else:
                if ndim.source_min is not None and source_ndim < ndim.source_min:
                    raise ValueError(
                        f"{self.__class__.__name__} requires at least {ndim.source_min} source axes, but its source "
                        f"coordinate system has {source_ndim}{source_axes_suffix}"
                    )
                if ndim.source_max is not None and source_ndim > ndim.source_max:
                    raise ValueError(
                        f"{self.__class__.__name__} allows at most {ndim.source_max} source axes, but its source "
                        f"coordinate system has {source_ndim}{source_axes_suffix}"
                    )

        if target_ndim is not None:
            if ndim.target is not None:
                assert ndim.target_min == ndim.target_max == ndim.target, "enforced by constraint-object"
                if target_ndim != ndim.target:
                    raise ValueError(
                        f"{self.__class__.__name__} expects {ndim.target} target axes, but its target "
                        f"coordinate system has {target_ndim}{target_axes_suffix}"
                    )
            else:
                if ndim.target_min is not None and target_ndim < ndim.target_min:
                    raise ValueError(
                        f"{self.__class__.__name__} requires at least {ndim.target_min} target axes, but its target "
                        f"coordinate system has {target_ndim}{target_axes_suffix}"
                    )
                if ndim.target_max is not None and target_ndim > ndim.target_max:
                    raise ValueError(
                        f"{self.__class__.__name__} allows at most {ndim.target_max} target axes, but its target "
                        f"coordinate system has {target_ndim}{target_axes_suffix}"
                    )

        if ndim.delta is not None and source_ndim is not None and target_ndim is not None:
            actual_delta = target_ndim - source_ndim
            if actual_delta != ndim.delta:
                if ndim.delta == 0:
                    if source_axes is not None and target_axes is not None:
                        msg = (
                            f"{self.__class__.__name__} source and target must be same dimensionality: "
                            f"source {list(source_axes)} vs target {list(target_axes)}"
                        )
                    else:
                        msg = (
                            f"{self.__class__.__name__} source and target must be same dimensionality: "
                            f"source ndim={source_ndim} vs target ndim={target_ndim}"
                        )
                else:
                    axes_suffix = (
                        f": source {list(source_axes)} vs target {list(target_axes)}"
                        if source_axes is not None and target_axes is not None
                        else ""
                    )
                    msg = (
                        f"{self.__class__.__name__} requires target - source ndim = {ndim.delta}, "
                        f"but the bound coordinate systems have delta={actual_delta}{axes_suffix}"
                    )
                raise ValueError(msg)

    def _endpoints_can_chain_after(self, earlier: "Transform") -> bool:
        if earlier.target is not None and self.source is not None:
            return earlier.target == self.source
        self_ndim = self._ndim_by_payload()
        earlier_ndim = earlier._ndim_by_payload()
        if self_ndim.source is None or earlier_ndim.target is None:
            return True
        return self_ndim.source == earlier_ndim.target

    def _composed_source(self, earlier: "Transform") -> Optional[AnyRef]:
        return earlier.source if earlier.source is not None else self.source

    def _composed_target(self, earlier: "Transform") -> Optional[AnyRef]:
        return self.target if self.target is not None else earlier.target

    def _summary(self) -> str:
        """One-line description in OME-Zarr's vocabulary: type and flat payload, omitting nested payloads."""
        payload = self.unbound().to_ome_zarr("0.6")
        kind = payload.pop("type")
        flat_values = [
            str(value)
            for key, value in payload.items()
            if (
                key != "name"
                and not isinstance(value, dict)
                and not (isinstance(value, list) and any(isinstance(item, dict) for item in value))
            )
        ]
        return " ".join([str(kind), *flat_values])

    def to_signature(self, rename: Mapping["NodeRef", str]) -> "TransformSignature":
        """Return a value-comparable representation of self (NodeRef endpoints use identity-based eq)."""
        assert (
            self.source is not None
        ), "should only be used in context of a TransformGraph, where all Transforms are fully bound"
        source_sig = self.source.to_signature(rename)
        assert (
            self.target is not None
        ), "should only be used in context of a TransformGraph, where all Transforms are fully bound"
        target_sig = self.target.to_signature(rename)
        return TransformSignature(source_sig, target_sig, self.unbound())


@dataclass(frozen=True, slots=True, repr=False)
class IdentityTransform(Transform):
    # Note (to be deleted): Identity is actually not representable as affine
    # because it has no payload, so it does not know its ndim...
    @property
    def is_invertible(self) -> bool:
        return True

    def inverted(self) -> "IdentityTransform":
        return replace(self, source=self.target, target=self.source)

    def composed_with(self, earlier: "Transform") -> Optional["Transform"]:
        if not self._endpoints_can_chain_after(earlier):
            return None
        return replace(earlier).bound(source=self._composed_source(earlier), target=self._composed_target(earlier))

    def simplified(self) -> "IdentityTransform":
        return self

    def _ndim_by_payload(self) -> _EndpointDimensionConstraints:
        return _EndpointDimensionConstraints(delta=0)

    def _axis_dependencies(self, source_ndim: int) -> AxisDependencies:
        return tuple((i,) for i in range(source_ndim))

    def _get_subtype_ome_zarr_properties(self, version: str) -> Dict[str, Json]:
        return {"type": "identity"}


@dataclass(frozen=True, slots=True, repr=False)
class TransformSequence(Transform):
    transforms: Tuple[Transform, ...] = field(default=())

    @property
    def is_invertible(self) -> bool:
        return all(t.is_invertible for t in self.transforms)

    def inverted(self) -> "TransformSequence":
        if not self.is_invertible:
            raise ValueError("TransformSequence is not invertible: contains non-invertible transform(s).")
        return TransformSequence(tuple(reversed([t.inverted() for t in self.transforms]))).bound(
            source=self.target, target=self.source
        )

    def composed_with(self, earlier: "Transform") -> Optional["Transform"]:
        if not self._endpoints_can_chain_after(earlier):
            return None
        source = self._composed_source(earlier)
        target = self._composed_target(earlier)
        new_transforms = (earlier,)
        if type(earlier) is TransformSequence:  # exact type check to avoid ome_zarr.MultiscaleTransforms
            new_transforms = earlier.transforms
        return replace(self, transforms=new_transforms + self.transforms, source=None, target=None).bound(
            source=source, target=target
        )

    def simplified(self) -> "Transform":
        """Simplify without collapsing. Needed for recursive simplification within Bijection and ByDimension"""
        return self._with_simplified_steps(t.simplified() for t in self.transforms)

    def _get_subtype_ome_zarr_properties(self, version: str) -> Dict[str, Json]:
        return {
            "type": "sequence",
            "transformations": [t.to_ome_zarr(version) for t in self.transforms],
        }

    def to_ome_zarr(self, version: str, *, nodes_by_path: Optional[NodesByPath] = None) -> Dict[str, Json]:
        if version in PRE_TRANSFORMS_VERSIONS:
            raise ValueError("TransformSequence cannot be serialized to OME-Zarr older than 0.6")
        return super(TransformSequence, self).to_ome_zarr(version, nodes_by_path=nodes_by_path)

    def __post_init__(self):
        if not self.transforms:
            raise ValueError("Cannot make empty TransformSequence.")
        if any(not isinstance(t, Transform) for t in self.transforms):
            raise ValueError("All children must be Transform instances.")
        for i, (a, b) in enumerate(zip(self.transforms, self.transforms[1:])):
            if a.target is not None and b.source is not None and a.target != b.source:
                raise ValueError(f"Transform chain broken at {i}->{i+1}: {a.target!r} != {b.source!r}")
        # Infer source/target from children if not explicitly provided
        inferred_source = self.transforms[0].source
        inferred_target = self.transforms[-1].target
        if self.source is None and inferred_source is not None:
            object.__setattr__(self, "source", inferred_source)
        if self.target is None and inferred_target is not None:
            object.__setattr__(self, "target", inferred_target)
        if self.source != inferred_source and inferred_source is not None:
            raise ValueError(
                f"TransformSequence.source must be (first child).source. Received {self.source!r} != {inferred_source!r}"
            )
        if self.target != inferred_target and inferred_target is not None:
            raise ValueError(
                f"TransformSequence.target must be (last child).target. Received {self.target!r} != {inferred_target!r}"
            )
        self._validate_child_ndim_chain()
        Transform.__post_init__(self)
        # Now that endpoint-independent validation has passed (relative ndim of the children is valid),
        # check again if concrete (absolute) endpoint ndim are known.
        source_ndim = len(self.source.axes) if isinstance(self.source, NodeRef) else None
        target_ndim = len(self.target.axes) if isinstance(self.target, NodeRef) else None
        if source_ndim is not None or target_ndim is not None:
            self._validate_child_ndim_chain(source_ndim, target_ndim)

    def _ndim_by_payload(self) -> _EndpointDimensionConstraints:
        constraints = tuple(t._ndim_by_payload() for t in self.transforms)
        first_ndim = constraints[0]
        last_ndim = constraints[-1]
        delta = None
        if all(ndim.delta is not None for ndim in constraints):
            delta = sum(cast(int, ndim.delta) for ndim in constraints)
        elif first_ndim.source is not None and last_ndim.target is not None:
            delta = last_ndim.target - first_ndim.source
        return _EndpointDimensionConstraints(
            source=first_ndim.source,
            target=last_ndim.target,
            source_min=first_ndim.source_min,
            target_min=last_ndim.target_min,
            source_max=first_ndim.source_max,
            target_max=last_ndim.target_max,
            delta=delta,
        )

    def __hash__(self):
        return hash(self.transforms)

    def __eq__(self, other):
        return isinstance(other, TransformSequence) and self.transforms == other.transforms

    def __iter__(self):
        return iter(self.transforms)

    def __len__(self):
        return len(self.transforms)

    def __getitem__(self, item):
        return self.transforms[item]

    def bound(
        self: _TransformSequenceSelf, source: Optional[AnyRef], target: Optional[AnyRef]
    ) -> _TransformSequenceSelf:
        # Override from base: Sequence needs to update endpoint transforms
        new_transforms: Tuple[Transform, ...]
        if len(self.transforms) == 1:
            first = self.transforms[0].bound(source=source, target=target)
            new_transforms = (first,)
        else:
            first = self.transforms[0].bound(source=source, target=self.transforms[0].target)
            last = self.transforms[-1].bound(source=self.transforms[-1].source, target=target)
            new_transforms = (first,) + self.transforms[1:-1] + (last,)
        if (
            source is self.source
            and target is self.target
            and all(new is old for new, old in zip(new_transforms, self.transforms))
        ):
            return self
        return replace(self, source=source, target=target, transforms=new_transforms)

    def unbound(self: _TransformSequenceSelf) -> _TransformSequenceSelf:
        children = tuple(c.unbound() for c in self.transforms)
        if self.is_fully_unbound and all(new is old for new, old in zip(children, self.transforms)):
            return self
        return replace(self, transforms=children, source=None, target=None)

    def _axis_lineage(self, source_ndim: int) -> Optional[AxisLineage]:
        return self._composed_lineage(self._iter_flattened(), source_ndim)

    def canonicalized(self) -> "Transform":
        """Compose and simplify consecutive runs of steps that can compose, preserving axis lineage explicitly."""
        return self._with_simplified_steps(
            composed._simplified_preserving_lineages(originals) for composed, originals in self._iter_composed_runs()
        )

    def _collapsed(self) -> "Transform":
        """Full numerical collapse across all transforms. The result may lose axis lineage information.
        I.e. only semantically identical to self when self contains no MapAxis or ProjectAxis.
        Retained (1) to compose pure physical sequences (scale, translation etc.), (2) as a test entrypoint."""
        composed = tuple(transform for transform, _ in self._iter_composed_runs())
        return composed[0] if len(composed) == 1 else replace(self, transforms=composed)

    def _iter_composed_runs(self) -> Iterator[Tuple[Transform, Tuple[Transform, ...]]]:
        """Collapse consecutive runs of composable transforms, and return each run's composed result alongside
        its original transforms."""
        flattened = self._iter_flattened()
        composed = next(flattened)
        originals = [composed]
        for current in flattened:
            merged = current.composed_with(composed)
            if merged is None:
                yield composed, tuple(originals)
                composed, originals = current, [current]
            else:
                composed = merged
                originals.append(current)
        yield composed, tuple(originals)

    @staticmethod
    def _composed_lineage(transforms: Iterable[Transform], source_ndim: int) -> Optional[AxisLineage]:
        lineage: AxisLineage = tuple(range(source_ndim))
        for transform in transforms:
            step = transform._axis_lineage(len(lineage))
            if step is None:
                return None
            lineage = tuple(None if source is None else lineage[source] for source in step)
        return lineage

    def _with_simplified_steps(self, steps: Iterable[Transform]) -> "Transform":
        flattened: List[Transform] = []
        for step in steps:
            if type(step) is TransformSequence:  # preserve MultiscaleTransforms
                flattened.extend(step.transforms)
            elif not isinstance(step, IdentityTransform):
                flattened.append(step)
        if not flattened:
            return IdentityTransform(source=self.source, target=self.target)
        if len(flattened) == 1:
            return flattened[0].bound(source=self.source, target=self.target)
        return replace(self, transforms=tuple(flattened), source=None, target=None).bound(
            source=self.source, target=self.target
        )

    def _validate_child_ndim_chain(self, source_ndim: Optional[int] = None, target_ndim: Optional[int] = None) -> None:
        """Check that the children's payload ndim constraints can be satisfied one after another.
        Without `source_ndim`, only checks that *some* source ndim exists that makes the chain work.
        With the exactly known `source_ndim` and/or `target_ndim` (from bound endpoints), also checks the chain
        against these absolute values."""
        earlier_target_min: Optional[int] = source_ndim
        earlier_target_max: Optional[int] = source_ndim
        earlier: Optional[Transform] = None

        for transform in self.transforms:
            ndim = transform._ndim_by_payload()
            source_min = ndim.source_min
            source_max = ndim.source_max

            if earlier_target_min is not None:
                source_min = max(source_min or earlier_target_min, earlier_target_min)
            if earlier_target_max is not None:
                source_max = min(source_max or earlier_target_max, earlier_target_max)

            if source_max is not None and source_min is not None and source_min > source_max:
                if earlier is None:
                    raise ValueError(
                        f"Transform chain ndim mismatch: {type(transform).__name__}(ndim={ndim!r}) cannot "
                        f"receive the chain's {source_ndim} source axes."
                    )
                # source_max must have come from earlier. min>max on current ndim would be dev error caught earlier.
                raise ValueError(
                    f"Transform chain ndim mismatch: {source_min=} > {source_max=}. "
                    f"{type(earlier).__name__}(ndim={earlier._ndim_by_payload()!r}) != "
                    f"{type(transform).__name__}(ndim={ndim!r})"
                )

            if ndim.delta is None:
                target_min = ndim.target_min
                target_max = ndim.target_max
            else:
                target_min = source_min + ndim.delta if source_min is not None else None
                target_max = source_max + ndim.delta if source_max is not None else None
                if ndim.target_min is not None:
                    target_min = max(target_min or ndim.target_min, ndim.target_min)
                if ndim.target_max is not None:
                    target_max = min(target_max if target_max is not None else ndim.target_max, ndim.target_max)

            if target_min is not None and target_max is not None and target_min > target_max:
                raise ValueError(
                    f"Transform chain ndim mismatch: {target_min=} > {target_max=}. "
                    f"{type(transform).__name__}(ndim={ndim!r}) after {source_min=}, {source_max=}"
                )

            earlier_target_min = target_min
            earlier_target_max = target_max
            earlier = transform

        if target_ndim is not None and (
            (earlier_target_min is not None and target_ndim < earlier_target_min)
            or (earlier_target_max is not None and target_ndim > earlier_target_max)
        ):
            raise ValueError(
                f"Transform chain ndim mismatch: the chain produces between {earlier_target_min} and "
                f"{earlier_target_max} target axes from {source_ndim} source axes, but the target has {target_ndim}."
            )

    def _summary(self) -> str:
        return " -> ".join(transform._summary() for transform in self.transforms)

    def _iter_flattened(self) -> Iterator[Transform]:
        """Performance-optimisation for recursively iterating and flattening this sequence and its child sequences."""
        for transform in self.transforms:
            if type(transform) is TransformSequence:  # preserve MultiscaleTransforms
                yield from transform._iter_flattened()
            else:
                yield transform


def _ordered_unique_refs(refs: Iterable[_RefT]) -> Tuple[_RefT, ...]:
    """Deduplicate graph refs while preserving order."""
    return tuple(dict.fromkeys(refs))


def _is_owner_coordinate_system(ref: Optional[AnyRef]) -> TypeGuard[NodeRef["CoordinateSystem"]]:
    """Makes pyright happy with TransformGraph.connected_system_refs."""
    return isinstance(ref, NodeRef) and isinstance(ref.owner, CoordinateSystem)


@dataclass(frozen=True, init=False)
class TransformGraph:
    """Transform graphs consist of

    - Transforms as edges, and
    - Multiscales and CoordinateSystems as nodes.

    The TransformGraph is defined primarily via Transforms.
    Nodes are managed by the respective Transforms.

    In OME-Zarr, the TransformGraph corresponds to two metadata keys:

    ```
    {
      "coordinateSystems": [...],
      "coordinateTransformations": [...],
    }
    ```

    As present on multiscale and scene metadata.
    """

    transforms: Tuple[Transform, ...]  # This could be ~15k entries in prod
    """Transforms define the graph. Their `.source` and `.target` are the graph nodes."""
    system_refs: Tuple[NodeRef[CoordinateSystem], ...] = ()
    """Keeps references to coordinate systems on `transforms` whose order of declaration matters.
    This also enables the plain Multiscale with no transforms (only a single coordinate system).
    Must otherwise be a subset of the .source/.target nodes on `transforms`."""

    def __bool__(self):
        return bool(self.transforms) or bool(self.system_refs)

    @functools.cached_property
    def all_system_refs(self) -> Tuple[NodeRef[CoordinateSystem], ...]:
        """All CoordinateSystem instances this graph knows."""
        return _ordered_unique_refs(chain(self.system_refs, self.connected_system_refs))

    @functools.cached_property
    def connected_system_refs(self) -> Tuple[NodeRef[CoordinateSystem], ...]:
        """Only CoordinateSystem instances that can be reached by graph traversal."""
        return tuple(ref for ref in self.node_refs if _is_owner_coordinate_system(ref))

    @functools.cached_property
    def node_refs(self) -> Tuple[AnyRef, ...]:
        """All nodes (CoordinateSystems and Multiscales) that can be reached by graph traversal."""
        return _ordered_unique_refs(ref for t in self.transforms for ref in (t.source, t.target) if ref is not None)

    @functools.cached_property
    def unresolved_transforms(self) -> Tuple[Transform, ...]:
        return tuple(
            t for t in self.transforms if isinstance(t.source, _UnresolvedRef) or isinstance(t.target, _UnresolvedRef)
        )

    def structural_signature(
        self, *, rename: Mapping["NodeRef", str]
    ) -> FrozenSet[Tuple[Union[NodeSignature, TransformSignature], int]]:
        """Identity-cleared representation of this graph, for structural comparisons.
        Contains (signature, count) pairs: Once `rename` makes distinct nodes indistinguishable, graphs with
        a different number of equal nodes or edges must still compare unequal."""
        edges = tuple(t.to_signature(rename) for t in self.transforms)
        # Need all_system_refs: system_refs may include CoordinateSystems not referenced by any Transform,
        # but it may also include an arbitrary subset of the CoordinateSystems that *are* referenced.
        # The signature is therefore the total set of systems.
        systems = tuple(r.to_signature(rename) for r in self.all_system_refs)
        return frozenset(Counter(chain(systems, edges)).items())

    def __init__(
        self,
        transforms: Iterable[Transform],
        system_refs: Iterable[NodeRef[CoordinateSystem]] = (),
    ):
        transforms = tuple(transforms)
        bad_types = [t for t in transforms if not isinstance(t, Transform)]
        if bad_types:
            raise TypeError(f"Graph edges must be Transform instances: {bad_types}")
        bad = [t for t in transforms if not t.is_fully_bound]
        if bad:
            raise ValueError(f"Graph transforms must have bound endpoints: {bad}")
        object.__setattr__(self, "transforms", transforms)
        object.__setattr__(self, "system_refs", _ordered_unique_refs(system_refs))

    @classmethod
    def single_isolated_system(cls, sys_ref: NodeRef[CoordinateSystem]):
        return cls([], system_refs=(sys_ref,))

    @classmethod
    def from_ome_zarr(cls, transform_dicts: Optional[List[Dict]], system_dicts: Optional[List[Dict]]):
        transform_dicts = transform_dicts or []
        system_dicts = system_dicts or []
        if not isinstance(transform_dicts, list) or not isinstance(system_dicts, list):
            raise ValueError(
                "Invalid graph metadata: Expected lists. "
                f"Received coordinate systems: {system_dicts!r} and transforms: {transform_dicts!r}"
            )
        named_systems: List[NodeRef[CoordinateSystem]] = []
        seen_names = set()
        for system_dict in system_dicts:
            if not isinstance(system_dict, MappingABC):
                raise ValueError(
                    f"Invalid graph metadata: Expected coordinate system dictionary. Received: {system_dict!r}"
                )
            system = CoordinateSystem.from_ome_zarr(system_dict)
            name: Optional[CoordinateSystemName] = system_dict.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"Invalid metadata: Coordinate system has no name. Received: {system_dict}")
            if name in seen_names:
                raise ValueError(
                    f'Invalid metadata: Multiple coordinate systems named "{name}". Received: {system_dict}'
                )
            named_systems.append(system._as_ref(name))
            seen_names.add(name)
        transforms: List[Transform] = []
        for transform_dict in transform_dicts:
            t: Transform = Transform.from_ome_zarr(transform_dict).with_resolved_by_name(named_systems)
            if not t.is_fully_bound:
                raise ValueError(
                    f'Transform input and output must have "path", "name" or both. Received: {transform_dict}'
                )
            transforms.append(t)
        graph = TransformGraph(transforms, system_refs=tuple(named_systems))
        return graph

    def to_ome_zarr(
        self,
        version="0.6",
        nodes_by_path: Optional[NodesByPath] = None,
    ) -> Dict[str, Json]:
        """Return a dict like:

        ```
        {
            "coordinateSystems": List[Dict] (required for Multiscale, optional for Scene)
            "coordinateTransformations": List[Dict] (required for Scene, optional for Multiscale)
        }
        ```
        """
        if version not in TRANSFORM_GRAPH_VERSIONS:
            raise ValueError(
                f"Unsupported OME-Zarr version {version!r}. "
                f"Graphs can only be written to {' and '.join(map(repr, TRANSFORM_GRAPH_VERSIONS))}."
            )
        systems = [
            ref.owner.to_ome_zarr(name=ref.name, version=version)
            for ref in self.all_system_refs
            if isinstance(ref.owner, CoordinateSystem)
        ]
        transform_dicts = []
        requires_path = []
        for t in self.transforms:
            assert t.source is not None and t.target is not None, "transforms in graphs must be bound"
            if isinstance(t.source, NodeRef) and not isinstance(t.source.owner, CoordinateSystem):
                requires_path.append(t.source.owner)
            if isinstance(t.target, NodeRef) and not isinstance(t.target.owner, CoordinateSystem):
                requires_path.append(t.target.owner)
            transform_dicts.append(t.to_ome_zarr(version, nodes_by_path=nodes_by_path))
        if requires_path:
            provided = [] if nodes_by_path is None else [id(node) for node in nodes_by_path.values()]
            missing = [ms for ms in requires_path if id(ms) not in provided]
            if missing:
                raise ValueError(f"Paths for all Multiscales must be provided. Missing: {missing!r}")
        d: Dict[str, Json] = {}
        if systems:
            d["coordinateSystems"] = systems
        if transform_dicts:
            d["coordinateTransformations"] = transform_dicts
        return d

    def _repr_lines(
        self, names: Callable[[AnyRef], Optional[str]] = lambda ref: None, *, hide: Iterable[AnyRef] = ()
    ) -> List[str]:
        """The `graph:` block for the repr of an object containing this graph (empty if there is nothing to show).
        It is introduced by a colon rather than `=` because it is a rendering of this graph, not an attribute.

        Args:
            names: Gives refs the container knows better names for (e.g. "<self>"). Returning None falls back to
                the default of name and axes.
            hide: Declared coordinate systems the container shows in some other way.
        """
        hidden = tuple(hide)
        lines = list_truncated(
            [ref for ref in self.system_refs if ref not in hidden],
            lambda ref: f"{ref.name!r}={ref.owner!r},",
            "coordinate systems",
            indent="    ",
        )
        lines.extend(
            list_truncated(
                self.transforms,
                lambda t: (
                    f"({self._repr_label(t.source, names)} -> {self._repr_label(t.target, names)})="
                    f"Transform({t.unbound().to_ome_zarr('0.6')}),"
                ),
                "transforms",
                indent="    ",
            )
        )
        return ["  graph:", *lines] if lines else []

    def _str_lines(self, names: Callable[[AnyRef], Optional[str]] = lambda ref: None) -> List[str]:
        """One `source -> target: kind payload` line per transform for the str of an object containing this graph.
        `names` is as in `_repr_lines`."""
        return list_truncated(
            self.transforms,
            lambda t: (
                f"{self._repr_label(t.source, names, compact=True)} -> {self._repr_label(t.target, names, compact=True)}: "
                f"{t._summary()}"
            ),
            "transforms",
            indent="  ",
        )

    @staticmethod
    def _repr_label(ref: Optional[AnyRef], names: Callable[[AnyRef], Optional[str]], compact: bool = False) -> str:
        """Name a graph endpoint for display. `compact` renders axes like (z, y, x) instead of ('z', 'y', 'x')."""
        if ref is None:  # Graphs only hold bound transforms, but repr must never raise
            return "<unbound>"
        name = names(ref)
        if name is not None:
            return name
        if isinstance(ref, _UnresolvedRef):
            return repr(f"{ref.path}#{ref.name}" if ref.path and ref.name else ref.path or ref.name)
        axes = f"({', '.join(map(str, ref.axes))})" if compact else str(ref.axes)
        return f"{ref.name!r}{axes}"

    def path_between(
        self,
        source: AnyRef,
        target: AnyRef,
        allow_inverse=True,
        validate_rfc5_connectedness=False,
    ) -> Optional[List[Transform]]:
        if source == target:
            return []

        # Adjacency - could be worth caching for performance
        graph = defaultdict(list)
        for t in self.transforms:
            assert t.source is not None and t.target is not None, "graphs must never contain unbound transforms."
            graph[t.source].append((t.target, t, False))  # (dest, transform, is_inverse)
            if validate_rfc5_connectedness or (allow_inverse and t.is_invertible):
                graph[t.target].append((t.source, t, True))

        # BFS tracking (predecessor, transform) instead of copying paths
        visited: Dict[AnyRef, Optional[Tuple[AnyRef, Transform]]] = {source: None}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            if node == target:
                break
            for neighbor, transform, is_inverse in graph[node]:
                if neighbor not in visited:
                    visited[neighbor] = (node, transform.inverted() if is_inverse else transform)
                    queue.append(neighbor)

        if target not in visited:
            return None

        # Reconstruct path
        path = []
        node = target
        step = visited[node]
        while step is not None:
            predecessor, transform = step
            path.append(transform)
            node = predecessor
            step = visited[node]
        path.reverse()
        return path
