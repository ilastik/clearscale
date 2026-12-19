"""Private helpers that support Multiscale and Scene to/from_ome_zarr methods"""

import copy
import math
import numbers
import re
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import (
    Union,
    Dict,
    List,
    Any,
    Optional,
    Tuple,
    Iterable,
    Callable,
    Literal,
)

from clearscale._axis_values import Translation, PixelSize, AxisKey, Factor
from clearscale._services.display import truncated
from clearscale._services.matrices import is_identity_scale
from clearscale._transforms import (
    TransformSequence,
    ScaleTransform,
    TranslationTransform,
    TransformGraph,
    NodeRef,
    CoordinateSystem,
    OmeZarrAxes,
    _UnresolvedRef,
    PRE_TRANSFORMS_VERSIONS,
    Transform,
    TransformSignature,
    IDENTITY_TOLERANCE,
)
from clearscale.types import ShapeValue, ShapeSource, Json, CoordinateSystemName, ZarrArray, ZarrGroup

logger = logging.getLogger(__name__)
SUPPORTED_VERSIONS_READ = ("0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.9.dev2")
SUPPORTED_VERSIONS_WRITE = ("0.4", "0.5", "0.6", "0.9.dev2")

OME_ZARR_TRANSFORM = Mapping[str, Any]
"""Single transform.

- "type": str (Possible values vary by version. Inside OME_ZARR_DATASET only "scale" and "translation")
- "scale": List[float] (if type=="scale")
- "translation": List[float] (if type=="translation")
- "input": 0.6+ only, inside OME_ZARR_DATASET, dict with key "path" (str)
- "output": 0.6+ only, inside OME_ZARR_DATASET, dict with key "name" (str)
"""
OME_ZARR_TRANSFORMS = Union[OME_ZARR_TRANSFORM, List[OME_ZARR_TRANSFORM]]
OME_ZARR_DATASET = Mapping[str, Any]
"""Single dataset (scale-level).

- "path": str
- "coordinateTransformations": List[OME_ZARR_TRANSFORM]
"""
OME_ZARR_MULTISCALE = Mapping[str, Any]
"""Single entry of ["multiscales"] list.

- "datasets": List[OME_ZARR_DATASET]
- "axes": 0.3: List[str] (axis key strings), 0.4 and 0.5: List[Dict] (axis key under "name")
- "coordinateSystems": 0.6+ only, List[Dict] (containing "axes" List[Dict] with "name" keys)
- "coordinateTransformations": List[OME_ZARR_TRANSFORM]; 0.4 and 0.5: as inside "datasets"; 0.6: like in Scene
"""
GetShapeFunction = Callable[[str], Tuple[int, ...]]
"""- path: Relative path to a zarr array.
- Returns: The `.shape` of the array at that path.
"""
SYNTHETIC_EXTERNAL_NAME = "_legacy_external"
"""Ref name for a synthetic CoordinateSystem added when parsing 0.4 and 0.5 metadata that defines
multiscale["coordinateTransformations"] (multiscale-global transforms).
Using a constant is convenient for now:

- If we make unique names (like e.g. the Multiscale's intrinsic), Multiscale.__eq__ needs a way to recognise
  these synthetic refs whose names shouldn't matter for equality
- `with_coordinate_system` safeguards against duplicates in case someone wants to explicitly add "_legacy_external"
- `as_derived_from` handles the duplicate on the off-chance someone multiply derives from this Multiscale

Replace with more robust mechanism if more special treatments within the graph become necessary.
"""


OME_ZARR_PATH_RE = re.compile(
    r"""
    ^                       # start of string
    [A-Za-z0-9._-]+         # first path segment: no empty, no special chars
    (?:                     # additional segments: (non-capturing)
        /                   #   forward slash as separator
        [A-Za-z0-9._-]+     #   another valid segment
    )*                      # zero or more additional segments
    $                       # end of string
    """,
    re.VERBOSE,
)


MIN_NDIM = 2
MAX_NDIM = 5
MIN_SPACE_AXES = 2
MAX_SPACE_AXES = 3


@dataclass(frozen=True, slots=True, repr=False)
class InvalidObject:
    """Metadata of a multiscale or scene that clearscale could not accept, and why."""

    kind: Literal["multiscale", "scene"]
    metadata: Any  # Mapping[str, Any] ?
    """The metadata exactly as found in the group's attributes."""
    error: str
    """Explains why the metadata is invalid or unsupported by clearscale."""

    def __repr__(self):
        """Truncated, since the metadata can be arbitrarily large and invalid objects are not worth the screen space."""
        return (
            f"{type(self).__name__}({self.kind!r}, error={truncated(self.error, 100)!r}, "
            f"metadata={truncated(repr(self.metadata), 60)})"
        )


@dataclass(slots=True)
class MultiscaleProperties:
    """Additional properties of multiscale metadata that OME-Zarr loosely specifies.

    The standard describes what 'should' be written in them, but nothing about how the values
    should be interpreted. In practice, they are arbitrary fields for display purposes only.
    Since their semantics are not defined, clearscale does not use them for internal logic.

    Caution:
        Mutable! All values stored here must be JSON-compatible.
    """

    type: str = ""
    """The 'type' of downscaling method used to create the pyramid"""
    name: str = ""
    """Display name"""
    metadata: Dict[str, Any] = field(default_factory=dict)
    """Scaling method description. This *should* specify keys 'method', 'version', 'args', 
    'kwargs', and 'description' (refer to OME-Zarr specification)"""
    omero: Optional["Omero"] = None
    """Display/rendering metadata"""
    image_label: Optional["ImageLabel"] = None
    """Marks this multiscale as a label (segmentation) image."""

    def __bool__(self):
        return bool(self.type or self.name or self.metadata or self.omero or self.image_label)

    @classmethod
    def from_ome_zarr(cls, multiscale_dict: OME_ZARR_MULTISCALE) -> "MultiscaleProperties":
        typ = multiscale_dict.get("type", "")
        if not isinstance(typ, str):
            typ = ""
        name = multiscale_dict.get("name", "")
        if not isinstance(name, str):
            name = ""
        metadata = multiscale_dict.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        return cls(type=typ, name=name, metadata=metadata)

    def to_ome_zarr(self) -> Dict[str, Json]:
        d: Dict[str, Json] = {}
        if self.type:
            d["type"] = self.type
        if self.name:
            d["name"] = self.name
        if self.metadata and isinstance(self.metadata, dict):
            d["metadata"] = copy.deepcopy(self.metadata)
        elif self.metadata:
            raise ValueError(f"Must not replace Multiscale.ome.metadata. Found: {self.metadata}")
        return d


@dataclass(frozen=True, slots=True, init=False)
class OmeroWindow:
    """Windowing (contrast) settings for one OmeroChannel."""

    start: float
    """Start of the rendering window."""
    end: float
    """End of the rendering window."""
    min: Optional[float]
    """Default lower bound for `start`, e.g. for viewers' sliders. Mandatory when writing OME-Zarr 0.4, 0.5 or 0.6."""
    max: Optional[float]
    """Default upper bound for `end`, e.g. for viewers' sliders. Mandatory when writing OME-Zarr 0.4, 0.5 or 0.6."""

    def __init__(self, *, start: float, end: float, min: Optional[float] = None, max: Optional[float] = None):
        object.__setattr__(self, "start", self._as_finite_float(start))
        object.__setattr__(self, "end", self._as_finite_float(end))
        object.__setattr__(self, "min", None if min is None else self._as_finite_float(min))
        object.__setattr__(self, "max", None if max is None else self._as_finite_float(max))

    def to_ome_zarr(self, version: str) -> Dict[str, Json]:
        """Raises ValueError if `min` or `max` is missing, but `version` requires them. Only 0.9.dev2 does not."""
        result: Dict[str, Json] = {"start": self.start, "end": self.end}
        for name, value in (("min", self.min), ("max", self.max)):
            if value is not None:
                result[name] = value
            elif version != "0.9.dev2":
                raise ValueError(
                    f"Cannot write OME-Zarr {version}: OmeroWindow.{name} is None. "
                    f"Only OME-Zarr 0.9.dev2 allows absent {name}."
                )
        return result

    @classmethod
    def from_ome_zarr(cls, window_dict: Any) -> Optional["OmeroWindow"]:
        if not isinstance(window_dict, Mapping):
            return None
        try:
            return cls(
                start=window_dict["start"],
                end=window_dict["end"],
                min=window_dict.get("min"),
                max=window_dict.get("max"),
            )
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _as_finite_float(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"Expected a number, received: {value!r}")
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"Expected a finite number, received: {value!r}")
        return result


@dataclass(frozen=True, slots=True, init=False)
class OmeroChannel:
    """One entry of omero.channels.

    Writing OME-Zarr 0.4, 0.5 or 0.6 requires `color`, and `window` (with all properties set).
    If any of these are None, the metadata can only be written as OME-Zarr 0.9.dev2.

    Not hashable because its mutable extra metadata participates in equality."""

    __hash__ = None  # type: ignore[assignment]
    _HEX_COLOR_RE = re.compile(r"^[0-9A-Fa-f]{6}$")
    _MODELLED_KEYS = ("color", "window", "label", "active", "inverted")

    color: Optional[str]
    """6 hex digits, e.g. 'FF00AA'. Normalized to upper case; a leading '#' is accepted on read."""
    window: Optional[OmeroWindow]
    label: Optional[str]
    """Channel name."""
    active: Optional[bool]
    """Whether the channel should be displayed."""
    inverted: Optional[bool]
    """Whether the rendering of darkest to brightest pixels should be inverted."""
    extra: Mapping[str, Any] = field(default_factory=dict)
    """Channel keys other than the properties above (e.g. 'family', 'coefficient'). Keys of the properties above
    are ignored on serialization, the properties are the source of truth.
    Consult the OMERO documentation for the allowed fields and their format requirements.
    Caution: Mutable!"""

    def __init__(
        self,
        *,
        color: Optional[str] = None,
        window: Optional[OmeroWindow] = None,
        label: Optional[str] = None,
        active: Optional[bool] = None,
        inverted: Optional[bool] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ):
        object.__setattr__(self, "color", None if color is None else self._require_hex_color(color))
        if window is not None and not isinstance(window, OmeroWindow):
            raise TypeError(f"'window' must be an OmeroWindow, received: {window!r}")
        object.__setattr__(self, "window", window)
        if label is not None and not isinstance(label, str):
            raise TypeError(f"'label' must be a string, received: {label!r}")
        object.__setattr__(self, "label", label)
        for name, flag in (("active", active), ("inverted", inverted)):
            if flag is not None and not isinstance(flag, bool):
                raise TypeError(f"'{name}' must be a bool, received: {flag!r}")
            object.__setattr__(self, name, flag)
        object.__setattr__(self, "extra", copy.deepcopy(dict(extra or {})))

    def to_ome_zarr(self, version: str) -> Dict[str, Json]:
        """Raises ValueError if `color` or `window` is missing, or `window` is incomplete, but `version` requires
        them. Only 0.9.dev2 does not."""
        if version != "0.9.dev2":
            missing = [name for name in ("color", "window") if getattr(self, name) is None]
            if missing:
                raise ValueError(
                    f"OME-Zarr {version} requires OmeroChannel.{' and OmeroChannel.'.join(missing)}, "
                    "but not set. Only OME-Zarr 0.9.dev2 does not require them."
                )
        d: Dict[str, Json] = {k: copy.deepcopy(v) for k, v in self.extra.items() if k not in self._MODELLED_KEYS}
        for name in ("color", "label", "active", "inverted"):
            if getattr(self, name) is not None:
                d[name] = getattr(self, name)
        if self.window is not None:
            d["window"] = self.window.to_ome_zarr(version)
        return d

    @classmethod
    def from_ome_zarr(cls, channel_dict: Any) -> Optional["OmeroChannel"]:
        if not isinstance(channel_dict, Mapping):
            return None
        window = None
        if channel_dict.get("window") is not None:
            window = OmeroWindow.from_ome_zarr(channel_dict["window"])
            if window is None:
                return None
        extra = {k: v for k, v in channel_dict.items() if k not in cls._MODELLED_KEYS}
        try:
            return cls(
                color=channel_dict.get("color"),
                window=window,
                label=channel_dict.get("label"),
                active=channel_dict.get("active"),
                inverted=channel_dict.get("inverted"),
                extra=extra,
            )
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _require_hex_color(value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"'color' must be a 6-digit hex string, received: {value!r}")
        candidate = value[1:] if value.startswith("#") else value
        if not OmeroChannel._HEX_COLOR_RE.match(candidate):
            raise ValueError(
                f"'color' must be 6 hexadecimal digits (optionally prefixed with '#'), received: {value!r}"
            )
        return candidate.upper()


@dataclass(frozen=True, slots=True, init=False)
class Omero:
    """Display/rendering metadata from the OME-Zarr group-level 'omero' key.
    Not hashable because its mutable extra metadata participates in equality.
    """

    __hash__ = None  # type: ignore[assignment]
    channels: Tuple[OmeroChannel, ...]
    extra: Mapping[str, Any] = field(default_factory=dict)
    """Top-level keys other than 'channels' (e.g. 'id', 'name', 'rdefs'). If .extra['channels'] is defined,
    .channels overrides it on serialization.
    Consult the OMERO documentation for the allowed fields and their format requirements.
    Caution: Mutable!"""

    def __init__(self, channels: Iterable[OmeroChannel], extra: Optional[Mapping[str, Any]] = None):
        channels = tuple(channels)
        if not all(isinstance(c, OmeroChannel) for c in channels):
            raise TypeError("Omero.channels must contain only OmeroChannel instances.")
        if not channels:
            raise ValueError("Omero.channels must contain at least one OmeroChannel.")
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "extra", copy.deepcopy(dict(extra or {})))

    def to_ome_zarr(self, version: str) -> Dict[str, Json]:
        """Return the "omero" JSON.

        Raises ValueError if any channel lacks what `version` requires of it (see OmeroChannel)."""
        d: Dict[str, Json] = copy.deepcopy(dict(self.extra))
        channels: List[Json] = []
        for index, channel in enumerate(self.channels):
            try:
                channels.append(channel.to_ome_zarr(version))
            except ValueError as e:
                raise ValueError(f"Cannot write omero.channels[{index}]: {e}") from e
        d["channels"] = channels
        return d

    @classmethod
    def from_ome_zarr(cls, omero_dict: Any) -> Optional["Omero"]:
        if not isinstance(omero_dict, Mapping):
            return None
        raw_channels = omero_dict.get("channels")
        if not isinstance(raw_channels, list) or not raw_channels:
            logger.debug(f"Invalid or missing 'omero.channels'; ignoring omero metadata. Received: {omero_dict!r}")
            return None
        channels = []
        for raw_channel in raw_channels:
            channel = OmeroChannel.from_ome_zarr(raw_channel)
            if channel is None:
                logger.debug(f"Invalid entry in 'omero.channels'; ignoring omero metadata. Received: {raw_channel!r}")
                return None
            channels.append(channel)
        extra = {k: v for k, v in omero_dict.items() if k != "channels"}
        return cls(channels, extra=extra)


@dataclass(slots=True, init=False)
class LabelEntry:
    """Properties for one unique label value: its rgba display color, and further arbitrary metadata.

    Caution:
        Mutable!
    """

    _color: Optional[Tuple[int, int, int, int]] = field(default=None, init=False, repr=False)
    properties: Dict[str, Any] = field(default_factory=dict)

    def __init__(self, color: Optional[Sequence[int]] = None, properties: Optional[Mapping[str, Any]] = None):
        self.color = color
        self.properties = dict(properties or {})

    @property
    def color(self) -> Optional[Tuple[int, int, int, int]]:
        return self._color

    @color.setter
    def color(self, value: Optional[Sequence[int]]) -> None:
        if value is None:
            self._color = None
            return
        try:
            values = tuple(value)
        except TypeError:
            raise ValueError(f"Label color must be a sequence of four integers 0-255 (RGBA), received: {value!r}")
        if len(values) != 4 or not all(
            isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255 for v in values
        ):
            raise ValueError(f"Label color must be four integers between 0 and 255 (RGBA), received: {value!r}")
        self._color = (values[0], values[1], values[2], values[3])

    def __bool__(self) -> bool:
        return self.color is not None or bool(self.properties)

    def __repr__(self) -> str:
        return f"LabelEntry(color={self.color!r}, properties={self.properties!r})"


@dataclass(frozen=True, slots=True, init=False)
class ImageLabel:
    """Group-level 'image-label' metadata marking a multiscale as a label (segmentation) image.

    `labels` maps each unique label value to its properties. OME-Zarr up to 0.6 writes this as two
    separate lists ('colors', 'properties'); `labels` keeps one entry per label value instead.
    OME-Zarr 0.6 allows arbitrary keys in 'colors' entries alongside 'rgba'; these are merged into
    `label_entry.properties`, prefixed with "@color:". Writing a properties key with a "@color:" prefix emits it
    back into the 'colors' list.
    """

    _COLOR_PREFIX = "@color:"
    """Future-proofing: colors/properties are expected to be merged, with potentially no dedicated
    replacement for colors-keys besides 'rgba'. This workaround communicates the riskiness of using
    'colors' aside from rgba, and minimises risk of properties/colors key clashes, while round-tripping
    arbitrary metadata as-read."""

    source: Optional[str]
    """Path to the source image, relative to the label group. Usually '../../'."""
    labels: Dict[int, LabelEntry]
    """{label_pixel_value: LabelEntry}"""

    def __init__(
        self,
        source: Optional[str] = None,
        labels: Optional[Mapping[Any, LabelEntry]] = None,
    ):
        if source is not None and (not isinstance(source, str) or not source):
            raise ValueError(f"ImageLabel source must be a non-empty string path. Received: {source!r}")
        object.__setattr__(self, "source", source)

        resolved_labels: Dict[int, LabelEntry] = {}
        for key, entry in (labels or {}).items():
            if not isinstance(entry, LabelEntry):
                raise TypeError(f"Label entries must be LabelEntry objects, received: {entry!r}")
            resolved_labels[self._require_label_value(key)] = entry
        object.__setattr__(self, "labels", resolved_labels)

    def __bool__(self) -> bool:
        return self.source is not None or bool(self.labels)

    def to_ome_zarr(self, version: str) -> Dict[str, Json]:
        colors: List[Dict[str, Json]] = []
        properties: List[Dict[str, Json]] = []
        for label_value, entry in self.labels.items():
            color_entry: Dict[str, Json] = {"label-value": label_value}
            if entry.color is not None:
                color_entry["rgba"] = list(entry.color)
            property_entry: Dict[str, Json] = {"label-value": label_value}
            for key, value in entry.properties.items():
                if key.startswith(self._COLOR_PREFIX):
                    color_entry[key[len(self._COLOR_PREFIX) :]] = value
                else:
                    property_entry[key] = value
            if len(color_entry) > 1:
                colors.append(color_entry)
            if len(property_entry) > 1 or len(color_entry) == 1:
                properties.append(property_entry)

        d: Dict[str, Json] = {}
        if colors:
            d["colors"] = colors
        if properties:
            d["properties"] = properties
        if self.source is not None:
            d["source"] = {"image": self.source}
        if version in ("0.4", "0.5"):
            d["version"] = version
        return d

    @classmethod
    def from_ome_zarr(cls, image_label_dict: Any) -> Optional["ImageLabel"]:
        if not isinstance(image_label_dict, Mapping):
            return None

        labels: Dict[int, LabelEntry] = {}

        def list_or_empty(v: Any) -> list:
            return v if isinstance(v, list) else []

        def entry_for(label_value: int) -> LabelEntry:
            return labels.setdefault(label_value, LabelEntry())

        for entry_dict in list_or_empty(image_label_dict.get("colors")):
            if not isinstance(entry_dict, Mapping) or "label-value" not in entry_dict:
                continue
            try:
                label_value = cls._require_label_value(entry_dict["label-value"])
            except ValueError:
                continue

            existing = labels.get(label_value)
            entry = existing if existing is not None else LabelEntry()
            rgba_invalid = False
            for key, value in entry_dict.items():
                if key == "label-value":
                    continue
                if key == "rgba":
                    try:
                        entry.color = value
                    except ValueError:
                        rgba_invalid = True
                        logger.debug(f"Invalid image-label color for label {label_value}, ignoring: {value!r}")
                else:
                    entry.properties[f"{cls._COLOR_PREFIX}{key}"] = value
            if existing is None and rgba_invalid and not entry:
                continue  # The invalid color was all this entry had to say about the label
            labels[label_value] = entry

        for entry_dict in list_or_empty(image_label_dict.get("properties")):
            if not isinstance(entry_dict, Mapping) or "label-value" not in entry_dict:
                continue
            try:
                label_value = cls._require_label_value(entry_dict["label-value"])
            except ValueError:
                continue
            entry_for(label_value).properties.update({k: v for k, v in entry_dict.items() if k != "label-value"})

        source = None
        raw_source = image_label_dict.get("source")
        if isinstance(raw_source, Mapping):
            image_path = raw_source.get("image")
            if isinstance(image_path, str) and image_path:
                source = image_path

        return cls(source=source, labels=labels)

    @staticmethod
    def _require_label_value(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"Label values must be numbers, received: {value!r}")
        if isinstance(value, numbers.Integral):
            return int(value)
        as_float = float(value)
        if not as_float.is_integer():
            raise ValueError(f"Label values must be integral, received: {value!r}")
        return int(as_float)


def make_all_singleton_shapes(ndim_or_spec: Union[int, OME_ZARR_MULTISCALE]) -> GetShapeFunction:
    """Return a shape source that makes constructing a Multiscale from OME-Zarr metadata skip accessing data arrays,
    avoiding potentially dozens of requests.

    Use it as the `shape_source`:

    - `Multiscale.from_ome_zarr(ome_ms_dict, shape_source=make_all_singleton_shapes(3))`
    - `Multiscale.from_ome_zarr(ome_ms_dict, shape_source=make_all_singleton_shapes(ome_ms_dict))`
    """
    if isinstance(ndim_or_spec, int):
        return lambda _: (1,) * ndim_or_spec
    else:
        ndim = len(ndim_or_spec.get("axes", [])) or 5  # OME-Zarr 0.1 and 0.2 without axes
        return lambda _: (1,) * ndim


def normalize_shape_source_to_callable(shape_source: ShapeSource, ndim: int) -> GetShapeFunction:
    """`ndim` is the number of axes of the image's intrinsic coordinate system, which determines the number of
    dimensions of its arrays. (Guessing it from the metadata is unreliable now that images can have any number of axes.)
    """
    if isinstance(shape_source, (str, bytes)):
        if shape_source == "singletons":
            return make_all_singleton_shapes(ndim)
        raise TypeError(  # type: ignore[unreachable-code]  # actually reachable with other strings
            f"Cannot obtain array shape from plain path. Received: {shape_source!r}."
            "Provide the object you will use to read zarr data, e.g. from "
            "zarr.open_group or ts.open({...}).result(), "
            "or a custom `GetShapeFunction(relative_path_str) -> shape_tuple(int)`."
        )
    if callable(shape_source):
        return lambda path: _normalize_shape_value_to_tuple(shape_source(path))
    # Let Mapping pass: zarr 2.* group is Mapping. If a subgroup is at "shape", it has `group.shape` (matches ZarrArray)
    if isinstance(shape_source, ZarrArray) and not isinstance(shape_source, Mapping):
        raise TypeError(f"Expected a zarr group for shape_source. Pass {{path: array}}. Received {shape_source!r}")
    return lambda path: _normalize_shape_value_to_tuple(shape_source[path])


def _normalize_shape_value_to_tuple(value: Union[ShapeValue, ZarrGroup]) -> Tuple[int, ...]:
    raw_shape: Any = getattr(value, "shape", value)
    if raw_shape is value and hasattr(value, "attrs"):
        # ValueError not TypeError: Most likely borked path metadata, not caller error
        raise ValueError(f"Expected a Zarr array at the dataset path. Found a group: {value!r}")
    if isinstance(raw_shape, Mapping):
        raw_shape = raw_shape.values()
    try:
        return tuple(int(size) for size in raw_shape)
    except (TypeError, ValueError):
        raise TypeError(f"Expected shape or array-like with .shape. Received: {value!r}")


def _as_transform_list(ome_transformations: Optional[OME_ZARR_TRANSFORMS]) -> List[OME_ZARR_TRANSFORM]:
    if not ome_transformations:
        return []
    if isinstance(ome_transformations, dict):
        return [ome_transformations]
    if isinstance(ome_transformations, list):
        return ome_transformations
    return []


@dataclass(frozen=True, slots=True, repr=False)
class MultiscaleTransforms(TransformSequence):
    def inverted(self) -> "InvertedMultiscaleTransforms":
        sup = super(MultiscaleTransforms, self).inverted()
        return InvertedMultiscaleTransforms(transforms=sup.transforms).bound(source=self.target, target=self.source)

    def to_signature(self, rename: Mapping["NodeRef", str]) -> "TransformSignature":
        """For structural comparisons, this should be treated like a regular TransformSequence."""
        return TransformSequence(self.transforms).to_signature(rename)

    def __post_init__(self):
        if len(self.transforms) not in (1, 2):
            raise ValueError("MultiscaleTransforms requires one or two transforms.")
        if not isinstance(self.transforms[0], ScaleTransform):
            raise TypeError("First transform must be a ScaleTransform.")
        if len(self.transforms) == 2 and not isinstance(self.transforms[1], TranslationTransform):
            raise TypeError("Second transform must be a TranslationTransform.")

        TransformSequence.__post_init__(self)

    def to_legacy_ome_zarr(self) -> List[Dict[str, Json]]:
        """TransformSequence.to_ome_zarr is for 0.6 and upwards; this handles legacy 0.4/0.5."""
        version = "0.5"  # Same format for 0.4 and 0.5, so doesn't matter which
        return [t.to_ome_zarr(version) for t in self.transforms]

    @property
    def scale_transform(self) -> ScaleTransform:
        scale = self.transforms[0]
        assert isinstance(scale, ScaleTransform), f"Dev error: Expected scale, got {scale!r}"
        return scale

    @property
    def translation_transform(self) -> Optional[TranslationTransform]:
        if len(self.transforms) != 2:
            return None
        translation = self.transforms[1]
        assert isinstance(translation, TranslationTransform), f"Dev error: Expected translation, got {translation!r}"
        return translation

    @classmethod
    def from_list(cls, ome_transformations: Optional[OME_ZARR_TRANSFORMS]) -> Optional["MultiscaleTransforms"]:
        """Possibilities for ome_transformations:

        - 0.6 multiscale[datasets][n][coordinateTransformations]:
            - List of one ScaleTransform
            - List of one IdentityTransform
            - List of one TransformSequence containing one ScaleTransform and one TranslationTransform
        - OME-Zarr v0.4 and 0.5:
            - multiscale[coordinateTransformations]:
                - absent or empty
                - List of one ScaleTransform
                - List of one ScaleTransform and one TranslationTransform
            - multiscale[datasets][][coordinateTransformations]:
                - List of one ScaleTransform
                - List of one ScaleTransform and one TranslationTransform
        """
        ome_transformations = _as_transform_list(ome_transformations)
        if not ome_transformations:
            return None
        scale: Optional[ScaleTransform] = None
        translation: Optional[TranslationTransform] = None
        for t_dict in ome_transformations:
            # Best effort: Find first valid combination,
            # and accept even a valid translation without valid scale,
            # but reject path-backed scale/translation (because nobody uses it in practice).
            # If it ever becomes necessary, we'd need an `array_source` param.
            try:
                t = Transform.from_ome_zarr(t_dict)
            except ValueError:
                continue
            if isinstance(t, TransformSequence):
                if len(t) == 1 and isinstance(t[0], ScaleTransform) and t[0].scale:
                    scale = t[0]
                    continue
                if len(t) == 2 and isinstance(t[0], ScaleTransform) and isinstance(t[1], TranslationTransform):
                    scale = t[0] if t[0].scale else None
                    translation = t[1] if t[1].translation else None
                    break
            if isinstance(t, ScaleTransform) and scale is None:
                scale = t if t.scale else None
                continue
            if isinstance(t, TranslationTransform) and translation is None:
                translation = t if t.translation else None
                if scale:
                    break
                continue
        if scale is None and translation is None:
            return None
        elif scale is None:
            assert isinstance(translation, TranslationTransform), "should've made sure by now"
            ndim = translation._ndim_by_payload()
            assert ndim.source is not None, "should've made sure translation values actually exist"
            scale = ScaleTransform(scale=tuple(1.0 for _ in range(ndim.source)))
        return cls(transforms=(scale,) if translation is None else (scale, translation))

    @classmethod
    def from_transforms(cls, transforms: Tuple["Transform", ...]) -> "MultiscaleTransforms":
        if len(transforms) == 1:
            t = transforms[0]
            if isinstance(t, MultiscaleTransforms):
                return t
            if isinstance(t, InvertedMultiscaleTransforms):
                return t.inverted()
            if isinstance(t, ScaleTransform):
                return MultiscaleTransforms((t,)).bound(source=t.source, target=t.target)
            if isinstance(t, TranslationTransform):
                identity_scale = ScaleTransform((1.0,) * len(t.translation))
                return MultiscaleTransforms((identity_scale, t)).bound(source=t.source, target=t.target)
            if isinstance(t, TransformSequence):
                try:
                    return cls.from_transforms(t.transforms).bound(source=t.source, target=t.target)
                except ValueError:
                    raise ValueError(f"Cannot represent as (scale[, translation]): {transforms}") from None
        if (
            len(transforms) == 2
            and isinstance(transforms[0], ScaleTransform)
            and isinstance(transforms[1], TranslationTransform)
        ):
            return MultiscaleTransforms(tuple(transforms))
        if (
            len(transforms) == 2
            and isinstance(transforms[1], ScaleTransform)
            and isinstance(transforms[0], TranslationTransform)
        ):
            return InvertedMultiscaleTransforms(tuple(transforms)).inverted()
        raise ValueError(f"Cannot represent as (scale[, translation]): {transforms}")

    def composed_with(self, earlier: "Transform") -> Optional["MultiscaleTransforms"]:
        if not isinstance(earlier, MultiscaleTransforms):
            return None
        if not self._endpoints_can_chain_after(earlier):
            return None
        # Could go via super().canonicalized() to skip the algebra, but then we would lose the information
        # whether self or earlier had an explicitly recorded identity translation.
        scale_product = self.scale_transform.composed_with(earlier.scale_transform)
        assert isinstance(scale_product, ScaleTransform), "scales can always compose"
        earlier_translation_rescaled = None
        if earlier.translation_transform is not None and not is_identity_scale(
            self.scale_transform.scale, tolerance=IDENTITY_TOLERANCE
        ):
            earlier_translation_rescaled = TranslationTransform(
                tuple(t * s for t, s in zip(earlier.translation_transform.translation, self.scale_transform.scale))
            )
        later_translation_rescaled = None
        if self.translation_transform is not None and not is_identity_scale(
            earlier.scale_transform.scale, tolerance=IDENTITY_TOLERANCE
        ):
            later_translation_rescaled = TranslationTransform(
                tuple(t * s for t, s in zip(self.translation_transform.translation, earlier.scale_transform.scale))
            )
        if earlier_translation_rescaled is not None and later_translation_rescaled is not None:
            translation_sum = later_translation_rescaled.composed_with(earlier_translation_rescaled)
            assert isinstance(translation_sum, TranslationTransform), "translations can always compose"
            transforms = (scale_product, translation_sum)
        elif earlier_translation_rescaled is not None:
            transforms = (scale_product, earlier_translation_rescaled)
        elif later_translation_rescaled is not None:
            transforms = (scale_product, later_translation_rescaled)
        else:
            transforms = (scale_product,)
        return replace(self, transforms=transforms).bound(
            source=self._composed_source(earlier), target=self._composed_target(earlier)
        )

    def simplified(self) -> "MultiscaleTransforms":
        return self  # Avoid dropping explicitly recorded global identity by simplification


class InvertedMultiscaleTransforms(TransformSequence):
    """Alias purely to roundtrip inversion while maintaining a recognizable legacy marker class."""

    def inverted(self) -> "MultiscaleTransforms":
        sup = super(InvertedMultiscaleTransforms, self).inverted()
        return MultiscaleTransforms(transforms=sup.transforms).bound(source=self.target, target=self.source)

    def to_signature(self, rename: Mapping["NodeRef", str]) -> "TransformSignature":
        """For structural comparisons, this should be treated like a regular TransformSequence."""
        return TransformSequence(self.transforms).to_signature(rename)

    def composed_with(self, earlier: "Transform") -> Optional["InvertedMultiscaleTransforms"]:
        return None  # Avoid folding into other TransformSequences

    def simplified(self) -> "InvertedMultiscaleTransforms":
        return self  # Avoid dropping explicitly recorded global identity by simplification


def require_no_axis_orientation(raw: Mapping[str, Any]) -> None:
    """Raise if any axis in a multiscale or scene has an `orientation` (introduced in OME-Zarr 0.9.dev2).
    This is temporary: It waits for support of anatomical orientation.

    clearscale does not model orientations yet. Ignoring them would silently drop them when the metadata is written
    again, and a lost left-right orientation is worse than a metadata object that cannot be read."""
    systems = raw.get("coordinateSystems")
    for system in [raw, *(systems if isinstance(systems, list) else ())]:
        axes = system.get("axes") if isinstance(system, Mapping) else None
        if isinstance(axes, list) and any(isinstance(axis, Mapping) and "orientation" in axis for axis in axes):
            raise ValueError("Reading axes with an anatomical orientation is not supported yet.")


def require_dataset_paths(raw: Mapping[str, Any]):
    """Light top-level checks. coordinateTransformations are validated later."""
    version = raw.get("version")
    if version and version not in SUPPORTED_VERSIONS_READ:
        logger.debug(f"Attempting to parse unknown OME-Zarr version '{version}'. This might break...")

    if "datasets" not in raw or not raw["datasets"] or not isinstance(raw["datasets"], list):
        raise ValueError(f"Invalid OME-Zarr metadata: no datasets in: {raw!r}")

    seen_paths = set()
    for ds in raw["datasets"]:
        if not isinstance(ds, Mapping) or "path" not in ds or not ds["path"] or not isinstance(ds["path"], str):
            raise ValueError(f"Invalid OME-Zarr metadata: dataset missing path {ds!r} in: {raw!r}")
        if ds["path"] in seen_paths:
            raise ValueError(f"Invalid OME-Zarr metadata: multiple datasets reference path {ds['path']} in: {raw!r}")
        seen_paths.add(ds["path"])

    if version not in ("0.1", "0.2", "0.3") and any(
        (
            "coordinateTransformations" not in d
            or not d["coordinateTransformations"]
            or not isinstance(d["coordinateTransformations"], list)
        )
        for d in raw["datasets"]
    ):
        logger.debug(
            f"Invalid OME-Zarr metadata: dataset(s) with no transformations. "
            f"Will infer pixel size as relative scaling factors. Received: {raw}"
        )


def _output_system_name_from_datasets(multiscale: OME_ZARR_MULTISCALE) -> Optional[str]:
    transforms = _as_transform_list(multiscale["datasets"][0].get("coordinateTransformations"))
    if not transforms or not isinstance(transforms[0], Mapping):
        return None

    ref = transforms[0].get("output")
    if isinstance(ref, str):
        return ref or None
    if isinstance(ref, dict):
        return ref.get("name")
    return None


def extract_multiscale_graph(
    multiscale: OME_ZARR_MULTISCALE,
) -> Tuple[TransformGraph, NodeRef[CoordinateSystem]]:
    intrinsic_system_name: Optional[str] = None
    try:
        intrinsic_system_name = _output_system_name_from_datasets(multiscale)
        if not intrinsic_system_name:
            raise ValueError(f"Invalid OME-Zarr multiscale metadata (or version older than 0.6): {multiscale!r}")
        graph = TransformGraph.from_ome_zarr(
            multiscale.get("coordinateTransformations"), multiscale.get("coordinateSystems")
        )
        potential_intrinsics = [ref for ref in graph.all_system_refs if ref.name == intrinsic_system_name]
        if len(potential_intrinsics) != 1:
            raise ValueError(
                "Invalid OME-Zarr multiscale metadata: Expected exactly one coordinate system named "
                f"{intrinsic_system_name!r}. Received: {multiscale}"
            )
        intrinsic_system_ref = potential_intrinsics[0]
        return graph, intrinsic_system_ref
    except ValueError as e:
        try:
            # Best effort: Is there any coordinate system we can use at all?
            name_matches = [
                sys_d for sys_d in multiscale["coordinateSystems"] if sys_d["name"] == intrinsic_system_name
            ]
            if name_matches:
                intrinsic_sys = CoordinateSystem.from_ome_zarr(name_matches[0])
                intrinsic_system_name = name_matches[0]["name"]
            elif multiscale["coordinateSystems"]:
                intrinsic_sys = CoordinateSystem.from_ome_zarr(multiscale["coordinateSystems"][0])
                intrinsic_system_name = multiscale["coordinateSystems"][0]["name"]
            else:
                raise ValueError()
        except (KeyError, ValueError, TypeError):
            raise e
        logger.debug(
            "Invalid coordinateTransformations and/or coordinateSystems metadata. Proceeding without. "
            f"Error: {str(e)}"
            f"Received: {multiscale}"
        )
        if not intrinsic_system_name:
            raise e
        intrinsic_system_ref = intrinsic_sys._as_ref(intrinsic_system_name)
        graph = TransformGraph.single_isolated_system(intrinsic_system_ref)
        return graph, intrinsic_system_ref


def global_t_scale_if_matches_legacy_convention(
    multiscale: OME_ZARR_MULTISCALE,
    global_transforms: MultiscaleTransforms,
    axes: Tuple[AxisKey, ...],
) -> Optional[float]:
    """Special case / ambiguity: OME-Zarr 0.4 and 0.5 define the dataset scale as the pixel size, but the spec's own
    primary example shows the pixel size along the time-axis only recorded in the global_transforms (multiscale-scale).

    nifti-zarr formalises this as a standard (https://github.com/neuroscales/nifti-zarr#24-nifti-header).
    Their own xyztc voxel size becomes [1,1,z,y,x] in dataset-scale, and [t,c,1,1,1] in multiscale-scale:

    ```
    nifti.zattrs["VoxelSize"][:3]  ==  zattrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"][2:5][::-1]
    nifti.zattrs["VoxelSize"][3]   ==  zattrs["multiscales"][0]["coordinateTransformations"][0]["scale"][0]
    nifti.zattrs["VoxelSize"][4]   ==  zattrs["multiscales"][0]["coordinateTransformations"][0]["scale"][1]
    ```

    At the same time, we have the opposite use, following the language of the spec rather than its example, at HHMI
    (https://github.com/AI-HHMI/miao/issues/25). Here, the dataset-scale is the voxel size, and the multiscale-scale
    is an instrument-specific magnification.
    This manifests as [z1, y1, x1] in dataset-scale and [z2, y2, x2] in multiscale-scale.

    -- So what do we make of it?
    Look strictly for the pattern "scale[t] is 1.0 in all datasets, and not 1.0 on global level".
    If this matches, interpret the *output* of the global transforms as the multiscale's intrinsic system.

    Returns:
        None if the metadata does not conform to the global-t-scale convention, otherwise the scale.
    """
    if "t" not in axes:
        return None
    t_index = axes.index("t")
    identity_values = (PixelSize._default(), 0)
    global_scale = global_transforms.scale_transform.scale
    global_scale_non_t = global_scale[:t_index] + global_scale[t_index + 1 :]
    if global_scale[t_index] in identity_values:
        # Violates convention rule 1: global/multiscale-scale[t] must be non-identity.
        # This means the convention can't express if t is exactly 1.0 units per pixel.
        # Doesn't matter: if that's the case, the metadata look the same with and without the convention anyway.
        return None
    if any(v not in identity_values for v in global_scale_non_t):
        # Violates convention rule 2: global/multiscale-scale must be *only* t, otherwise identity
        return None
    for ds in multiscale["datasets"]:
        try:
            pixel_size_values = ds["coordinateTransformations"][0]["scale"]
            if pixel_size_values[t_index] not in identity_values:
                # Violates convention rule 3: all dataset-scale must be identity for t
                return None
        except (KeyError, TypeError, ValueError):
            return None
    return global_scale[t_index]


def multiscale_graph_from_legacy(
    multiscale: OME_ZARR_MULTISCALE, *, name: str
) -> Tuple[TransformGraph, NodeRef[CoordinateSystem], Optional[Tuple[float, Optional[TranslationTransform]]]]:
    """Convert legacy metadata into modern coordinate graph interpretation.

    Returns:
        Graph, intrinsic ref, and None or a tuple of (pixel_size[t], global_transforms_to_fold).
        The third return tuple are the contents of multiscale[coordinateTransformations] if the entire multiscale
        conformed to a legacy convention where t-scale is written on multiscale level, which implies that the intrinsic
        coordinate system is the output of the global transforms rather than its input as the spec requires.
    """
    multiscale_tf_list = multiscale.get("coordinateTransformations")
    try:
        global_transforms = MultiscaleTransforms.from_list(multiscale_tf_list)
    except ValueError:
        global_transforms = None
    if multiscale_tf_list and global_transforms is None:
        logger.debug(f"Pixel size metadata at multiscale-level was invalid. Received: {multiscale_tf_list!r}")

    intrinsic_system = CoordinateSystem.from_ome_zarr(multiscale)
    intrinsic_system_ref = intrinsic_system._as_ref(name)
    graph = TransformGraph.single_isolated_system(intrinsic_system_ref)
    if global_transforms is not None:
        global_t_scale = global_t_scale_if_matches_legacy_convention(
            multiscale, global_transforms, intrinsic_system.axes
        )
        if global_t_scale:
            # Using the global transforms for pixel_size[t] as the convention does,
            # implies that the output of the global transforms *is* the intrinsic system
            # -> compose into dataset transforms (Scale props)
            # -> exclude from graph (the global transforms do not refer to some external coordinate system in this case)
            assert (
                sum(v == global_t_scale for v in global_transforms.scale_transform.scale) == 1
            ), f"dev error: {global_transforms.scale_transform.scale} doesn't actually use global-t convention"
            return graph, intrinsic_system_ref, (global_t_scale, global_transforms.translation_transform)
        own_axes = intrinsic_system.axes
        # Legacy global transforms are only scale and translation, so the external system's axes are the same as ours
        synthetic_external = CoordinateSystem(intrinsic_system)._as_ref(SYNTHETIC_EXTERNAL_NAME)
        try:
            bound_transform = global_transforms.bound(source=intrinsic_system_ref, target=synthetic_external)
            assert isinstance(bound_transform, MultiscaleTransforms), "should not change type"
            graph = TransformGraph([bound_transform])
        except ValueError:
            # E.g. mismatching number of axes between transforms and coordinate system
            logger.debug(f"Invalid OME-Zarr metadata: Ignoring multiscale transforms: {multiscale_tf_list!r}.")
    return graph, intrinsic_system_ref, None


def scale_meta_from_dataset_transforms(
    axis_keys: Sequence[AxisKey],
    global_scale_meta: Optional[Tuple[float, Optional[TranslationTransform]]],
    relative_scale_pixel_size: PixelSize,
    transformations: Optional[OME_ZARR_TRANSFORMS],
) -> Tuple[PixelSize, Optional[Translation], Optional[Tuple[AxisKey, ...]]]:
    """Extract pixel size and translation according to this dataset's `coordinateTransformations`.

    Returns:
        The scale's:

        - pixel size (defaulting to 1.0 or relative factor if invalid meta)
        - translation (defaulting to None if invalid meta)
        - a tuple of axis keys where the `scale` transform was 0.0 (normally None, purely for metadata round-trip)
    """
    if transformations is None:
        # Fine: OME-Zarr up to v0.3 didn't have coordinateTransformations
        return relative_scale_pixel_size, None, None

    try:
        dataset_transforms = MultiscaleTransforms.from_list(transformations)
    except ValueError:
        logger.debug(
            f"Invalid OME-Zarr metadata: dataset scale and translation transform do not match each other. "
            "Continuing with relative scale factor as pixel size. Received: "
            f"{transformations!r}"
        )
        return relative_scale_pixel_size, None, None

    if dataset_transforms is None:
        # Meta existed and was valid but e.g. empty
        logger.debug(
            f'Invalid OME-Zarr metadata: expected at least a "scale" transform, but found none. '
            "Continuing with relative scale factor as pixel size. Received: "
            f"{transformations!r}"
        )
        return relative_scale_pixel_size, None, None

    if len(axis_keys) != len(dataset_transforms.scale_transform.scale):
        logger.debug(
            f"Invalid OME-Zarr metadata: dataset reports {len(dataset_transforms.scale_transform.scale)} "
            f"pixel size values, mismatching its axes {list(axis_keys)}. "
            "Continuing with relative scale factor as pixel size. Received: "
            f"{dataset_transforms.scale_transform.scale!r}"
        )
        return relative_scale_pixel_size, None, None

    if any(v < 0.0 for v in dataset_transforms.scale_transform.scale):
        logger.debug(
            f"Invalid OME-Zarr metadata: dataset has negative pixel size values. "
            "Continuing with relative scale factor as pixel size. Received: "
            f"{dataset_transforms.scale_transform.scale!r}"
        )
        return relative_scale_pixel_size, None, None

    pixel_size_values = list(dataset_transforms.scale_transform.scale)
    scale_translation = (
        dataset_transforms.translation_transform.to_translation(axis_keys)
        if dataset_transforms.translation_transform
        else None
    )
    if global_scale_meta is not None:
        # Special case for the "t pixel size stored in global transforms" convention.
        # global_t_scale is the pixel size along t in this case.
        # global_tfs_to_compose has an identity scale and maybe some translation in this case.
        global_t_scale, global_translation_transform = global_scale_meta
        assert "t" in axis_keys, "dev error: multiscale_graph_from_legacy misidentified global_t_scale convention"
        pixel_size_values[list(axis_keys).index("t")] = global_t_scale
        if scale_translation is not None:
            scale_translation *= Factor(t=global_t_scale)
        if global_translation_transform is not None:
            if scale_translation is None:
                scale_translation = Translation.identity(axis_keys)
            scale_translation += global_translation_transform.to_translation(axis_keys)

    scale_pixel_size = scale_to_pixel_size_with_normalized_zeros(pixel_size_values, axis_keys)
    zeros = tuple(axis for axis, value in zip(axis_keys, pixel_size_values) if value == 0)
    return scale_pixel_size, scale_translation, zeros


def scale_to_pixel_size_with_normalized_zeros(scale: Sequence[float], axes: Sequence[AxisKey]) -> PixelSize:
    assert len(scale) == len(axes), "should make sure before calling"
    normalized_scale = (PixelSize._default() if value == 0 else value for value in scale)
    return PixelSize(zip(axes, normalized_scale))


def pixel_size_to_scale_with_reintroduced_zeros(
    pixel_size: PixelSize, serialized_zero_scale_axes: Iterable[AxisKey] = ()
) -> ScaleTransform:
    zero_axes = set(serialized_zero_scale_axes)
    scale = tuple(0.0 if axis in zero_axes else pixel_size[axis] for axis in pixel_size)
    return ScaleTransform(scale=scale)


def require_distinct_axis_names(axes: OmeZarrAxes, *, system_name: Optional[CoordinateSystemName] = None) -> None:
    """Raise if two axes would be written under the same name. Every OME-Zarr version requires distinct axis names
    within a coordinate system, so this holds for every Multiscale, whichever version it is later written in.
    `system_name` is None for the Multiscale's own (intrinsic) system."""
    where = "this Multiscale" if system_name is None else f"coordinate system {system_name !r}"
    axis_key_by_axis_name: Dict[str, List[AxisKey]] = {}
    for key in axes.keys():
        axis_key_by_axis_name.setdefault(str(key), []).append(key)
    clashes = {name: same for name, same in axis_key_by_axis_name.items() if len(same) > 1}
    if clashes:  # Possible with non-str axis keys, whose str() is what gets written as the axis name
        details = "; ".join(f"{name!r} for {same!r}" for name, same in clashes.items())
        raise ValueError(f"Axis names must be unique, but {where} has axis keys with the same str(): {details}.")


def require_axis_layout_of_0_4_to_0_6(axes: OmeZarrAxes, *, system_name: Optional[CoordinateSystemName] = None) -> None:
    """Raise if `axes` can't be the axes of a coordinate system in OME-Zarr 0.4, 0.5 or 0.6 multiscale metadata:
    Between 2 and 5 axes of which 2 or 3 are of type "space", with time and channel axes first.
    `system_name` is None for the Multiscale's own (intrinsic) system.

    OME-Zarr 0.9.dev2 dropped all of these restrictions, so this is only checked when writing those versions: Existing
    data does not always follow them, and we would rather read it than refuse it for being unwritable in old versions.
    """
    where = "this Multiscale" if system_name is None else f"coordinate system {system_name !r}"
    keys = list(axes.keys())
    if not MIN_NDIM <= len(keys) <= MAX_NDIM:
        problem = f"Multiscales require {MIN_NDIM} to {MAX_NDIM} axes, but {where} has {len(keys)}: {keys}."
        if system_name is None:
            problem += (
                f" If your data are genuinely {len(keys)}D, you can only write them in OME-Zarr 0.9.dev2. "
                "Otherwise, maybe use Scale.with_axes to rearrange to a valid number of dimensions?"
            )
        raise ValueError(problem)
    space = [a for a, ax in axes.items() if ax.type == "space"]
    if not MIN_SPACE_AXES <= len(space) <= MAX_SPACE_AXES:
        untyped = [a for a, ax in axes.items() if not ax.type]
        problem = (
            f"Multiscales require {MIN_SPACE_AXES} or {MAX_SPACE_AXES} axes with ome_zarr_axes[].type=='space', "
            f"but {where} has {len(space)} (axes: {keys}, space axes: {space})."
        )
        if len(space) < MIN_SPACE_AXES and untyped:
            problem += f" Axes without a type: {untyped}. Specify e.g. `Scale(..., ome_zarr_axes='infer')`?"
        raise ValueError(problem)
    type_order_ranks: Dict[Optional[str], int] = {"time": 0, "channel": 1}
    ranks = [type_order_ranks.get(ax.type, len(type_order_ranks)) for ax in axes.values()]
    if ranks != sorted(ranks):
        raise ValueError(
            f"Multiscales require axes of type time, then channel, before all others, but {where} has axes "
            f"ordered: {dict((a, ax.type) for a, ax in axes.items())}."
        )


def require_valid_scale_keys(scale_keys: Iterable[str]) -> None:
    for scale_key in scale_keys:
        if not _is_valid_relative_path(str(scale_key)):
            raise ValueError(
                f"Scale key '{scale_key}' is not a valid relative path. Scale keys are the paths of the data arrays "
                "inside the zarr group: One or more segments of letters, digits, '.', '_' or '-', separated by '/' "
                "(and no traversal segments like './' or '../')."
            )


def _is_valid_relative_path(path: str) -> bool:
    if not OME_ZARR_PATH_RE.fullmatch(path):
        return False
    return all(seg not in {".", ".."} for seg in path.split("/"))


def build_dataset_dict(
    version,
    key,
    dataset_scale: PixelSize,
    dataset_translation: Translation,
    intrinsic_ref: Optional[NodeRef[CoordinateSystem]] = None,
    serialized_zero_scale_axes: Iterable[AxisKey] = (),
) -> Dict[str, Json]:
    scale = pixel_size_to_scale_with_reintroduced_zeros(dataset_scale, serialized_zero_scale_axes)
    components: Tuple[Transform, ...] = (scale,)
    if not dataset_translation.is_identity():
        translation = TranslationTransform.from_translation(dataset_translation)
        components = (scale, translation)
    if version in PRE_TRANSFORMS_VERSIONS:
        dataset_transforms = [t.to_ome_zarr(version) for t in components]
    else:
        dataset_path = _UnresolvedRef(name=None, path=str(key))
        # The "single transform inside a list" requirement of 0.6 actually makes this more awkward
        single_t = TransformSequence(components) if len(components) > 1 else components[0]
        single_dict = single_t.bound(source=dataset_path, target=intrinsic_ref).to_ome_zarr(version)
        dataset_transforms = [single_dict]
    dataset_dict: Dict[str, Json] = {"path": str(key), "coordinateTransformations": dataset_transforms}
    return dataset_dict
