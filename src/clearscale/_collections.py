from collections.abc import Mapping as ABCMapping
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Union
import copy
import logging

from clearscale._multiscale import Multiscale
from clearscale._scene import Scene
from clearscale._services.display import list_truncated
from clearscale._services.ome_zarr import (
    SUPPORTED_VERSIONS_WRITE,
    ImageLabel,
    Omero,
    InvalidObject,
)
from clearscale.types import MutableZarrGroup, ZarrGroup, ShapeSource, Json

logger = logging.getLogger(__name__)

_OME_ZARR_ATTRS_KEYS = ("ome", "multiscales", "omero", "image-label", "labels")
"""The top-level attrs keys that `OmeZarrGroup.to_attrs` can produce, in any version."""


class GroupKind(str, Enum):
    """The "kind" of OME-Zarr group. Any .kind (except None) may contain .invalid_objects in addition to the valid objects associated with its .kind."""

    MULTISCALE = "multiscale"
    """Exactly one valid Multiscale"""
    SCENE = "scene"
    """Exactly one valid Scene and zero or more children. Children are multiscales"""
    PLATE = "plate"
    """One or more children. Children are wells"""
    WELL = "well"
    """One or more children. Children are multiscales"""
    LABELS = "labels"
    """One or more children. Children are (label) multiscales"""
    BF2RAW = "bioformats2raw"
    """Indicates the "bioformats2raw.layout" marker is present. You should try `OmeZarrGroup.from_group(bf2raw_group["OME"])`, 
    which *might* exist, and if it exists, it *might* resolve to GroupKind.BF2RAW_OME and tell you which children exist.
    If it does exist, it will report the child paths relative to itself, i.e.  "../ms_0", "../ms_1", etc.
    You will need to strip the leading "../" to use with the parent `bf2raw_group` for example like 
    `bf2raw_group[ bf2raw_ome_group.children[0].path[3:] ]`.
    If it does not exist, or it does not specify children, this means there are an unknown number of multiscale children 
    at sequential number paths like `bf2raw_group["0"]`, `bf2raw_group["1"]`, `bf2raw_group["2"]`, etc."""
    BF2RAW_OME = "bioformats2raw-OME"
    """The "OME" sub-group under a BF2RAW parent group. One or more children. Children are multiscales.
    Child paths are relative to this group, i.e.  "../ms_0", "../ms_1", etc.
    You will need to strip the leading "../" to get paths relative to the BF2RAW-kind parent group."""
    COLLECTION = "collection"
    """Generic OME-Zarr container. Contains some combination of the other kinds (some mix of multiscales, scenes and/or children).

    No current OME-Zarr version defines such generic collections, so none of them can be written (see [to_attrs][clearscale.OmeZarrGroup.to_attrs]).
    """
    INVALID = "invalid"
    """The group's metadata defines multiscales and/or a scene, but all of them are invalid or unsupported (see `OmeZarrGroup.invalid_objects`
    for the reasons), and there is nothing else (valid) in it.
    Different from `kind=None`: None means there is no OME-Zarr metadata in the group at all."""


@dataclass(frozen=True, slots=True)
class ChildRef:
    child_type: Literal["label_multiscale", "well", "multiscale"]
    path: str
    """Path to the child, relative to the group whose metadata refers to it."""

    def __post_init__(self):
        assert self.child_type in ("label_multiscale", "well", "multiscale")
        if not isinstance(self.path, str) or not self.path:
            raise ValueError(f"Path must be a non-empty string: {self.path!r}")


def _children_from_attrs(attrs: Mapping[str, Any]) -> Tuple[Tuple[ChildRef, ...], Optional[str]]:
    children: List[ChildRef] = []
    version: Optional[str] = None

    labels = attrs.get("labels")
    if isinstance(labels, list) and any(labels):
        children.extend(ChildRef("label_multiscale", path) for path in labels if isinstance(path, str) and path)

    series = attrs.get("series")  # might be present in the "OME" subgroup of a bf2raw parent group
    if isinstance(series, list) and any(series):
        children.extend(
            ChildRef(
                "multiscale",
                f"../{path}",  # the strings in the "OME" subgroup's "series" attribute refer relative to the bfw2raw parent group
            )
            for path in series
            if isinstance(path, str) and path
        )

    well = attrs.get("well")
    if isinstance(well, ABCMapping):
        if version is None and isinstance(well.get("version"), str) and well.get("version"):
            version = well["version"]

        images = well.get("images")
        if isinstance(images, list) and any(images):
            children.extend(
                ChildRef("multiscale", image["path"])
                for image in images
                if isinstance(image, ABCMapping) and isinstance(image.get("path"), str) and image.get("path")
            )

    plate = attrs.get("plate")
    if isinstance(plate, ABCMapping):
        if version is None and isinstance(plate.get("version"), str) and plate.get("version"):
            version = plate["version"]

        wells = plate.get("wells")
        if isinstance(wells, list) and any(wells):
            children.extend(
                ChildRef("well", well["path"])
                for well in wells
                if isinstance(well, ABCMapping) and isinstance(well.get("path"), str) and well.get("path")
            )

    return tuple(children), version


@dataclass(frozen=True, slots=True, repr=False)
class OmeZarrGroup:
    kind: Optional[GroupKind] = None
    """Indicator of this group's *valid* contents. None means empty: The group holds no OME-Zarr metadata at all.
    GroupKind.INVALID means it does, but none of it is valid. Otherwise, `kind` ignores `invalid_objects`:
    A MULTISCALE group, for example, can still have invalid_objects next to its one valid multiscale."""
    version: Optional[str] = None
    multiscales: Tuple[Multiscale, ...] = ()
    scenes: Tuple[Scene, ...] = ()
    children: Tuple[ChildRef, ...] = ()
    """The other groups that this group's metadata points to: the wells of a plate, the images of a well,
    label multiscales, bioformats2raw series, and the Multiscales that a Scene relates.
    Each [ChildRef][clearscale.ChildRef] holds the child's path, relative to this group, and what kind of child it is.
    Groups that are not named in metadata, but may exist, are in `maybe_subgroups` instead."""
    maybe_subgroups: Tuple[str, ...] = ()
    """Contains potentially present subgroups implied by the OME-Zarr standard. "OME" for BF2RAW or 
    "labels" for groups with .multiscales."""
    invalid_objects: Tuple[InvalidObject, ...] = ()
    """Multiscales and scenes found in the metadata that are invalid or unsupported, and the reasons.
    Valid OME-Zarr objects requiring external transform payload data are currently unsupported.
    Can be non-empty for any `kind`. Invalid objects are not part of `multiscales` or `scenes`, and are not written
    by `to_attrs`."""

    def __post_init__(self):
        assert self.version != "", "Must not instantiate with empty version string"

        detected_kind = None
        child_types = {child.child_type for child in self.children}
        if len(self.multiscales) == 1 and not self.scenes and not self.children:
            detected_kind = GroupKind.MULTISCALE
        elif len(self.scenes) == 1 and not self.multiscales and (not self.children or child_types == {"multiscale"}):
            detected_kind = GroupKind.SCENE
        elif not self.multiscales and not self.scenes and self.children:
            detected_kind = GroupKind.COLLECTION
            if child_types == {"well"}:
                detected_kind = GroupKind.PLATE
            if child_types == {"multiscale"}:
                detected_kind = GroupKind.WELL
            if child_types == {"label_multiscale"}:
                detected_kind = GroupKind.LABELS
        elif self.multiscales or self.scenes or self.children:
            detected_kind = GroupKind.COLLECTION
        elif self.invalid_objects:
            detected_kind = GroupKind.INVALID

        if self.kind is GroupKind.BF2RAW or self.kind is GroupKind.BF2RAW_OME:
            # BF2RAW kinds are special markers that can't be detected from contents. Preset in the constructor call instead.
            detected_kind = self.kind

        if self.kind is not None and self.kind != detected_kind:
            raise ValueError(f"Group kind {self.kind!r} does not match its contents; expected {detected_kind!r}.")

        object.__setattr__(self, "kind", detected_kind)

    def __repr__(self):
        parts = []
        if self.kind is not None:
            parts.append(f"  kind={type(self.kind).__name__}.{self.kind.name},")
        if self.version:
            parts.append(f"  version={self.version!r},")
        # Valid objects are summarized on one line each; see Multiscale and Scene for their full reprs.
        sections = (
            ("multiscales", self.multiscales, lambda ms: ms._summary()),
            ("scenes", self.scenes, lambda scene: scene._summary()),
            ("children", self.children, repr),
            ("invalid_objects", self.invalid_objects, repr),
            ("maybe_subgroups", self.maybe_subgroups, repr),
        )
        for name, items, fmt in sections:
            if items:
                parts.append(f"  {name}=(")
                parts.extend(list_truncated(items, lambda item: f"{fmt(item)},", name.replace("_", " "), indent="    "))
                parts.append("  ),")
        if not parts:
            return f"{type(self).__name__}()"
        return f"{type(self).__name__}(\n" + "\n".join(parts) + "\n)"

    @classmethod
    def from_single(cls, obj: Union[Multiscale, Scene]) -> "OmeZarrGroup":
        """The primary constructor for writing: Wrap a Multiscale or Scene in an OmeZarrGroup, to obtain the metadata
        for its zarr group using `to_attrs`.
        """
        if isinstance(obj, Multiscale):
            return cls(multiscales=(obj,))
        if isinstance(obj, Scene):
            # Like when reading, children are all the paths the scene points to (resolved or not), deduplicated
            paths = dict.fromkeys([*obj.multiscale_paths, *obj.unresolved_multiscale_paths])
            return cls(scenes=(obj,), children=tuple(ChildRef("multiscale", path) for path in paths))
        raise TypeError(f"Must be called with a Multiscale or Scene, not {obj!r}")

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any], *, shape_source: ShapeSource):
        """Parse the provided metadata to obtain any Multiscale and Scene definitions it contains.
        If it contains plate, well or labels metadata, collect the contained paths to multiscales.
        Invalid or unsupported objects are preserved in `invalid_objects`, including their original metadata.
        """
        ome_attrs = attrs.get("ome")
        if not ome_attrs or not isinstance(ome_attrs, ABCMapping):
            ome_attrs = attrs  # 0.4 attrs are not inside "ome"

        version = ome_attrs.get("version")
        if not isinstance(version, str) or not version:
            version = None
        multiscale_version = scene_version = None

        invalid: List[InvalidObject] = []

        multiscales = []
        multiscales_json = ome_attrs.get("multiscales")
        if isinstance(multiscales_json, list):
            multiscales = []
            for ms_json in multiscales_json:
                if not isinstance(ms_json, ABCMapping):
                    invalid.append(InvalidObject("multiscale", ms_json, f"Expected an object, received: {ms_json!r}"))
                    continue
                try:
                    multiscales.append(Multiscale.from_ome_zarr(ms_json, shape_source=shape_source))
                except ValueError as e:
                    invalid.append(InvalidObject("multiscale", ms_json, str(e)))
                except KeyError as e:
                    invalid.append(InvalidObject("multiscale", ms_json, f"Could not obtain dataset shape at {e}"))
            if not version and multiscales:
                for ms_json in multiscales_json:
                    if (
                        isinstance(ms_json, ABCMapping)
                        and isinstance(ms_json.get("version"), str)
                        and ms_json.get("version")
                    ):
                        multiscale_version = ms_json["version"]
                        break

        scene_json = ome_attrs.get("scene")
        scenes = []
        scene_children = []
        if scene_json and isinstance(scene_json, ABCMapping):
            try:
                scene = Scene.from_ome_zarr(scene_json)
                scenes.append(scene)
                scene_children.extend(ChildRef("multiscale", path) for path in scene.unresolved_multiscale_paths)
            except ValueError as e:
                invalid.append(InvalidObject("scene", scene_json, str(e)))
            if not version and isinstance(scene_json.get("version"), str) and scene_json.get("version"):
                scene_version = scene_json.get("version")

        if multiscales:
            # Awkward: omero and image-label are multiscale metadata, but they are defined *next to* "multiscales",
            # so we have to parse them here and attach them to every Multiscale
            omero = Omero.from_ome_zarr(ome_attrs.get("omero"))
            image_label = ImageLabel.from_ome_zarr(ome_attrs.get("image-label"))
            for ms in multiscales:
                if omero is not None:
                    ms.ome.omero = omero  # frozen, instance can be shared
                if image_label is not None:
                    ms.ome.image_label = copy.deepcopy(image_label)  # mutable

        children, child_version = _children_from_attrs(ome_attrs)

        # Kind is generally detected from content in post_init; only the bf2raw kinds can't be recognised this way and need to be preset
        kind = None
        maybe_subgroups: Tuple[str, ...] = ()
        if "bioformats2raw.layout" in ome_attrs and not children:
            # The bf2raw marker can be combined with plate metadata. The plate is supposed to take precedence if present.
            # If there is plate metadata, there are children, hence `and not children`.
            kind = GroupKind.BF2RAW
            maybe_subgroups = ("OME",)
        elif "series" in ome_attrs and children and all(child.path.startswith("../") for child in children):
            kind = GroupKind.BF2RAW_OME
        if multiscales:
            subgroups_dup = [str(PurePosixPath(next(iter(ms))).parent / "labels") for ms in multiscales]
            maybe_subgroups = tuple(dict.fromkeys(subgroups_dup))

        version_from_invalid = next(
            (
                obj.metadata["version"]
                for obj in invalid
                if isinstance(obj.metadata, ABCMapping)
                and isinstance(obj.metadata.get("version"), str)
                and obj.metadata["version"]
            ),
            None,
        )
        version = version or multiscale_version or scene_version or child_version or version_from_invalid

        return cls(
            kind=kind,
            version=version,
            multiscales=tuple(multiscales),
            scenes=tuple(scenes),
            children=children + tuple(scene_children),
            maybe_subgroups=maybe_subgroups,
            invalid_objects=tuple(invalid),
        )

    @classmethod
    def from_group(cls, group: ZarrGroup, *, shape_source: Optional[ShapeSource] = None):
        """The primary constructor for reading: Parse a zarr group's metadata to obtain any Multiscale and Scene
        definitions it contains.
        If the group contains plate, well or labels metadata, collect the contained paths to multiscales.
        Use the provided group as the Multiscale shape_source by default.
        This can be expensive/slow when the group is on a remote server, so consider other shape_source
        options if this is an expected common case.
        """
        return cls.from_attrs(group.attrs, shape_source=shape_source or group)

    def to_attrs(
        self,
        version: Literal["0.4", "0.5", "0.6", "0.9.dev2"],
        *,
        override_multi_multiscales: bool = False,
    ) -> Dict[str, Json]:
        """Return attributes for the zarr group described by this OmeZarrGroup metadata.
        Pass this to `zarr_group.attrs.update()` to make zarr_group an OME-Zarr dataset.

        Args:
            override_multi_multiscales: None of the current OME-Zarr versions genuinely support
                arbitrary collections of multiple multiscales. It is technically possible to specify multiple "multiscales",
                but this is badly supported across the tool ecosystem. Pass True to write multiple entries in "multiscales"
                anyway. Only do this if all Multiscales describe different ways of downsampling the same raw data.
        """
        if version not in SUPPORTED_VERSIONS_WRITE:
            raise ValueError(f"Cannot write OME-Zarr with {version=}")
        if self.kind is None:
            return {}
        if self.kind is GroupKind.INVALID:
            raise ValueError(
                "Cannot write a group that holds only invalid OME-Zarr metadata. "
                f"Errors: {[obj.error for obj in self.invalid_objects]}"
            )
        self._validate_for_version(version, override_multi_multiscales)
        ome: Dict[str, Json] = {}
        if self.kind is GroupKind.MULTISCALE:
            ome.update(self._multiscales_to_attrs(version))
        elif self.kind is GroupKind.SCENE:
            ome["scene"] = self.scenes[0].to_ome_zarr(version=version)
        elif self.kind is GroupKind.LABELS:
            ome["labels"] = [child.path for child in self.children]
        elif self.kind is GroupKind.WELL:
            # missing: objects inside "images" MUST contain "acquisition" key if more than one specified in plate
            raise NotImplementedError(
                "Writing plate and well metadata is not supported yet. Please open an issue on GitHub if you need this."
            )
        elif self.kind is GroupKind.PLATE:
            # Writing back the paths isn't sufficient.
            # "The plate object MUST contain a columns key" (... and a rows key)
            # And both columns and rows:
            # "Each [column/row] in the physical plate MUST be defined,
            # even if no wells in the [column/row] are defined."
            # "Each well object [under 'wells'] MUST contain both a rowIndex key [...] and a columnIndex key"
            raise NotImplementedError(
                "Writing plate and well metadata is not supported yet. Please open an issue on GitHub if you need this."
            )
        elif self.kind is GroupKind.COLLECTION:
            if self.multiscales and not self.scenes and not self.children and override_multi_multiscales:
                ome.update(self._multiscales_to_attrs(version))
            else:
                raise NotImplementedError("No version of OME-Zarr currently supports collections.")
        if version == "0.4":
            assert self.kind is not GroupKind.SCENE, "for clarity; enforced in Scene.to_ome_zarr"
            return ome
        ome["version"] = version
        return {"ome": ome}

    def update_attrs(
        self,
        group: MutableZarrGroup,
        version: Literal["0.4", "0.5", "0.6", "0.9.dev2"],
        *,
        override_multi_multiscales: bool = False,
    ) -> None:
        """Write the metadata of this OmeZarrGroup to the attrs of `group`, replacing any OME-Zarr metadata that is
        already there.

        This is `group.attrs.update(self.to_attrs(version))`, except that OME-Zarr keys that are present in the group
        but not part of the new metadata are removed. A plain `update` cannot do this: OME-Zarr 0.4 stores its keys
        (`multiscales`, `omero`, `image-label`, ...) as top-level attrs, so for example an `omero` that was removed
        from the Multiscale would stay in the group's attrs, and be read back. The same goes for leftovers of another
        OME-Zarr version, when you change the version of an existing group.

        Attrs that are not OME-Zarr keys are left alone.
        If the metadata is empty (`kind is None`), all OME-Zarr keys are removed.
        The new metadata is computed completely before anything in `group` is changed.

        Args:
            group: Any group with mutable `attrs`, like a zarr-python Group. Its `attrs` must support `update` and `del`.

        Raises:
            ValueError, NotImplementedError: Like `to_attrs`, which receives the other arguments.
        """
        new_attrs = self.to_attrs(version, override_multi_multiscales=override_multi_multiscales)
        stale = [key for key in _OME_ZARR_ATTRS_KEYS if key in group.attrs and key not in new_attrs]
        for key in stale:
            del group.attrs[key]
        group.attrs.update(new_attrs)

    def _validate_for_version(self, version: Literal["0.4", "0.5", "0.6", "0.9.dev2"], override_multi_multiscales):
        assert self.kind is not None, "should skip if empty"
        not_implemented_kinds = (GroupKind.BF2RAW, GroupKind.BF2RAW_OME)
        if self.kind in not_implemented_kinds:
            raise NotImplementedError(
                f"Writing {self.kind.value} groups is not implemented yet. Please open an issue on GitHub."
            )
        base_kinds = (GroupKind.MULTISCALE, GroupKind.PLATE, GroupKind.WELL, GroupKind.LABELS)
        supported_kinds = {
            "0.4": base_kinds,
            "0.5": base_kinds,
            "0.6": base_kinds + (GroupKind.SCENE,),
            "0.9.dev2": base_kinds + (GroupKind.SCENE,),
        }
        is_multi_multiscale = (
            self.kind is GroupKind.COLLECTION and len(self.multiscales) > 1 and not self.scenes and not self.children
        )
        if not (self.kind in supported_kinds[version] or (is_multi_multiscale and override_multi_multiscales)):
            raise ValueError(
                f"Cannot write this group in OME-Zarr version {version}: {self.kind.value} groups are not supported."
            )

    def _multiscales_to_attrs(self, version: Literal["0.4", "0.5", "0.6", "0.9.dev2"]) -> Dict[str, Json]:
        multiscale_group_attrs: Dict[str, Json] = {
            "multiscales": [ms.to_ome_zarr(version=version) for ms in self.multiscales]
        }

        unique_omero = None
        unique_image_label = None
        for ms in self.multiscales:
            if ms.ome.omero is not None and ms.ome.omero != unique_omero:
                unique_omero = ms.ome.omero if unique_omero is None else "dup"
            if ms.ome.image_label is not None and ms.ome.image_label != unique_image_label:
                unique_image_label = ms.ome.image_label if unique_image_label is None else "dup"
        if isinstance(unique_omero, Omero):
            multiscale_group_attrs["omero"] = unique_omero.to_ome_zarr(version)
        elif unique_omero is not None:
            raise ValueError(
                "Can only write one omero per group. Drop some, or store these Multiscales in separate groups."
            )
        if isinstance(unique_image_label, ImageLabel):
            multiscale_group_attrs["image-label"] = unique_image_label.to_ome_zarr(version=version)
        elif unique_image_label is not None:
            raise ValueError(
                "Can only write one image-label per group. Drop some, or store these Multiscales in separate groups."
            )

        return multiscale_group_attrs
