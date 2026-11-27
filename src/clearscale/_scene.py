import functools
import logging
from types import MappingProxyType
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, Mapping, NamedTuple, Union, Tuple, Literal, cast
from typing import Optional, List

from clearscale._services.display import counted, list_truncated
from clearscale._services.ome_zarr import require_no_axis_orientation
from clearscale._errors import CannotConvertToSpatialRelationError, MismatchingMultiscaleError
from clearscale._axis_values import Unit
from clearscale._multiscale import Multiscale, _require_valid_coordinate_system_name
from clearscale._services.axis_properties_across_relations import (
    OmeZarrAxesParam,
    merge_ome_zarr_axes,
    reconcile_axis_prop_params,
    require_consistent_axis_properties,
)
from clearscale._axis_values import AxisKey
from clearscale._spatial_relations import RelationsParam, SameSpace, SpatialRelation, normalize_relations_param
from clearscale.types import AxisKeyT, Json, MultiscaleSystemKey, ResolvedSystemKey
from clearscale._transforms import (
    OmeZarrAxes,
    relation_to_transform_canonic,
    transform_to_relation,
    TransformSequence,
    RelativePath,
    CoordinateSystem,
    CoordinateSystemName,
    NodeRef,
    _UnresolvedRef,
    AnyRef,
    Transform,
    TransformGraph,
    require_inline_transform_payloads,
)
from clearscale._transforms._base import _is_owner_coordinate_system, TransformGraphNode, TRANSFORM_GRAPH_VERSIONS

MultiscalesByPath = Mapping[RelativePath, Multiscale]
_AnyCoordinateSystemKey = Union[
    ResolvedSystemKey,
    Dict[Literal["path", "name"], Union[RelativePath, CoordinateSystemName]],
]
Node = Union[Multiscale, NodeRef]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, repr=False)
class Scene:
    """Describes how the coordinate systems of several Multiscales relate to each other, and where each Multiscale is
    stored (OME-Zarr 0.6).

    Create a Scene with one of its constructors:

    - [from_shared_coordinate_system][clearscale.Scene.from_shared_coordinate_system] relates any number of
      Multiscales to one new coordinate system that they share, e.g. tiles to a stage.
    - [from_multiscale_pair][clearscale.Scene.from_multiscale_pair] relates two Multiscales to each other,
      e.g. an image to the atlas it was registered to.

    Scenes read from existing metadata start out with path-only placeholder references to their Multiscales.
    Use [with_resolved][clearscale.Scene.with_resolved] to resolve them.

    Retrieve how two spaces relate using [relation_from][clearscale.Scene.relation_from].
    """

    class Connection(NamedTuple):
        """One Multiscale's relation to the coordinate system shared by a Scene's Multiscales.

        This is a construction helper for
        [Scene.from_shared_coordinate_system][clearscale.Scene.from_shared_coordinate_system] that exists purely so
        that the code at the call site reads more descriptively: It adds no behavior, and a plain
        `(source, to_shared, path)` tuple is equivalent.
        """

        source: MultiscaleSystemKey
        """The Multiscale (its own space), or `(multiscale, name)` for one of the other coordinate systems it knows."""
        to_shared: RelationsParam
        """How the shared coordinate system is reached from `source`, as for `Multiscale.with_coordinate_system`:
        `source --to_shared--> shared`. Use `SameSpace()` if `source` is the same space as the shared one."""
        path: str
        """Where the Multiscale is stored, relative to the group that stores the Scene."""

    _internal_graph: TransformGraph
    _multiscale_paths: MultiscalesByPath
    """The storage path of every resolved Multiscale in the Scene."""

    def __post_init__(self):
        path_by_instance: Dict[int, RelativePath] = {}
        for path, multiscale in self._multiscale_paths.items():
            if not isinstance(path, str) or not path:
                raise ValueError(f"Multiscale paths must be non-empty strings. Received: {path!r}")
            if id(multiscale) in path_by_instance:
                raise ValueError(
                    "Each Multiscale instance can only be stored at one path. "
                    "Received two paths for one instance: "
                    f"{path_by_instance[id(multiscale)]!r} and {path!r}. "
                    "Use `.copy()` if the second path is another Multiscale with the same exact metadata."
                )
            path_by_instance[id(multiscale)] = path
        if any(id(ms) not in path_by_instance for ms in self.multiscales):
            raise ValueError("Every resolved Multiscale in a Scene must have a path.")

    def __eq__(self, other):
        """Structural equality: Same coordinate systems and transforms between the same (equal) Multiscales, stored
        at the same paths. Equal Multiscales are interchangeable, but the path each one is stored at is not: It decides
        which transforms belong to which stored Multiscale. Ignores which instances the graph refers to (like
        Multiscale ignores `.ome`), so that `Scene.from_ome_zarr(scene.to_ome_zarr(...)).with_resolved(...) == scene`.
        """
        if not isinstance(other, Scene):
            return NotImplemented
        return self._structural_signature() == other._structural_signature()

    def __hash__(self):
        return hash(self._structural_signature())

    def __repr__(self):
        parts = []
        if self._multiscale_paths:
            entries = list(self._multiscale_paths.items())
            parts.append("  multiscale_paths={")
            parts.extend(
                list_truncated(
                    entries,
                    lambda e: f"{e[0]!r}: {e[1]._summary()},",
                    "multiscales",
                    indent="    ",
                )
            )
            parts.append("  },")
        if self.unresolved_multiscale_paths:
            parts.append("  unresolved_multiscale_paths=(")
            parts.extend(
                list_truncated(self.unresolved_multiscale_paths, lambda path: f"{path!r},", "paths", indent="    ")
            )
            parts.append("  ),")
        parts.extend(self._internal_graph._repr_lines(self._path_label))
        if not parts:
            return f"{type(self).__name__}()"
        return f"{type(self).__name__}(\n" + "\n".join(parts) + "\n)"

    def __str__(self):
        lines = self._internal_graph._str_lines(self._path_label)
        if self.unresolved_multiscale_paths:
            lines.append(
                "  unresolved paths: " + ", ".join(list_truncated(self.unresolved_multiscale_paths, repr, "paths"))
            )
        if not lines:
            return f"{type(self).__name__}()"
        return f"{type(self).__name__}(\n" + "\n".join(lines) + "\n)"

    def _structural_signature(self):
        path_by_instance = {id(ms): path for path, ms in self._multiscale_paths.items()}
        labels = {}
        for ref in self._internal_graph.node_refs:
            if isinstance(ref, NodeRef) and isinstance(ref.owner, Multiscale):
                # Multiscales name their own (intrinsic) system randomly, which says nothing about the space they describe
                name = "_intrinsic" if ref == ref.owner._as_ref_to_intrinsic() else ref.name
                labels[ref] = f"{path_by_instance[id(ref.owner)]!r}: {name!r}"  # repr: unambiguous
        return self._internal_graph.structural_signature(rename=labels)

    @property
    def is_fully_resolved(self) -> bool:
        return len(self._internal_graph.unresolved_transforms) == 0

    @property
    def multiscale_paths(self) -> Mapping[RelativePath, Multiscale]:
        """The paths of this Scene's resolved Multiscales, relative to the OmeZarrGroup that stores the Scene."""
        return MappingProxyType(self._multiscale_paths)

    @functools.cached_property
    def unresolved_multiscale_paths(self) -> Tuple[RelativePath, ...]:
        """The paths of Multiscales that this Scene refers to, but that are not resolved yet, in order of appearance.
        Provide them using [with_resolved][clearscale.Scene.with_resolved].
        """
        paths = []  # Order might matter to the consumer
        seen_paths = set()
        for t in self._internal_graph.unresolved_transforms:
            for endpoint in (t.source, t.target):
                if not isinstance(endpoint, _UnresolvedRef):
                    continue
                if endpoint.path is None or endpoint.path in seen_paths:
                    continue
                paths.append(endpoint.path)
                seen_paths.add(endpoint.path)
        return tuple(paths)

    @functools.cached_property
    def multiscales(self) -> Tuple[Multiscale, ...]:
        """The Multiscales this Scene knows, in order of appearance.
        Paths to additional Multiscales whose metadata has not been loaded yet may be found in `Scene.unresolved_multiscale_paths`.
        """
        multiscales: Dict[int, Multiscale] = {}  # by identity
        for t in self._internal_graph.transforms:
            for endpoint in (t.source, t.target):
                if isinstance(endpoint, NodeRef) and isinstance(endpoint.owner, Multiscale):
                    multiscales.setdefault(id(endpoint.owner), endpoint.owner)
        return tuple(multiscales.values())

    @functools.cached_property
    def coordinate_system_names(self) -> Tuple[CoordinateSystemName, ...]:
        """The names of the coordinate systems that belong to the Scene itself (not its Multiscales), such as the
        shared system created by [from_shared_coordinate_system][clearscale.Scene.from_shared_coordinate_system].

        Use [coordinate_system_keys][clearscale.Scene.coordinate_system_keys] for all spaces this Scene knows
        (including its Multiscales and their respective coordinate systems)."""
        return tuple(ref.name for ref in self._internal_graph.all_system_refs)

    @functools.cached_property
    def coordinate_system_keys(self) -> Tuple[ResolvedSystemKey, ...]:
        """Every space that this Scene can relate, as accepted by [relation_from][clearscale.Scene.relation_from]:

        - the name of each of the Scene's own coordinate systems, see
          [coordinate_system_names][clearscale.Scene.coordinate_system_names]
        - for each of the Scene's Multiscales in order of appearance: the Multiscale itself (used to retrieve relations
          to its own data space), followed by `(multiscale, name)` for each of its
          [coordinate_system_names][clearscale.Multiscale.coordinate_system_names]

        Different Multiscales can have coordinate systems with the same name, hence the `(multiscale, name)` selector.
        Unresolved Multiscales are not included.
        See [unresolved_multiscale_paths][clearscale.Scene.unresolved_multiscale_paths] and
        [with_resolved][clearscale.Scene.with_resolved].
        """
        keys: List[ResolvedSystemKey] = list(self.coordinate_system_names)
        for multiscale in self.multiscales:
            keys.append(multiscale)
            keys.extend((multiscale, name) for name in multiscale.coordinate_system_names)
        return tuple(keys)

    @functools.cached_property
    def _full_graph(self):
        all_transforms = list(self._internal_graph.transforms)
        for ms in self.multiscales:
            ms_transforms = []
            for child_t in ms._transform_graph.transforms:
                if not _is_owner_coordinate_system(child_t.source) or not _is_owner_coordinate_system(child_t.target):
                    # Scenes can only reference CoordinateSystems within their child Multiscales,
                    # they can't reach the Multiscale's own child (label) Multiscales, if it transforms to any of them.
                    continue
                new_source = ms._as_ref(child_t.source.name)
                new_target = ms._as_ref(child_t.target.name)
                ms_transforms.append(child_t.bound(source=new_source, target=new_target))
            all_transforms.extend(ms_transforms)
        return TransformGraph(all_transforms)

    @classmethod
    def from_shared_coordinate_system(
        cls,
        *,
        coordinate_system: CoordinateSystemName,
        connections: Iterable[Tuple[MultiscaleSystemKey, RelationsParam, RelativePath]],
        unit: Optional[Union[Unit, Mapping[AxisKeyT, str]]] = None,
        ome_zarr_axes: Optional[OmeZarrAxesParam] = "infer",
    ) -> "Scene":
        """Relate several Multiscales to one new coordinate system that they share (e.g. tiles to a stage):

        ```
        Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[
                Scene.Connection(tile1, to_shared=tile1_to_stage, path="tiles/1"),
                Scene.Connection(tile2, to_shared=tile2_to_stage, path="tiles/2"),
            ],
        )
        ```

        Every connection is exactly what `tile1.with_coordinate_system("stage", reached_by=tile1_to_stage)`
        would be for that Multiscale alone: `ms --to_shared--> coordinate_system`.
        Each connection can use either the multiscale itself as a source like `Scene.Connection(ms, ...)`, or one of the
        multiscale's other coordinate systems like `Scene.Connection((ms, "deskewed"), ...)`.
        Each connection supplies its Multiscale's storage path, relative to the group that stores the Scene.
        Connections for different coordinate systems of the same Multiscale must use the same path.
        The axes of the shared system are defined by the connections, so they must all produce identical axes.
        The axis properties of the shared system (`unit`, `ome_zarr_axes`) are determined like in
        `Multiscale.with_coordinate_system`, inheriting blank fields from all connections.
        All connections must agree on properties they define for the same axis on the shared system.
        A connection defines the properties that its relation carries to the shared system: Not the unit, if it
        scales or mixes the axis.

        You can override or supply additional properties of the shared coordinate system using `unit=` and
        `ome_zarr_axes=` as in Multiscale.with_coordinate_system.
        """
        _require_valid_coordinate_system_name(coordinate_system)
        entries = list(connections)
        if not entries:
            raise ValueError("Need at least one connection to a Multiscale.")

        source_refs: List[NodeRef[Multiscale]] = []
        relations: List[SpatialRelation] = []
        target_axes: Optional[Tuple[AxisKey, ...]] = None
        reconciled_axes: List[OmeZarrAxes] = []
        for i, entry in enumerate(entries):
            if not isinstance(entry, tuple) or len(entry) != 3:
                raise TypeError(
                    f"connections[{i}] must be a Scene.Connection or a (source, to_shared, path) tuple. Got: {entry!r}"
                )
            key, relations_param, _path = entry
            ms_ref = cls._multiscale_key_to_ref(key)
            if ms_ref in source_refs:
                raise ValueError(
                    f"connections[{i}] selects the same coordinate system as connections[{source_refs.index(ms_ref)}]. "
                    "Each Multiscale coordinate system can only be connected once."
                )
            relation = normalize_relations_param(relations_param)
            try:
                reached_axes = relation.target_axes(ms_ref.axes)
            except ValueError as e:
                raise ValueError(f"connections[{i}] cannot be applied to axes {ms_ref.axes}: {e}") from e
            if target_axes is None:
                target_axes = reached_axes
            elif reached_axes != target_axes:
                raise ValueError(
                    "All connections must reach the shared coordinate system with identical axes. "
                    f"connections[0] reaches {target_axes}, but connections[{i}] reaches {reached_axes}."
                )
            source_refs.append(ms_ref)
            relations.append(relation)
            links = relation._axis_links(ms_ref.axes)
            reconciled_axes.append(
                reconcile_axis_prop_params(reached_axes, links, cls._source_ome_zarr_axes(ms_ref), ome_zarr_axes, unit)
            )

        shared_axes = merge_ome_zarr_axes(
            reconciled_axes,
            sources="the connected coordinate systems",
            conflict_hint="Specify the shared coordinate system's conflicting axis properties explicitly using `ome_zarr_axes=` (or `unit=` for units). Connections with different units must also provide a converting Affine relation.",
        )
        for i, (source, relation) in enumerate(zip(source_refs, relations)):
            require_consistent_axis_properties(
                cls._source_ome_zarr_axes(source),
                shared_axes,
                relation,
                source_label=f"connections[{i}]",
                target_label=f"coordinate system {coordinate_system!r}",
            )
        shared = CoordinateSystem(shared_axes)._as_ref(coordinate_system)
        transforms = [
            relation_to_transform_canonic(relation, source.axes).bound(source=source, target=shared)
            for source, relation in zip(source_refs, relations)
        ]
        paths = cls._to_dict_requiring_unique_path_keys(
            (entry[2], ref.owner) for entry, ref in zip(entries, source_refs)
        )
        return cls(_internal_graph=TransformGraph(transforms, system_refs=(shared,)), _multiscale_paths=paths)

    @classmethod
    def from_multiscale_pair(
        cls,
        *,
        a: MultiscaleSystemKey,
        b: MultiscaleSystemKey,
        a_to_b: RelationsParam,
        a_path: RelativePath,
        b_path: RelativePath,
    ) -> "Scene":
        """Relate two Multiscales to each other, e.g. an image to the atlas it was registered to.

        Use `a_to_b` for the relation that specifies how to reach b from a (a --a_to_b--> b), same as:
        `a.with_coordinate_system("b", reached_by=a_to_b)`.
        Spatial relations map coordinates from `a` to `b`: `Translation(p)` adds p to each coordinate,
        while `ProjectionTo(axes)` drops or inserts axes. `SameSpace()` means the same space.

        Applying `a_to_b` to the axes of `a` must produce the axes of `b`.
        `a` and `b` can also be one of the other coordinate systems of a Multiscale: `(multiscale, name)`.
        `a_path` and `b_path` are their storage paths, relative to the group that stores the Scene.
        """
        a_ref = cls._multiscale_key_to_ref(a)
        b_ref = cls._multiscale_key_to_ref(b)
        if a_ref.owner is b_ref.owner:
            raise ValueError(
                "`a` and `b` are the same Multiscale. Spaces of a single Multiscale are related by "
                "`Multiscale.with_coordinate_system`, a Scene relates different Multiscales."
            )
        relation = normalize_relations_param(a_to_b)
        try:
            reached_axes = relation.target_axes(a_ref.axes)
        except ValueError as e:
            raise ValueError(f"`a_to_b` cannot be applied to the axes of `a` {a_ref.axes}: {e}") from e
        if reached_axes != b_ref.axes:
            raise ValueError(
                f"Applying `a_to_b` to the axes of `a` {a_ref.axes} produces {reached_axes}, "
                f"but `b` has axes {b_ref.axes}."
            )
        require_consistent_axis_properties(
            cls._source_ome_zarr_axes(a_ref),
            cls._source_ome_zarr_axes(b_ref),
            relation,
            source_label="`a`",
            target_label="`b`",
        )
        transform = relation_to_transform_canonic(relation, a_ref.axes).bound(source=a_ref, target=b_ref)
        paths = cls._to_dict_requiring_unique_path_keys(((a_path, a_ref.owner), (b_path, b_ref.owner)))
        return cls(_internal_graph=TransformGraph([transform]), _multiscale_paths=paths)

    @classmethod
    def _from_graph_edges(
        cls,
        source_transform_targets: Iterable[Tuple[Node, Transform, Node]],
        *,
        multiscale_paths: MultiscalesByPath,
    ) -> "Scene":
        """Basic low-level constructor by directly specifying graph edges (source->transform->target):

        ```
        Scene._from_graph_edges([
            (moving_ms1, AffineTransform(...), fixed_ms),
            (moving_ms2, AffineTransform(...), fixed_ms),
        ], multiscale_paths={"moving1": moving_ms1, "moving2": moving_ms2, "fixed": fixed_ms})
        ```
        """

        def node_to_ref(node: Node) -> NodeRef:
            if isinstance(node, Multiscale):
                ref = node._as_ref_to_intrinsic()
            elif isinstance(node, NodeRef) and isinstance(node.owner, TransformGraphNode):
                ref = node
            else:
                raise TypeError(
                    f"Use CoordinateSystem._as_ref(name) to use a CoordinateSystem in a Scene. Received: {node!r}"
                )
            return ref

        transforms = []
        for source_node, transform, target_node in source_transform_targets:
            source = node_to_ref(source_node)
            target = node_to_ref(target_node)
            bound = transform.bound(source=source, target=target)
            transforms.append(bound)
        return cls(_internal_graph=TransformGraph(transforms=transforms), _multiscale_paths=multiscale_paths)

    @classmethod
    def from_ome_zarr(cls, scene_attrs: Mapping[str, Any]) -> "Scene":
        """Read a Scene, raising ValueError if a transform requires unsupported external payload data.

        Paths identifying transform endpoints are supported; paths identifying transform payloads are not (yet).
        """
        require_no_axis_orientation(scene_attrs)
        transform_dicts = scene_attrs.get("coordinateTransformations", [])
        require_inline_transform_payloads(transform_dicts)
        system_dicts = scene_attrs.get("coordinateSystems", [])
        graph = TransformGraph.from_ome_zarr(transform_dicts, system_dicts)
        return cls(graph, _multiscale_paths={})

    def with_resolved(
        self,
        multiscales_by_path: Optional[MultiscalesByPath] = None,
    ) -> "Scene":
        """Replace unresolved path placeholders in this Scene with the Multiscales you retrieved from each path,
        so that their coordinate systems and axes are known.

        A Scene read from OME-Zarr starts out without Multiscales (see `unresolved_multiscale_paths` and
        `is_fully_resolved`). Load the Multiscale stored at each path yourself, and pass them here.

        Args:
            multiscales_by_path: The Multiscale stored at each path, relative to the group that stores the Scene.
                Paths that this Scene does not know are ignored, and paths that are not provided stay unresolved.

        Raises:
            ValueError: If a provided Multiscale does not have a coordinate system matching the Scene's expected name at
                its path, which means it is either a Multiscale from another path, or the metadata was wrong.
        """
        if not multiscales_by_path or not isinstance(multiscales_by_path, MappingABC):
            return self
        transforms = []
        resolved_paths = {}
        for t in self._internal_graph.transforms:
            try:
                maybe_resolved_t = t.with_resolved(multiscales_by_path)
            except MismatchingMultiscaleError as e:
                raise ValueError(
                    f"Invalid pairing: The Multiscale provide for path {e.path!r} does not seem to be the expected one "
                    f"(expected coordinate system named {e.name!r})."
                ) from None
            transforms.append(maybe_resolved_t)
            resolved_paths.update(self._resolved_multiscale_paths(t, maybe_resolved_t, multiscales_by_path))
        paths = dict(self._multiscale_paths)
        paths.update(resolved_paths)
        graph = replace(self._internal_graph, transforms=tuple(transforms))
        return replace(self, _internal_graph=graph, _multiscale_paths=paths)

    def to_ome_zarr(self, *, version: str) -> Dict[str, Json]:
        """Build OME-Zarr "scene" JSON.

        Args:
            version: Must be "0.6" or "0.9.dev2"
        """
        if version not in TRANSFORM_GRAPH_VERSIONS:
            raise ValueError(f"Scenes can only be written in OME-Zarr version 0.6 or 0.9.dev2. Received: {version}")
        return self._internal_graph.to_ome_zarr(version=version, nodes_by_path=self._multiscale_paths)

    def coordinate_system_ome_zarr_axes(self, key: ResolvedSystemKey) -> OmeZarrAxes:
        """Return the axis properties (e.g. unit) of the space that `key` selects, for any of the keys in
        [coordinate_system_keys][clearscale.Scene.coordinate_system_keys].

        Like in [relation_from][clearscale.Scene.relation_from], a name selects one of the Scene's coordinate systems,
        a Multiscale selects the space of its own data, and `(multiscale, name)` selects one of its other coordinate
        systems.

        Raises:
            ValueError: If the space can't be found (e.g. a Multiscale must be one of this Scene's
                [multiscales][clearscale.Scene.multiscales], not a copy), or belongs to a Multiscale that is not
                resolved yet (see [with_resolved][clearscale.Scene.with_resolved]).
        """
        ref = self._resolved_ref_for_key(key, include_children=True)
        if isinstance(ref.owner, CoordinateSystem):
            return OmeZarrAxes(ref.owner)
        return self._source_ome_zarr_axes(cast(NodeRef[Multiscale], ref))

    def relation_from(
        self,
        source: ResolvedSystemKey,
        *,
        to: ResolvedSystemKey,
    ) -> Optional[SpatialRelation]:
        """Return the spatial relation that leads from the space `source` to the space `to`: `source --R--> to`.
        As for all relations, R says what you do with an image in `source`'s space to obtain `to`'s space.
        This is the same reading as for the relations the constructors accept:
        `Scene.from_multiscale_pair(a=a, b=b, a_to_b=R, a_path="a", b_path="b").relation_from(a, to=b)` returns `R`,
        in canonical form (e.g. a Translation and an Affine come out as one Affine: Translation is never returned,
        a pure translation is an Affine with identity `linear`).

        `source` and `to` select spaces as follows:

        - a name (str) selects one of the Scene's coordinate systems
        - a Multiscale selects the space of its own data, and `(multiscale, name)` selects one of its other
          coordinate systems

        Returns:
            `SameSpace()` if the two spaces are the same, otherwise one SpatialRelation or a SpatialRelationSequence
                of them. None if no relation expresses the connection, because there is no way to get from `source`
                to `to` (e.g. spaces reached by dropping axes can't be traced backwards, or the two are not connected
                at all), or the connection cannot be expressed as spatial relations, which can happen for Scenes read
                from OME-Zarr that contain e.g. displacement fields.

        Raises:
            ValueError: If either space can't be found (e.g. selecting a Multiscale instance that is not one of the
                Scene's [multiscales][clearscale.Scene.multiscales]), or isn't resolved yet (see
                [with_resolved][clearscale.Scene.with_resolved]).
        """
        # include_children: Could add optional kwarg if anyone specifically needs to exclude transforms between child
        # multiscales and the additional coordinate systems they define internally. For now kept out of the API.
        include_children: bool = True
        source_ref, target_ref = (self._resolved_ref_for_key(key, include_children) for key in (source, to))
        graph = self._full_graph if include_children else self._internal_graph
        path = graph.path_between(source_ref, target_ref)
        if path is None:
            logger.debug(f"No relation from {source!r} to {to!r}: There is no (invertible) path between them.")
            return None
        if not path:
            return SameSpace()
        transform = path[0] if len(path) == 1 else TransformSequence(tuple(path))
        try:
            return transform_to_relation(transform, source_ref.axes, target_ref.axes)
        except CannotConvertToSpatialRelationError as e:
            logger.debug(f"No relation from {source!r} to {to!r}: {e}")
            return None

    @functools.cached_property
    def _path_by_id(self) -> Dict[int, RelativePath]:
        return {id(ms): path for path, ms in self._multiscale_paths.items()}

    def _summary(self) -> str:
        """One-line description for listings of many Scenes (e.g. in the repr of an OmeZarrGroup)."""
        counts = (
            counted(len(self._internal_graph.transforms), "transform"),
            counted(len(self._multiscale_paths), "multiscale"),
            counted(len(self.unresolved_multiscale_paths), "unresolved path"),
        )
        return f"{type(self).__name__}({', '.join(counts)})"

    def _path_label(self, ref: AnyRef) -> Optional[str]:
        """Name a Multiscale-owned graph endpoint by storage path (`path#name` for non-intrinsic systems)."""
        if not isinstance(ref, NodeRef) or not isinstance(ref.owner, Multiscale):
            return None
        path = self._path_by_id.get(id(ref.owner))
        if path is None:
            return None
        return repr(path if ref.name == ref.owner._intrinsic_ref.name else f"{path}#{ref.name}")

    def _transforms_between(
        self, source: _AnyCoordinateSystemKey, target: _AnyCoordinateSystemKey, include_children=False
    ) -> Optional[List[Transform]]:
        source_ref = self._get_ref_for_key(source, include_children)
        target_ref = self._get_ref_for_key(target, include_children)
        if source_ref is None or target_ref is None:
            return None
        if include_children:
            return self._full_graph.path_between(source_ref, target_ref)
        return self._internal_graph.path_between(source_ref, target_ref)

    def _resolved_ref_for_key(self, key: _AnyCoordinateSystemKey, include_children: bool) -> NodeRef:
        """Like _get_ref_for_key, but raises ValueError for keys that match nothing or only an unresolved Multiscale."""
        ref = self._get_ref_for_key(key, include_children)
        if ref is None:
            if isinstance(key, (tuple, Multiscale)):  # The Multiscale's repr would be unwieldy
                raise ValueError(
                    "This Scene does not contain the selected Multiscale. Multiscales are matched by identity: "
                    "Use the instances in `Scene.multiscales`, not a copy or a Multiscale that you read again."
                )
            raise ValueError(f"This Scene has no coordinate system matching {key!r}.")
        if not isinstance(ref, NodeRef):
            raise ValueError(
                f"The axes of {key!r} are unknown because it is not resolved yet. "
                "Use `with_resolved` to provide its Multiscale."
            )
        return ref

    def _get_ref_for_key(self, key: _AnyCoordinateSystemKey, include_children: bool) -> Optional[AnyRef]:
        if isinstance(key, dict):  # Dict[Literal["path", "name"], Union[RelativePath, CoordinateSystemName]]
            if key["path"] in self._multiscale_paths:
                return self._multiscale_paths[key["path"]]._as_ref(key["name"])
            return _UnresolvedRef(name=key["name"], path=key["path"])

        if isinstance(key, (tuple, Multiscale)):
            ref = self._multiscale_key_to_ref(key)
            # By identity: Equal Multiscales are interchangeable, but only the Scene's own instances are connected
            return ref if any(ref.owner is multiscale for multiscale in self.multiscales) else None

        if isinstance(key, CoordinateSystemName):
            # Purely matching by name could bring up refs to any TransformGraphNode
            # (Multiscale, CoordinateSystem, or placeholder _UnresolvedRef)
            own_systems = self._internal_graph.all_system_refs
            for ref in own_systems:  # Expected: These CoordinateSystems can only be retrieved by name
                if ref.name == key:
                    return ref
            # Best effort: Maybe the name is still unique among unresolved refs or multiscales
            all_refs = self._full_graph.node_refs if include_children else self._internal_graph.node_refs
            name_matches = [ref for ref in all_refs if ref.name == key]
            if len(name_matches) > 1:
                raise ValueError(
                    f'Cannot retrieve transformations for name "{key}" because it is ambiguous. '
                    "Use a multiscale-name tuple to select multiscales, "
                    "or a {path, name} dict to select unresolved multiscales. "
                    f"Matches: {name_matches}."
                )
            return name_matches[0] if name_matches else None

        raise TypeError(f"Unsupported key type for coordinate system lookup: {key}")

    @staticmethod
    def _source_ome_zarr_axes(ref: NodeRef[Multiscale]) -> OmeZarrAxes:
        """Axis properties of the coordinate system that `ref` selects within its Multiscale."""
        multiscale = ref.owner
        if ref.name == multiscale._intrinsic_ref.name:
            return multiscale.ome_zarr_axes
        return multiscale.coordinate_system_ome_zarr_axes(ref.name)

    @staticmethod
    def _multiscale_key_to_ref(key: MultiscaleSystemKey) -> NodeRef[Multiscale]:
        if isinstance(key, Multiscale):
            return key._as_ref_to_intrinsic()
        if isinstance(key, tuple):
            if not isinstance(key[0], Multiscale) or not (isinstance(key[1], CoordinateSystemName)):
                raise TypeError(f"Coordinate system key must be tuple(multiscale, system_name). Received: {key}")
            return key[0]._as_ref(key[1])
        raise TypeError(f"Expected a Multiscale or a tuple(multiscale, system_name). Received: {key!r}")

    @staticmethod
    def _resolved_multiscale_paths(
        before: Transform, after: Transform, multiscales_by_path: MultiscalesByPath
    ) -> Dict[RelativePath, Multiscale]:
        resolved_paths = {}
        for old_ref, new_ref in ((before.source, after.source), (before.target, after.target)):
            if new_ref is old_ref or not isinstance(old_ref, _UnresolvedRef) or old_ref.path is None:
                continue
            multiscale = multiscales_by_path.get(old_ref.path)
            if multiscale is None:
                continue
            assert new_ref is not None, f"Dev error: previously not-None {old_ref!r} became None {new_ref!r}"
            if isinstance(new_ref, NodeRef) and isinstance(new_ref.owner, Multiscale) and new_ref.owner is multiscale:
                resolved_paths[old_ref.path] = multiscale
        return resolved_paths

    @staticmethod
    def _to_dict_requiring_unique_path_keys(
        entries: Iterable[Tuple[RelativePath, Multiscale]],
    ) -> Dict[RelativePath, Multiscale]:
        """Because simply {path: ms for path, ms in zip(paths, multiscales)} would silently deduplicate equal paths
        and only keep the first ms that specified that path."""
        paths: Dict[RelativePath, Multiscale] = {}
        for path, multiscale in entries:
            if not isinstance(path, str) or not path:
                raise ValueError(f"Multiscale paths must be non-empty strings. Received: {path!r}")
            if path in paths and paths[path] is not multiscale:
                raise ValueError(f"Path {path!r} is already used by another Multiscale.")
            paths[path] = multiscale
        return paths
