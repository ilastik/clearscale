import logging

from clearscale.types import ResolvedSystemKey
from typing import Tuple, Sequence, Union, List
from unittest import mock

import pytest

from clearscale import (
    Affine,
    Factor,
    Multiscale,
    PermutationTo,
    ProjectionTo,
    SameSpace,
    Scale,
    Scene,
    Shape,
    Translation,
    Unit,
    ome_zarr,
)
from clearscale._services.display import MAX_LISTED
from clearscale._spatial_relations import SpatialRelationSequence
from clearscale._transforms import (
    CoordinateSystem,
    TranslationTransform,
    TransformGraph,
    _UnresolvedRef,
    IdentityTransform,
    ScaleTransform,
    AffineTransform,
    CoordinatesTransform,
    ProjectAxisTransform,
)


def _scaled_and_shifted(factors: dict, translation: dict) -> Affine:
    return Affine(linear=Affine.from_factor(Factor(factors)).linear, translation=Translation(translation))


def _shifted(**translation: float) -> Affine:
    """Retrieved relations are canonical: A pure translation comes back as an Affine, not a Translation"""
    return Affine(translation=Translation(translation))


def _multiscale(unit=None, **shape: int) -> Multiscale:
    return Multiscale({"s0": Scale(Shape(**shape), unit=unit)})


def test_from_graph_edges_binds_between_multiscales():
    source = _multiscale(z=2, y=3, x=4)
    target = _multiscale(z=2, y=3, x=4)

    scene = Scene._from_graph_edges(
        [(source, ScaleTransform((2, 2, 2)), target)], multiscale_paths={"source": source, "target": target}
    )

    path = scene._transforms_between(source, target)

    assert path
    assert len(path) == 1
    assert path[0] == ScaleTransform((2, 2, 2)).bound(
        source=source._as_ref(source._intrinsic_ref.name),
        target=target._as_ref(target._intrinsic_ref.name),
    )


def test_from_graph_edges_binds_coordinate_system_refs():
    world = CoordinateSystem.fromkeys("zyx")
    image = _multiscale(z=2, y=3, x=4)

    scene = Scene._from_graph_edges(
        [
            (
                image,
                ScaleTransform((2, 2, 2)),
                world._as_ref("world"),
            ),
        ],
        multiscale_paths={"image": image},
    )

    path = scene._transforms_between(image, "world")

    assert path
    assert len(path) == 1
    assert path[0].target == world._as_ref("world")


def test_from_graph_edges_multiple_edges():
    moving = _multiscale(z=2, y=3, x=4)
    fixed = _multiscale(z=2, y=3, x=4)
    world = CoordinateSystem.fromkeys("zyx")

    scene = Scene._from_graph_edges(
        [
            (moving, ScaleTransform((2, 2, 2)), world._as_ref("world")),
            (world._as_ref("world"), AffineTransform(((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0))), fixed),
        ],
        multiscale_paths={"moving": moving, "fixed": fixed},
    )

    path = scene._transforms_between(moving, fixed)

    assert path
    assert len(path) == 2
    scale_unbound = path[0].bound(source=None, target=None)
    assert scale_unbound == ScaleTransform((2, 2, 2))
    affine_unbound = path[1].bound(source=None, target=None)
    assert affine_unbound == AffineTransform(((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0)))


def test_from_graph_edges_rejects_coordinate_system_and_other_types():
    world = CoordinateSystem.fromkeys("zyx")
    image = _multiscale(z=2, y=3, x=4)

    with pytest.raises(TypeError, match="Use CoordinateSystem._as_ref"):
        Scene._from_graph_edges([("some_string", ScaleTransform((2, 2, 2)), world)], multiscale_paths={})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Use CoordinateSystem._as_ref"):
        Scene._from_graph_edges([(world, ScaleTransform((2, 2, 2)), image)], multiscale_paths={"image": image})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Use CoordinateSystem._as_ref"):
        Scene._from_graph_edges([(image, ScaleTransform((2, 2, 2)), world)], multiscale_paths={"image": image})  # type: ignore[arg-type]


def test_transforms_between_in_empty_scene():
    scene = Scene._from_graph_edges([], multiscale_paths={})

    assert scene._transforms_between("world", "world") is None
    assert scene._internal_graph.transforms == ()


def test_transforms_between_accepts_path_addressed_unresolved_refs():
    world = CoordinateSystem.fromkeys("yx")._as_ref("world")
    transform = TranslationTransform(
        translation=(1, 2),
        source=_UnresolvedRef(name="physical", path="tile_0"),
        target=world,
    )
    scene = Scene(TransformGraph([transform], system_refs=(world,)), _multiscale_paths={})

    result = scene._transforms_between({"path": "tile_0", "name": "physical"}, "world")

    assert result == [transform]


def test_transforms_between_can_include_child_multiscale_graphs():
    multiscale = _multiscale(y=2, x=3).with_coordinate_system("warped")
    # Not the transform created by with_coordinate_system inside multiscale's graph,
    # but its representation when ported into the Scene:
    ms_transform_within_scene = IdentityTransform().bound(
        source=multiscale._as_ref_to_intrinsic(), target=multiscale._as_ref("warped")
    )
    world = CoordinateSystem.fromkeys("yx")._as_ref("world")
    scene_transform = TranslationTransform(
        translation=(10, 20),
        source=multiscale._as_ref_to_intrinsic(),
        target=world,
    )
    scene = Scene(TransformGraph([scene_transform], system_refs=(world,)), _multiscale_paths={"multiscale": multiscale})

    without_children = scene._transforms_between((multiscale, "warped"), "world")

    assert without_children is None

    with_children = scene._transforms_between((multiscale, "warped"), "world", include_children=True)

    assert with_children == [
        ms_transform_within_scene.inverted(),
        scene_transform,
    ], "hop1 is stored as ms->warped, hop2 is ms->world, so the path is warped--inv(hop1)->ms--hop2->world"


def test_transforms_between_with_children_through_axis_changing_child_system():
    multiscale = _multiscale(z=2, y=3, x=4).with_coordinate_system("preview", reached_by=ProjectionTo("yx"))
    world = CoordinateSystem.fromkeys("yx")._as_ref("world")
    scene_transform = TranslationTransform(
        translation=(10, 20),
        source=multiscale._as_ref("preview"),
        target=world,
    )
    scene = Scene(TransformGraph([scene_transform], system_refs=(world,)), _multiscale_paths={"multiscale": multiscale})

    path = scene._transforms_between((multiscale, "preview"), "world", include_children=True)

    assert path == [scene_transform]

    full_edges = scene._full_graph.transforms  # Porting the child's transform should not trip any errors
    ported_projection = ProjectAxisTransform(
        drops=(0,), source=multiscale._as_ref_to_intrinsic(), target=multiscale._as_ref("preview")
    )
    assert full_edges == (scene_transform, ported_projection)


@pytest.mark.parametrize(
    "key",
    [
        (1, "name"),
        ("not a multiscale", "name"),
        ((_multiscale(y=2, x=3), 5), "name"),  # non-string system name in (ms, name) tuple
    ],
)
def test_transforms_between_rejects_malformed_multiscale_system_key(key):
    scene = Scene._from_graph_edges([], multiscale_paths={})

    with pytest.raises(TypeError, match=r"must be tuple\(multiscale, system_name\)"):
        scene._transforms_between(key, "world")  # type: ignore[arg-type]


def test_multiscale_paths_is_read_only():
    a, b = _multiscale(y=2, x=3), _multiscale(y=2, x=3)
    scene = Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="tiles/a", b_path="tiles/b")
    with pytest.raises(TypeError):
        scene.multiscale_paths["other"] = a  # type: ignore[index]
    assert scene.multiscale_paths == {"tiles/a": a, "tiles/b": b}
    assert scene.multiscale_paths["tiles/a"] is a
    assert scene.multiscale_paths["tiles/b"] is b


@pytest.mark.parametrize("resolve_separately", [False, True])
def test_with_resolved_rejects_same_multiscale_for_two_paths(resolve_separately):
    ms = _multiscale(y=2, x=3)
    object.__setattr__(ms._intrinsic_ref, "name", "physical")
    world = {"name": "world", "axes": [{"name": "y"}, {"name": "x"}]}
    scene = Scene.from_ome_zarr(
        {
            "coordinateSystems": [world],
            "coordinateTransformations": [
                {
                    "type": "translation",
                    "input": {"path": path, "name": "physical"},
                    "output": {"name": "world"},
                    "translation": [0, 0],
                }
                for path in ("tile_0", "tile_1")
            ],
        }
    )

    if resolve_separately:
        scene = scene.with_resolved({"tile_0": ms})  # Just one should work
    with pytest.raises(ValueError, match="Received two paths for one instance: 'tile_0' and 'tile_1'"):
        scene.with_resolved({"tile_0": ms, "tile_1": ms})


class TestMultiscalesProperty:
    def test_lists_multiscales_in_order_of_appearance(self):
        tiles = [_multiscale(y=2, x=2), _multiscale(y=3, x=3), _multiscale(y=4, x=4)]
        stage = CoordinateSystem.fromkeys("yx")._as_ref("stage")

        scene = Scene._from_graph_edges(
            [(tile, IdentityTransform(), stage) for tile in tiles],
            multiscale_paths={f"tile_{i}": tile for i, tile in enumerate(tiles)},
        )

        assert len(scene.multiscales) == 3
        assert all(found is tile for found, tile in zip(scene.multiscales, tiles))

    def test_lists_multiscales_that_look_alike_separately(self):
        tiles = [_multiscale(y=2, x=2), _multiscale(y=2, x=2)]
        assert tiles[0] == tiles[1]
        stage = CoordinateSystem.fromkeys("yx")._as_ref("stage")

        scene = Scene._from_graph_edges(
            [(tile, IdentityTransform(), stage) for tile in tiles],
            multiscale_paths={f"tile_{i}": tile for i, tile in enumerate(tiles)},
        )

        assert len(scene.multiscales) == 2

    def test_does_not_duplicate_multiply_referenced_instances(self):
        volume = _multiscale(z=2, y=3, x=4).with_coordinate_system("preview", reached_by=ProjectionTo("yx"))
        stage = CoordinateSystem.fromkeys("yx")._as_ref("stage")

        scene = Scene._from_graph_edges(
            [
                (volume._as_ref_to_intrinsic(), ProjectAxisTransform(drops=(0,)), stage),
                (volume._as_ref("preview"), IdentityTransform(), stage),
            ],
            multiscale_paths={"volume": volume},
        )

        assert len(scene.multiscales) == 1
        assert scene.multiscales[0] is volume

    def test_excludes_unresolved_multiscales(self):
        tile = _multiscale(y=2, x=2)
        stage = CoordinateSystem.fromkeys("yx")._as_ref("stage")
        original = Scene._from_graph_edges([(tile, IdentityTransform(), stage)], multiscale_paths={"tile": tile})
        read_back = Scene.from_ome_zarr(original.to_ome_zarr(version="0.6"))

        assert read_back.multiscales == ()
        assert read_back.with_resolved({"tile": tile}).multiscales == (tile,)


@pytest.fixture()
def unit_validation_mock(monkeypatch):
    import clearscale._scene as module

    validator = mock.Mock(wraps=module.require_consistent_axis_properties)
    monkeypatch.setattr(module, "require_consistent_axis_properties", validator)
    return validator


class TestFromSharedCoordinateSystem:
    @staticmethod
    def _system_ome_axes(scene: Scene, name: str):
        system = next(ref for ref in scene._internal_graph.all_system_refs if ref.name == name)
        return system.owner

    def test_connects_each_multiscale_to_the_shared_system(self):
        tile1 = _multiscale(y=2, x=3)
        tile2 = _multiscale(y=2, x=3)

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[
                # Accepts both the Scene.Connection NamedTuple helper and an equivalent bare tuple
                Scene.Connection(tile1, to_shared=Translation(y=1.0, x=2.0), path="tile1"),
                (tile2, Affine.from_factor(Factor(y=0.5, x=0.5)), "tile2"),
            ],
        )

        path1 = scene._transforms_between(tile1, "stage")
        path2 = scene._transforms_between(tile2, "stage")
        assert path1 is not None and path2 is not None
        assert path1[0].unbound() == TranslationTransform((1.0, 2.0)), "relations preserve the coordinate direction"
        assert path2[0].unbound() == ScaleTransform((0.5, 0.5))
        assert path1[0].source == tile1._as_ref_to_intrinsic()
        assert path1[0].target == path2[0].target
        assert len(scene._transforms_between(tile1, tile2) or []) == 2
        assert scene.is_fully_resolved

    def test_same_space_relation_is_identity_transform(self):
        tile = _multiscale(y=2, x=3)

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=[(tile, SameSpace(), "tile")]
        )

        path = scene._transforms_between(tile, "stage")
        assert path is not None and path[0].unbound() == IdentityTransform()

    def test_connection_and_plain_tuples_are_equivalent(self):
        tile1 = _multiscale(y=2, x=3)
        tile2 = _multiscale(y=2, x=3)
        relations = [Translation(y=1.0, x=2.0), Translation(y=-1.0, x=0.5)]

        from_named = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[
                Scene.Connection(tile1, relations[0], path="tile1"),
                Scene.Connection(tile2, relations[1], path="tile2"),
            ],
        )
        from_plain = Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=[(tile1, relations[0], "tile1"), (tile2, relations[1], "tile2")]
        )

        assert from_named == from_plain

    def test_accepts_one_shot_iterables(self):
        tile1 = _multiscale(y=2, x=3)
        tile2 = _multiscale(y=2, x=3)
        connections = [(tile1, SameSpace(), "tile1"), (tile2, Translation(y=1.0, x=2.0), "tile2")]

        from_generator = Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=(connection for connection in connections)
        )

        assert from_generator == Scene.from_shared_coordinate_system(coordinate_system="stage", connections=connections)

    def test_axis_properties_are_inherited_from_the_connected_multiscales(self):
        tile1 = _multiscale(unit=Unit(y="micrometer", x="micrometer"), y=2, x=3)
        tile2 = _multiscale(y=2, x=3)  # blank unit, compatible

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(tile1, SameSpace(), "tile1"), (tile2, Translation(y=1.0, x=0.0), "tile2")],
        )

        assert self._system_ome_axes(scene, "stage") == {
            "y": ome_zarr.Axis(name="y", type="space", unit="micrometer"),
            "x": ome_zarr.Axis(name="x", type="space", unit="micrometer"),
        }

    def test_accepts_mismatching_units_with_explicit_target_unit_and_converting_affine_for_mismatches(self):
        first_unit = Unit(y="micrometer", x="um")
        converted_unit = Unit(y="millimeter", x="mm")
        tile1 = _multiscale(unit=first_unit, y=2, x=3)
        tile2 = _multiscale(unit=converted_unit, y=2, x=3)

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[
                (tile1, SameSpace(), "tile1"),
                (tile2, Affine.from_unit_conversion(converted_unit, first_unit), "tile2"),
            ],
            unit=first_unit,
        )

        assert self._system_ome_axes(scene, "stage") == {
            "y": ome_zarr.Axis(name="y", type="space", unit="micrometer"),
            "x": ome_zarr.Axis(name="x", type="space", unit="um"),
        }

    def test_explicit_unit_overrides_inherited_one(self):
        tile = _multiscale(unit=Unit(y="micrometer", x="micrometer"), y=2, x=3)

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[
                (
                    tile,
                    Affine.from_unit_conversion(
                        source_unit=Unit(y="micrometer", x="micrometer"),
                        target_unit=Unit(y="millimeter", x="millimeter"),
                    ),
                    "tile",
                )
            ],
            unit=Unit(y="millimeter", x="millimeter"),
        )

        assert self._system_ome_axes(scene, "stage").get_unit() == Unit(y="millimeter", x="millimeter")

    def test_axes_follow_the_relations(self):
        tile = _multiscale(y=2, x=3)

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(tile, [ProjectionTo("zyx"), Translation(z=0.0, y=2.0, x=2.0)], "tile")],
        )

        axes = self._system_ome_axes(scene, "stage")
        assert axes.axes == ("z", "y", "x")
        assert axes["z"].type == "space", "inserted axes get their standard type inferred"
        path = scene._transforms_between(tile, "stage")
        assert path is not None and len(path) == 1, "the 2D multiscale can reach the 3D system"

    def test_can_connect_other_coordinate_systems_of_a_multiscale(self):
        volume = _multiscale(z=2, y=3, x=4).with_coordinate_system("preview", reached_by=ProjectionTo("yx"))
        flat = _multiscale(y=3, x=4)

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[((volume, "preview"), Translation(y=1.0, x=1.0), "volume"), (flat, SameSpace(), "flat")],
        )

        path = scene._transforms_between((volume, "preview"), "stage")
        assert path is not None and path[0].source == volume._as_ref("preview")
        assert self._system_ome_axes(scene, "stage").axes == ("y", "x")
        assert scene.multiscale_paths["volume"] is volume
        assert scene.multiscale_paths["flat"] is flat

    def test_same_multiscale_can_connect_via_different_systems(self):
        volume = _multiscale(z=2, y=3, x=4).with_coordinate_system("preview", reached_by=ProjectionTo("yx"))

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(volume, ProjectionTo("yx"), "volume"), ((volume, "preview"), SameSpace(), "volume")],
        )

        assert len(scene._internal_graph.transforms) == 2

    def test_rejects_same_coordinate_system_twice(self):
        tile = _multiscale(y=2, x=3)

        with pytest.raises(
            ValueError, match=r"connections\[1\] selects the same coordinate system as connections\[0\]"
        ):
            Scene.from_shared_coordinate_system(
                coordinate_system="stage", connections=[(tile, SameSpace(), "tile"), (tile, SameSpace(), "tile")]
            )

    def test_rejects_connections_reaching_different_axes(self):
        volume = _multiscale(z=2, y=3, x=4)
        flat = _multiscale(y=3, x=4)

        with pytest.raises(ValueError, match=r"connections\[0\] reaches .*z.*connections\[1\] reaches .*y.*x"):
            Scene.from_shared_coordinate_system(
                coordinate_system="stage", connections=[(volume, SameSpace(), "volume"), (flat, SameSpace(), "flat")]
            )

    def test_rejects_conflicting_axis_properties(self):
        um = _multiscale(unit=Unit(y="micrometer", x="micrometer"), y=2, x=3)
        mm = _multiscale(unit=Unit(y="millimeter", x="millimeter"), y=2, x=3)

        with pytest.raises(ValueError, match="Conflicting 'unit'"):
            Scene.from_shared_coordinate_system(
                coordinate_system="stage", connections=[(um, SameSpace(), "um"), (mm, SameSpace(), "mm")]
            )

    def test_unit_of_shared_system_comes_from_unscaled_connections_only(self):
        """
        A connection through a scaling Affine says nothing about the unit of the shared system on its own: Its source
        is in the unit that the Affine converts *from*. The unscaled connection does state it, so there is no conflict.
        (That the Affine converts correctly is not this check's business.)
        """
        first_unit = Unit(y="micrometer", x="um")
        converted_unit = Unit(y="millimeter", x="mm")
        um = _multiscale(unit=first_unit, y=2, x=3)
        mm = _multiscale(unit=converted_unit, y=2, x=3)

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(um, SameSpace(), "um"), (mm, Affine.from_unit_conversion(converted_unit, first_unit), "mm")],
        )

        assert ome_zarr.Axes(self._system_ome_axes(scene, "stage")).get_unit() == first_unit

    def test_shared_system_has_no_unit_if_all_connections_scale(self):
        """Nothing says what unit all of the connections convert to: That is only known to Affine.from_unit_conversion."""
        mm = _multiscale(unit=Unit(y="millimeter", x="mm"), y=2, x=3)
        cm = _multiscale(unit=Unit(y="centimeter", x="cm"), y=2, x=3)

        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[
                (mm, Affine.from_factor({"y": 1000, "x": 1000}), "mm"),
                (cm, Affine.from_factor({"y": 10000, "x": 10000}), "cm"),
            ],
        )

        assert ome_zarr.Axes(self._system_ome_axes(scene, "stage")).get_unit() == Unit(y="", x="")

    @pytest.mark.parametrize("properties", [{"unit": {"x": "nm"}}, {"ome_zarr_axes": {"x": ome_zarr.Axis(unit="nm")}}])
    def test_explicit_target_unit_does_not_hide_missing_conversion(self, properties):
        converted = _multiscale(unit=Unit(x="um"), y=4, x=4)
        unconverted = _multiscale(unit=Unit(x="um"), y=4, x=4)
        with pytest.raises(ValueError, match=r"connections\[1\] and coordinate system 'stage'.*no relation converts"):
            Scene.from_shared_coordinate_system(
                coordinate_system="stage",
                connections=[
                    (converted, Affine.from_factor({"y": 1, "x": 1000}), "converted"),
                    (unconverted, SameSpace(), "unconverted"),
                ],
                **properties,
            )

    def test_validates_each_selected_source_against_final_merged_properties(self, unit_validation_mock):
        blank = _multiscale(y=4, x=4)
        specified = _multiscale(unit=Unit(x="um"), y=4, x=4).with_coordinate_system(
            "selected", reached_by=Affine.from_factor({"y": 1, "x": 1000}), unit={"x": "nm"}
        )
        steps = [Translation(y=0, x=1), Translation(y=0, x=2)]
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(blank, SameSpace(), "blank"), ((specified, "selected"), steps, "specified")],
        )
        shared = ome_zarr.Axes(self._system_ome_axes(scene, "stage"))
        assert shared["x"].unit == "nm"
        assert unit_validation_mock.call_args_list == [
            mock.call(
                blank.ome_zarr_axes,
                shared,
                SameSpace(),
                source_label="connections[0]",
                target_label="coordinate system 'stage'",
            ),
            mock.call(
                specified.coordinate_system_ome_zarr_axes("selected"),
                shared,
                SpatialRelationSequence(tuple(steps)),
                source_label="connections[1]",
                target_label="coordinate system 'stage'",
            ),
        ]

    def test_reports_relations_that_cannot_be_applied(self):
        tile = _multiscale(y=2, x=3)

        with pytest.raises(ValueError, match=r"connections\[0\] cannot be applied to axes \('y', 'x'\)"):
            Scene.from_shared_coordinate_system(
                coordinate_system="stage", connections=[(tile, PermutationTo("zyx"), "tile")]
            )

    def test_rejects_unknown_system_name(self):
        tile = _multiscale(y=2, x=3)

        with pytest.raises(ValueError, match="does not specify a coordinate system named: 'nope'"):
            Scene.from_shared_coordinate_system(
                coordinate_system="stage", connections=[((tile, "nope"), SameSpace(), "tile")]
            )

    @pytest.mark.parametrize("name", ["", None, 5])
    def test_rejects_invalid_shared_system_name(self, name):
        with pytest.raises(ValueError, match="non-empty string"):
            Scene.from_shared_coordinate_system(
                coordinate_system=name, connections=[(_multiscale(y=2, x=3), SameSpace(), "tile")]  # type: ignore[arg-type]
            )

    def test_rejects_no_connections(self):
        with pytest.raises(ValueError, match="at least one connection"):
            Scene.from_shared_coordinate_system(coordinate_system="stage", connections=[])

    @pytest.mark.parametrize(
        "entry",
        [
            _multiscale(y=2, x=3),
            (_multiscale(y=2, x=3),),
            (_multiscale(y=2, x=3), SameSpace()),
            (_multiscale(y=2, x=3), SameSpace(), "tile", None),
        ],
    )
    def test_rejects_malformed_connections(self, entry):
        with pytest.raises(TypeError, match="must be a Scene.Connection or a"):
            Scene.from_shared_coordinate_system(coordinate_system="stage", connections=[entry])  # type: ignore[list-item]

    @pytest.mark.parametrize("named_source", [False, True])
    def test_accepts_different_systems_of_one_instance_at_same_path(self, named_source):
        ms = _multiscale(y=2, x=3).with_coordinate_system("first").with_coordinate_system("second")
        source = (ms, "first") if named_source else ms
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(source, SameSpace(), "tile"), ((ms, "second"), SameSpace(), "tile")],
        )
        assert scene.multiscale_paths == {"tile": ms}
        assert len(scene._internal_graph.transforms) == 2

    @pytest.mark.parametrize("named_source", [False, True])
    def test_rejects_same_instance_at_two_paths(self, named_source):
        ms = _multiscale(y=2, x=3).with_coordinate_system("first").with_coordinate_system("second")
        source = (ms, "first") if named_source else ms
        with pytest.raises(ValueError, match="Received two paths for one instance: 'a' and 'b'"):
            Scene.from_shared_coordinate_system(
                coordinate_system="stage", connections=[(source, SameSpace(), "a"), ((ms, "second"), SameSpace(), "b")]
            )

    @pytest.mark.parametrize("equal_multiscales", [False, True])
    def test_rejects_same_path_for_different_instances(self, equal_multiscales):
        a = _multiscale(y=2, x=3)
        b = a.copy() if equal_multiscales else _multiscale(y=4, x=5)
        with pytest.raises(ValueError, match="Path 'tile' is already used by another Multiscale"):
            Scene.from_shared_coordinate_system(
                coordinate_system="stage", connections=[(a, SameSpace(), "tile"), (b, SameSpace(), "tile")]
            )

    @pytest.mark.parametrize("path", ["", None, 3, []])
    def test_rejects_non_string_or_empty_paths(self, path):
        with pytest.raises(ValueError, match="non-empty strings"):
            Scene.from_shared_coordinate_system(
                coordinate_system="stage", connections=[(_multiscale(y=2, x=3), SameSpace(), path)]
            )


class TestSceneEquality:
    def test_includes_paths(self):
        a, b = _multiscale(y=2, x=2), _multiscale(y=3, x=3)
        first = Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="a", b_path="b")
        second = Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="tiles/0", b_path="tiles/1")
        assert first != second
        assert first == Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="a", b_path="b")

    def test_differs_if_equal_multiscales_at_different_paths_are_transformed_differently(self):
        a, b = _multiscale(y=2, x=2), _multiscale(y=2, x=2)
        assert a == b
        connect = lambda *offsets: Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(ms, Translation(y=0.0, x=x), f"tile_{i}") for i, (ms, x) in enumerate(zip((a, b), offsets))],
        )

        assert connect(0.0, 4.0) != connect(4.0, 0.0), "tile_0 is written with a different transform"
        assert connect(0.0, 4.0) == connect(0.0, 4.0)

    def test_scenes_read_from_ome_zarr_differing_only_by_path_stay_different_when_resolved(self):
        tile = _multiscale(y=2, x=2)
        connect = lambda path: Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=[(tile, Translation(y=0.0, x=1.0), path)]
        )
        first, second = (Scene.from_ome_zarr(connect(path).to_ome_zarr(version="0.6")) for path in ("tile", "other"))
        assert first != second, "unresolved: the refs contain the paths"

        assert first.with_resolved({"tile": tile}) != second.with_resolved({"other": tile})

    @staticmethod
    def _stitched(*tiles: Multiscale, name: str = "stage", **kwargs) -> Scene:
        return Scene.from_shared_coordinate_system(
            coordinate_system=name,
            connections=[(tile, Translation(y=0.0, x=4.0 * i), f"tile_{i}") for i, tile in enumerate(tiles)],
            **kwargs,
        )

    def test_scenes_built_alike_from_the_same_multiscales_are_equal(self):
        tiles = [_multiscale(y=2, x=2), _multiscale(y=2, x=2)]

        assert self._stitched(*tiles) == self._stitched(*tiles)
        assert hash(self._stitched(*tiles)) == hash(self._stitched(*tiles))

    def test_equal_multiscales_are_interchangeable_despite_different_intrinsic_names(self):
        first = [_multiscale(y=2, x=2), _multiscale(y=2, x=2)]
        second = [_multiscale(y=2, x=2), _multiscale(y=2, x=2)]
        assert first[0]._intrinsic_ref.name != second[0]._intrinsic_ref.name

        assert self._stitched(*first) == self._stitched(*second)
        assert hash(self._stitched(*first)) == hash(self._stitched(*second))

    def test_differs_by_transform_system_name_and_axis_properties(self):
        tiles = [_multiscale(y=2, x=2), _multiscale(y=2, x=2)]
        scene = self._stitched(*tiles)

        shifted = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[
                (tiles[0], Translation(y=0.0, x=0.0), "tile_0"),
                (tiles[1], Translation(y=0.0, x=5.0), "tile_1"),
            ],
        )
        assert scene != shifted
        assert scene != self._stitched(*tiles, name="world")
        assert scene != self._stitched(*tiles, unit=Unit(y="micrometer", x="micrometer"))

    def test_differs_by_multiscale_content(self):
        assert self._stitched(_multiscale(y=2, x=2)) != self._stitched(_multiscale(y=3, x=2))

    def test_differs_by_number_of_equal_multiscales(self):
        connect = lambda n: Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=[(_multiscale(y=2, x=2), SameSpace(), f"tile_{i}") for i in range(n)]
        )

        assert connect(1) != connect(2)
        assert connect(2) == connect(2)

    def test_interchanging_equal_multiscales_gives_equal_scene(self):
        a, b = _multiscale(y=2, x=2), _multiscale(y=2, x=2)

        assert self._stitched(a, b) == self._stitched(b, a)

    def test_ignores_connection_order(self):
        a, b = _multiscale(y=2, x=2), _multiscale(y=3, x=2)
        connect = lambda *connections: Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=connections
        )

        assert connect((a, SameSpace(), "a"), (b, Translation(y=1.0, x=0.0), "b")) == connect(
            (b, Translation(y=1.0, x=0.0), "b"), (a, SameSpace(), "a")
        )

    def test_not_equal_to_other_types(self):
        assert self._stitched(_multiscale(y=2, x=2)) != "stage"

    def test_survives_ome_zarr_round_trip(self):
        tiles = [_multiscale(unit=Unit(y="micrometer", x="micrometer"), y=2, x=2), _multiscale(y=2, x=2)]
        paths = {"tile_0": tiles[0], "tile_1": tiles[1]}
        scene = self._stitched(*tiles)

        read_back = Scene.from_ome_zarr(scene.to_ome_zarr(version="0.6"))

        assert read_back != scene, "unresolved: refs are placeholders for the Multiscales"
        assert read_back.with_resolved(paths) == scene


class TestFromMultiscalePair:
    def test_connects_a_to_b(self):
        raw = _multiscale(y=4, x=4)
        atlas = _multiscale(y=4, x=4)

        scene = Scene.from_multiscale_pair(a=raw, b=atlas, a_to_b=Translation(y=1.0, x=2.0), a_path="a", b_path="b")

        path = scene._transforms_between(raw, atlas)
        assert path is not None and len(path) == 1
        assert path[0].unbound() == TranslationTransform((1.0, 2.0)), "relations preserve the coordinate direction"
        assert path[0].source == raw._as_ref_to_intrinsic()
        assert path[0].target == atlas._as_ref_to_intrinsic()
        inverse = scene._transforms_between(atlas, raw)
        assert inverse is not None and inverse[0].unbound() == TranslationTransform((-1.0, -2.0))
        assert scene.is_fully_resolved

    def test_same_space_relation_is_identity_transform(self):
        raw = _multiscale(y=4, x=4)
        atlas = _multiscale(y=4, x=4)

        scene = Scene.from_multiscale_pair(a=raw, b=atlas, a_to_b=SameSpace(), a_path="a", b_path="b")

        path = scene._transforms_between(raw, atlas)
        assert path is not None and path[0].unbound() == IdentityTransform()

    def test_relation_chains_are_applied_in_order(self):
        volume = _multiscale(z=2, y=4, x=4)
        flat = _multiscale(y=2, x=2)

        scene = Scene.from_multiscale_pair(
            a=volume,
            b=flat,
            a_to_b=[ProjectionTo("yx"), Affine.from_factor(Factor(y=0.5, x=0.5)), Translation(y=1.0, x=1.0)],
            a_path="a",
            b_path="b",
        )

        path = scene._transforms_between(volume, flat)
        assert path is not None and len(path) == 1

    def test_dropping_axes_cannot_be_traversed_backwards(self):
        volume = _multiscale(z=2, y=4, x=4)
        flat = _multiscale(y=4, x=4)

        scene = Scene.from_multiscale_pair(a=volume, b=flat, a_to_b=ProjectionTo("yx"), a_path="a", b_path="b")

        assert scene._transforms_between(volume, flat) is not None
        assert scene._transforms_between(flat, volume) is None

    def test_inserting_axes_can_be_traversed_backwards(self):
        flat = _multiscale(y=4, x=4)
        volume = _multiscale(z=2, y=4, x=4)

        scene = Scene.from_multiscale_pair(a=flat, b=volume, a_to_b=ProjectionTo("zyx"), a_path="a", b_path="b")

        assert scene._transforms_between(flat, volume) is not None
        assert scene._transforms_between(volume, flat) is not None

    def test_can_relate_other_coordinate_systems_of_the_multiscales(self):
        volume = _multiscale(z=2, y=3, x=4).with_coordinate_system("preview", reached_by=ProjectionTo("yx"))
        flat = _multiscale(y=3, x=4).with_coordinate_system("shifted", reached_by=Translation(y=1.0, x=1.0))

        scene = Scene.from_multiscale_pair(
            a=(volume, "preview"), b=(flat, "shifted"), a_to_b=SameSpace(), a_path="a", b_path="b"
        )

        path = scene._transforms_between((volume, "preview"), (flat, "shifted"))
        assert path is not None and len(path) == 1
        assert path[0].source == volume._as_ref("preview") and path[0].target == flat._as_ref("shifted")
        assert scene.multiscale_paths["a"] is volume
        assert scene.multiscale_paths["b"] is flat
        assert scene._transforms_between(volume, flat) is None, "intrinsic systems are not connected"
        children = scene._transforms_between(volume, flat, include_children=True)
        assert children is not None and len(children) == 3, "connected through the multiscales' own graphs"

    def test_rejects_relation_not_producing_axes_of_b(self):
        volume = _multiscale(z=2, y=4, x=4)
        flat = _multiscale(y=4, x=4)

        with pytest.raises(ValueError, match=r"produces \('z', 'y', 'x'\), but `b` has axes \('y', 'x'\)"):
            Scene.from_multiscale_pair(a=volume, b=flat, a_to_b=SameSpace(), a_path="a", b_path="b")

    def test_rejects_unit_mismatch_without_conversion(self):
        a = _multiscale(unit=Unit(x="um"), y=4, x=4)
        b = _multiscale(unit=Unit(x="nm"), y=4, x=4)
        with pytest.raises(ValueError, match=r"units of `a` and `b` differ.*no relation converts"):
            Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="a", b_path="b")

    def test_forwards_selected_systems_and_normalized_relation_to_unit_validator(self, unit_validation_mock):
        a = _multiscale(unit=Unit(x="um"), y=4, x=4).with_coordinate_system(
            "selected", reached_by=Affine.from_factor({"y": 1, "x": 1000}), unit={"x": "nm"}
        )
        b = _multiscale(unit=Unit(x="um"), y=4, x=4).with_coordinate_system(
            "selected", reached_by=Affine.from_factor({"y": 1, "x": 0.001}), unit={"x": "mm"}
        )
        steps = [Translation(y=0, x=1), Affine.from_factor({"y": 1, "x": 0.000001})]
        Scene.from_multiscale_pair(a=(a, "selected"), b=(b, "selected"), a_to_b=steps, a_path="a", b_path="b")
        unit_validation_mock.assert_called_once_with(
            a.coordinate_system_ome_zarr_axes("selected"),
            b.coordinate_system_ome_zarr_axes("selected"),
            SpatialRelationSequence(tuple(steps)),
            source_label="`a`",
            target_label="`b`",
        )

    def test_reports_relations_that_cannot_be_applied(self):
        with pytest.raises(ValueError, match=r"`a_to_b` cannot be applied to the axes of `a` \('y', 'x'\)"):
            Scene.from_multiscale_pair(
                a=_multiscale(y=2, x=2),
                b=_multiscale(z=2, y=2, x=2),
                a_to_b=PermutationTo("zyx"),
                a_path="a",
                b_path="b",
            )

    def test_rejects_relating_a_multiscale_to_itself(self):
        multiscale = _multiscale(z=2, y=3, x=4).with_coordinate_system("preview", reached_by=ProjectionTo("yx"))

        with pytest.raises(ValueError, match="same Multiscale"):
            Scene.from_multiscale_pair(
                a=multiscale, b=(multiscale, "preview"), a_to_b=ProjectionTo("yx"), a_path="a", b_path="b"
            )

    def test_accepts_equal_but_distinct_multiscales(self):
        scene = Scene.from_multiscale_pair(
            a=_multiscale(y=2, x=2), b=_multiscale(y=2, x=2), a_to_b=SameSpace(), a_path="a", b_path="b"
        )

        assert len(scene._internal_graph.transforms) == 1

    def test_rejects_unknown_system_name_and_malformed_keys(self):
        tile = _multiscale(y=2, x=2)

        with pytest.raises(ValueError, match="does not specify a coordinate system named: 'nope'"):
            Scene.from_multiscale_pair(
                a=(tile, "nope"), b=_multiscale(y=2, x=2), a_to_b=SameSpace(), a_path="a", b_path="b"
            )
        with pytest.raises(TypeError, match="Expected a Multiscale"):
            Scene.from_multiscale_pair(a="stage", b=tile, a_to_b=SameSpace(), a_path="a", b_path="b")  # type: ignore[arg-type]

    def test_equality_depends_on_direction_and_relation(self):
        a, b = _multiscale(y=2, x=2), _multiscale(y=3, x=3)
        scene = Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="a", b_path="b")

        assert scene == Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="a", b_path="b")
        assert scene != Scene.from_multiscale_pair(a=b, b=a, a_to_b=SameSpace(), a_path="a", b_path="b")
        assert scene != Scene.from_multiscale_pair(a=a, b=b, a_to_b=Translation(y=1.0, x=0.0), a_path="a", b_path="b")

    @pytest.mark.parametrize("equal_multiscales", [False, True])
    def test_rejects_same_path_for_different_instances(self, equal_multiscales):
        a = _multiscale(y=2, x=3)
        b = a.copy() if equal_multiscales else _multiscale(y=4, x=5)
        with pytest.raises(ValueError, match="Path 'tile' is already used by another Multiscale"):
            Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="tile", b_path="tile")

    @pytest.mark.parametrize("path", ["", None, 3, []])
    @pytest.mark.parametrize("parameter", ["a_path", "b_path"])
    def test_rejects_non_string_or_empty_paths(self, path, parameter):
        paths = {"a_path": "a", "b_path": "b", parameter: path}
        with pytest.raises(ValueError, match="non-empty strings"):
            Scene.from_multiscale_pair(a=_multiscale(y=2, x=3), b=_multiscale(y=2, x=3), a_to_b=SameSpace(), **paths)


class TestRelationBetween:
    @pytest.mark.parametrize(
        ("relation", "a_axes", "b_axes"),
        [
            pytest.param(Affine.from_factor(Factor(y=0.5, x=0.25)), dict(y=8, x=8), dict(y=4, x=2), id="scale"),
            pytest.param(Translation(y=1.5, x=-2.0), dict(y=4, x=4), dict(y=4, x=4), id="translation"),
            pytest.param(PermutationTo("xy"), dict(y=4, x=4), dict(x=4, y=4), id="permutation"),
            pytest.param(ProjectionTo("yx"), dict(z=2, y=4, x=4), dict(y=4, x=4), id="drop axis"),
            pytest.param(ProjectionTo("zyx"), dict(y=4, x=4), dict(z=1, y=4, x=4), id="insert axis"),
        ],
    )
    def test_returns_the_relation_given_to_from_multiscale_pair(self, relation, a_axes, b_axes):
        a, b = _multiscale(**a_axes), _multiscale(**b_axes)
        scene = Scene.from_multiscale_pair(a=a, b=b, a_to_b=relation, a_path="a", b_path="b")
        expected = _shifted(**relation) if isinstance(relation, Translation) else relation

        assert scene.relation_from(a, to=b) == expected

    def test_reverse_direction_is_the_inverse_relation(self):
        a, b = _multiscale(y=8, x=8), _multiscale(y=4, x=4)
        scene = Scene.from_multiscale_pair(
            a=a,
            b=b,
            a_to_b=[Affine.from_factor(Factor(y=0.5, x=0.5)), Translation(y=1.0, x=3.0)],
            a_path="a",
            b_path="b",
        )

        assert scene.relation_from(a, to=b) == _scaled_and_shifted(dict(y=0.5, x=0.5), dict(y=1.0, x=3.0))
        # Canonical form always puts the scaling first, so the sequence inverted, in canonical form,
        # has the translation rescaled, and the single Affine contains both
        assert scene.relation_from(b, to=a) == _scaled_and_shifted(dict(y=2.0, x=2.0), dict(y=-2.0, x=-6.0))

    def test_returns_relation_from_shared_coordinate_system(self):
        tile1, tile2 = _multiscale(y=2, x=2), _multiscale(y=2, x=2)
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(tile1, SameSpace(), "tile1"), (tile2, Translation(y=0.0, x=-4.0), "tile2")],
        )

        assert scene.relation_from(tile2, to="stage") == _shifted(y=0.0, x=-4.0)
        assert scene.relation_from("stage", to=tile2) == _shifted(y=0.0, x=4.0)
        assert scene.relation_from(tile1, to=tile2) == _shifted(y=0.0, x=4.0)

    def test_can_select_other_coordinate_systems_of_multiscales(self):
        volume = _multiscale(z=2, y=4, x=4).with_coordinate_system("preview", reached_by=ProjectionTo("yx"))
        flat = _multiscale(y=4, x=4)
        scene = Scene.from_multiscale_pair(
            a=(volume, "preview"), b=flat, a_to_b=Translation(y=1.0, x=1.0), a_path="a", b_path="b"
        )

        assert scene.relation_from((volume, "preview"), to=flat) == _shifted(y=1.0, x=1.0)
        assert scene.relation_from(volume, to=flat) == SpatialRelationSequence(
            (ProjectionTo("yx"), _shifted(y=1.0, x=1.0))
        ), "should follow connections within child Multiscales"

    def test_returns_same_space_for_the_same_space(self):
        a, b = _multiscale(y=2, x=2), _multiscale(y=2, x=2)
        scene = Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="a", b_path="b")

        assert scene.relation_from(a, to=b) == SameSpace()
        assert scene.relation_from(a, to=a) == SameSpace()

    def test_dropped_axes_can_only_be_traced_forwards(self):
        volume, flat = _multiscale(z=2, y=4, x=4), _multiscale(y=4, x=4)
        scene = Scene.from_multiscale_pair(a=volume, b=flat, a_to_b=ProjectionTo("yx"), a_path="a", b_path="b")

        assert scene.relation_from(volume, to=flat) == ProjectionTo("yx")
        assert scene.relation_from(flat, to=volume) is None

    def test_rejects_multiscales_that_are_not_in_the_scene(self):
        a = _multiscale(y=2, x=2)
        stranger = _multiscale(y=2, x=2).with_coordinate_system("world")
        scene = Scene.from_shared_coordinate_system(coordinate_system="stage", connections=[(a, SameSpace(), "a")])

        for key in (stranger, (stranger, "world")):
            with pytest.raises(ValueError, match="does not contain the selected Multiscale"):
                scene.relation_from(a, to=key)
            with pytest.raises(ValueError, match="does not contain the selected Multiscale"):
                scene.relation_from(key, to="stage")

    def test_rejects_copies_of_the_scenes_multiscales(self):
        a, b = _multiscale(y=2, x=2), _multiscale(y=2, x=2)
        scene = Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="a", b_path="b")

        assert a.copy() == a, "equal, but not the instance that the Scene knows"
        with pytest.raises(ValueError, match="matched by identity"):
            scene.relation_from(a.copy(), to=b)
        assert scene.relation_from(a, to=b) == SameSpace()

    def test_rejects_unknown_spaces(self):
        a = _multiscale(y=2, x=2)
        scene = Scene.from_shared_coordinate_system(coordinate_system="stage", connections=[(a, SameSpace(), "a")])

        with pytest.raises(ValueError, match="no coordinate system matching 'nowhere'"):
            scene.relation_from(a, to="nowhere")

    def test_requires_resolved_spaces_and_works_after_resolving(self):
        tiles = [_multiscale(y=2, x=2), _multiscale(y=2, x=2)]
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(tiles[0], SameSpace(), "tile_0"), (tiles[1], Translation(y=0.0, x=-4.0), "tile_1")],
        )
        paths = {"tile_0": tiles[0], "tile_1": tiles[1]}
        unresolved = Scene.from_ome_zarr(scene.to_ome_zarr(version="0.6"))
        name_of_unresolved_multiscale = tiles[1]._intrinsic_ref.name

        with pytest.raises(ValueError, match="not resolved yet"):
            unresolved.relation_from(name_of_unresolved_multiscale, to="stage")
        assert unresolved.with_resolved(paths).relation_from(tiles[1], to="stage") == _shifted(y=0.0, x=-4.0)

    def test_connections_that_are_no_spatial_relation_have_no_relation(self, caplog):
        a, b = _multiscale(y=2, x=2), _multiscale(y=2, x=2)
        scene = Scene._from_graph_edges(
            [(a, CoordinatesTransform(path="coordinates"), b)], multiscale_paths={"a": a, "b": b}
        )

        with caplog.at_level(logging.DEBUG, logger="clearscale"):
            assert scene.relation_from(a, to=b) is None
        assert "CoordinatesTransform has no SpatialRelation equivalent" in caplog.text, "the reason is logged"

    def test_finds_declared_systems_that_no_transform_connects(self):
        scene = Scene.from_ome_zarr({"coordinateSystems": [{"name": "lonely", "axes": [{"name": "y"}, {"name": "x"}]}]})

        assert scene.relation_from("lonely", to="lonely") == SameSpace()
        with pytest.raises(ValueError, match="no coordinate system matching 'nowhere'"):
            scene.relation_from("lonely", to="nowhere")


class TestCoordinateSystemNames:
    def test_empty_for_multiscale_pair(self):
        a, b = _multiscale(y=2, x=2), _multiscale(y=2, x=2)
        scene = Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="a", b_path="b")

        assert scene.coordinate_system_names == ()

    def test_lists_only_scene_systems(self):
        a = _multiscale(y=2, x=2).with_coordinate_system("world")
        b = _multiscale(y=2, x=2).with_coordinate_system("world")
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=[(a, SameSpace(), "a"), ((b, "world"), SameSpace(), "b")]
        )

        assert scene.coordinate_system_names == ("stage",), "neither the multiscales' intrinsic systems nor 'world'"

    def test_lists_declared_systems_that_no_transform_connects(self):
        axes = [{"name": "y"}, {"name": "x"}]
        scene = Scene.from_ome_zarr(
            {"coordinateSystems": [{"name": "first", "axes": axes}, {"name": "second", "axes": axes}]}
        )

        assert scene.coordinate_system_names == ("first", "second")

    def test_is_available_before_and_after_resolving(self):
        tiles = [_multiscale(y=2, x=2), _multiscale(y=2, x=2)]
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(tiles[0], SameSpace(), "tile_0"), (tiles[1], Translation(y=0.0, x=-4.0), "tile_1")],
        )
        unresolved = Scene.from_ome_zarr(scene.to_ome_zarr(version="0.6"))

        assert unresolved.coordinate_system_names == ("stage",)

        resolved = unresolved.with_resolved({"tile_0": tiles[0], "tile_1": tiles[1]})
        assert resolved.coordinate_system_names == ("stage",)


class TestCoordinateSystemKeys:
    @staticmethod
    def _identities(keys: Sequence[ResolvedSystemKey]) -> List[Union[Tuple[int, str], int, str]]:
        """Multiscales compare by value, but the keys must be the instances inside the Scene."""
        return [
            (id(key[0]), key[1]) if isinstance(key, tuple) else id(key) if isinstance(key, Multiscale) else key
            for key in keys
        ]

    def test_lists_own_systems_then_each_multiscale_with_its_systems(self):
        a = _multiscale(y=2, x=2).with_coordinate_system("world").with_coordinate_system("mm")
        b = _multiscale(y=2, x=2)
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=[(a, SameSpace(), "a"), (b, Translation(y=0.0, x=2.0), "b")]
        )

        assert self._identities(scene.coordinate_system_keys) == self._identities(
            ["stage", a, (a, "world"), (a, "mm"), b]
        )

    def test_distinguishes_equal_names_in_different_multiscales(self):
        a = _multiscale(y=2, x=2).with_coordinate_system("world")
        b = _multiscale(y=2, x=2).with_coordinate_system("world")
        scene = Scene.from_multiscale_pair(a=a, b=b, a_to_b=SameSpace(), a_path="a", b_path="b")

        keys = scene.coordinate_system_keys

        assert self._identities(keys) == self._identities([a, (a, "world"), b, (b, "world")])

    def test_lists_declared_systems_that_no_transform_connects(self):
        axes = [{"name": "y"}, {"name": "x"}]
        scene = Scene.from_ome_zarr(
            {"coordinateSystems": [{"name": "first", "axes": axes}, {"name": "second", "axes": axes}]}
        )

        assert scene.coordinate_system_keys == ("first", "second")

    def test_lacks_unresolved_multiscales_until_resolved(self):
        tiles = [_multiscale(y=2, x=2), _multiscale(y=2, x=2)]
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[(tiles[0], SameSpace(), "tile_0"), (tiles[1], Translation(y=0.0, x=-4.0), "tile_1")],
        )
        unresolved = Scene.from_ome_zarr(scene.to_ome_zarr(version="0.6"))
        resolved = unresolved.with_resolved({"tile_0": tiles[0], "tile_1": tiles[1]})

        assert unresolved.coordinate_system_keys == ("stage",)
        assert self._identities(resolved.coordinate_system_keys) == self._identities(["stage", *tiles])

    def test_every_key_selects_a_space_that_relation_from_finds(self):
        a = _multiscale(y=2, x=2).with_coordinate_system("world")
        b = _multiscale(z=1, y=2, x=2).with_coordinate_system("flat", reached_by=ProjectionTo("yx"))
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=[((a, "world"), SameSpace(), "a"), ((b, "flat"), SameSpace(), "b")]
        )

        assert self._identities(scene.coordinate_system_keys) == self._identities(
            ["stage", a, (a, "world"), b, (b, "flat")]
        )
        for key in scene.coordinate_system_keys:
            assert scene.relation_from(key, to=key) == SameSpace()


class TestCoordinateSystemOmeZarrAxes:
    @staticmethod
    def _scene_with_units():
        a = _multiscale(unit=Unit(y="um", x="um"), y=2, x=2).with_coordinate_system(
            "nano", reached_by=Affine.from_factor({"y": 1000, "x": 1000}), unit={"y": "nm", "x": "nm"}
        )
        b = _multiscale(unit=Unit(y="um", x="um"), y=2, x=2)
        scene = Scene.from_shared_coordinate_system(
            coordinate_system="stage", connections=[(a, SameSpace(), "a"), (b, Translation(y=0.0, x=2.0), "b")]
        )
        return scene, a, b

    def test_returns_the_axes_of_the_scenes_own_systems(self):
        scene, a, _ = self._scene_with_units()

        assert scene.coordinate_system_ome_zarr_axes("stage") == a.ome_zarr_axes

    def test_returns_the_axes_of_multiscales_and_their_systems(self):
        scene, a, b = self._scene_with_units()

        assert scene.coordinate_system_ome_zarr_axes(a) == a.ome_zarr_axes
        assert scene.coordinate_system_ome_zarr_axes(b) == b.ome_zarr_axes
        assert scene.coordinate_system_ome_zarr_axes((a, "nano")) == a.coordinate_system_ome_zarr_axes("nano")
        assert scene.coordinate_system_ome_zarr_axes((a, "nano")) != a.ome_zarr_axes, "has its own units"

    def test_accepts_every_key_listed_by_coordinate_system_keys(self):
        scene, _, _ = self._scene_with_units()

        for key in scene.coordinate_system_keys:
            assert tuple(scene.coordinate_system_ome_zarr_axes(key)) == ("y", "x")

    def test_returns_the_axes_of_declared_systems_that_no_transform_connects(self):
        scene = Scene.from_ome_zarr(
            {"coordinateSystems": [{"name": "lonely", "axes": [{"name": "y", "unit": "um"}, {"name": "x"}]}]}
        )

        assert scene.coordinate_system_ome_zarr_axes("lonely").get_unit() == Unit(y="um", x="")

    def test_rejects_unknown_systems(self):
        scene, a, _ = self._scene_with_units()

        with pytest.raises(ValueError, match="no coordinate system matching 'nowhere'"):
            scene.coordinate_system_ome_zarr_axes("nowhere")
        with pytest.raises(ValueError, match="does not specify a coordinate system named: 'nowhere'"):
            scene.coordinate_system_ome_zarr_axes((a, "nowhere"))

    def test_rejects_unrelated_multiscales(self):
        scene, _, _ = self._scene_with_units()
        stranger = _multiscale(unit=Unit(y="um", x="um"), y=2, x=2).with_coordinate_system("nano")

        for key in (stranger, (stranger, "nano")):
            with pytest.raises(ValueError, match="does not contain the selected Multiscale"):
                scene.coordinate_system_ome_zarr_axes(key)

    def test_requires_resolved_multiscales(self):
        scene, a, b = self._scene_with_units()
        paths = {"a": a, "b": b}
        unresolved = Scene.from_ome_zarr(scene.to_ome_zarr(version="0.6"))

        assert unresolved.coordinate_system_ome_zarr_axes("stage") == a.ome_zarr_axes, "stage is derived from a and b"
        with pytest.raises(ValueError, match="not resolved yet"):
            unresolved.coordinate_system_ome_zarr_axes(a._intrinsic_ref.name)
        assert unresolved.with_resolved(paths).coordinate_system_ome_zarr_axes(a) == a.ome_zarr_axes


class TestSceneDisplay:
    @staticmethod
    def _stage_scene(n_tiles: int) -> Scene:
        tile = _multiscale(y=10, x=10)
        return Scene.from_shared_coordinate_system(
            coordinate_system="stage",
            connections=[
                Scene.Connection(tile.copy(), Translation(y=0, x=10 * i), f"tiles/{i}") for i in range(n_tiles)
            ],
        )

    @staticmethod
    def _unresolved_scene(n_tiles: int) -> Scene:
        return Scene.from_ome_zarr(
            {
                "coordinateSystems": [{"name": "world", "axes": [{"name": "y"}, {"name": "x"}]}],
                "coordinateTransformations": [
                    {
                        "type": "translation",
                        "translation": [0, 10 * i],
                        "input": {"path": f"tile_{i}", "name": "physical"},
                        "output": {"name": "world"},
                    }
                    for i in range(n_tiles)
                ],
            }
        )

    @pytest.mark.parametrize("format_scene", [repr, str])
    def test_empty_scene(self, format_scene):
        assert format_scene(Scene(TransformGraph([]), {})) == "Scene()"

    def test_repr_labels_resolved_multiscales_by_path(self):
        scene = self._stage_scene(2)

        assert repr(scene).splitlines() == [
            "Scene(",
            "  multiscale_paths={",
            "    'tiles/0': Multiscale(axes=('y', 'x'), len(items)=1),",
            "    'tiles/1': Multiscale(axes=('y', 'x'), len(items)=1),",
            "  },",
            "  graph:",
            f"    'stage'={scene._internal_graph.system_refs[0].owner!r},",
            "    ('tiles/0' -> 'stage'('y', 'x'))=Transform({'type': 'identity'}),",
            "    ('tiles/1' -> 'stage'('y', 'x'))=Transform({'type': 'translation', 'translation': [0.0, 10.0]}),",
            ")",
        ]

    @pytest.mark.parametrize(
        "format_scene, expected",
        [
            (repr, "('a#deskewed' -> 'b')=Transform({'type': 'translation', 'translation': [3.0, 4.0]})"),
            (str, "  'a#deskewed' -> 'b': translation [3.0, 4.0]"),
        ],
    )
    def test_labels_other_multiscale_systems_with_path_and_name(self, format_scene, expected):
        tile = _multiscale(y=10, x=10).with_coordinate_system("deskewed", reached_by=Translation(y=1, x=1))
        scene = Scene.from_multiscale_pair(
            a=(tile, "deskewed"), b=_multiscale(y=10, x=10), a_to_b=Translation(y=3, x=4), a_path="a", b_path="b"
        )
        assert expected in format_scene(scene)

    def test_repr_marks_unresolved_paths_and_labels_them_with_their_system_names(self):
        scene = self._unresolved_scene(2)

        text = repr(scene)

        assert "  unresolved_multiscale_paths=(\n    'tile_0',\n    'tile_1',\n  ),\n" in text + "\n"
        assert "    ('tile_0#physical' -> 'world'('y', 'x'))=Transform(" in text
        assert "\n  multiscale_paths={" not in text

    def test_repr_cuts_off_long_listings(self):
        n = MAX_LISTED + 5
        scene = self._unresolved_scene(n)

        lines = repr(scene).splitlines()

        section = lines[lines.index("  unresolved_multiscale_paths=(") :]
        assert section[1] == "    'tile_0',"
        assert section[MAX_LISTED + 1 : MAX_LISTED + 3] == ["    ... 5 more paths", "  ),"]
        assert f"tile_{MAX_LISTED}" not in repr(scene)
        assert lines[-2] == "    ... 5 more transforms"
        assert len([line for line in lines if "-> 'world'" in line]) == MAX_LISTED

    def test_repr_cuts_off_long_multiscale_listings(self):
        lines = repr(self._stage_scene(MAX_LISTED + 3)).splitlines()

        assert len([line for line in lines if line.startswith("    'tiles/")]) == MAX_LISTED
        assert "    ... 3 more multiscales" in lines
        assert "    ... 3 more transforms" in lines

    def test_repr_does_not_cut_off_exactly_the_limit(self):
        assert "more" not in repr(self._stage_scene(MAX_LISTED))

    def test_str_lists_one_transform_per_line_labelled_by_path(self):
        assert str(self._stage_scene(2)).splitlines() == [
            "Scene(",
            "  'tiles/0' -> 'stage'(y, x): identity",
            "  'tiles/1' -> 'stage'(y, x): translation [0.0, 10.0]",
            ")",
        ]

    def test_str_lists_unresolved_paths(self):
        lines = str(self._unresolved_scene(2)).splitlines()

        assert "  'tile_0#physical' -> 'world'(y, x): translation [0.0, 0.0]" in lines
        assert "  unresolved paths: 'tile_0', 'tile_1'" in lines

    def test_str_cuts_off_long_listings(self):
        lines = str(self._unresolved_scene(MAX_LISTED + 5)).splitlines()

        assert len([line for line in lines if "-> 'world'" in line]) == MAX_LISTED
        assert "  ... 5 more transforms" in lines
        assert lines[-2].endswith("... 5 more paths")

    @pytest.mark.parametrize(
        "resolved, count, expected",
        [
            (True, 3, "Scene(3 transforms, 3 multiscales, 0 unresolved paths)"),
            (False, 2, "Scene(2 transforms, 0 multiscales, 2 unresolved paths)"),
            (True, 1, "Scene(1 transform, 1 multiscale, 0 unresolved paths)"),
            (False, 1, "Scene(1 transform, 0 multiscales, 1 unresolved path)"),
        ],
    )
    def test_summary_counts_transforms_and_paths(self, resolved, count, expected):
        scene = self._stage_scene(count) if resolved else self._unresolved_scene(count)
        assert scene._summary() == expected
