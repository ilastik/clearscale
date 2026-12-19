from typing import cast, Any, Dict

import pytest
from clearscale import Multiscale, Scale
from clearscale._scene import Scene
from clearscale._collections import OmeZarrGroup, GroupKind
from clearscale.ome_zarr import make_all_singleton_shapes, SUPPORTED_VERSIONS_WRITE

from tests.ome_zarr.multiscale_examples import (
    group_metadata_examples_params,
    minimal_multiscale_examples_params,
    maximal_multiscale_examples_params,
    MultiscaleMetadataExample,
)
from tests.ome_zarr.scene_examples import (
    scene_stitching,
    all_invalid_scene_examples,
    all_supported_scene_examples,
    all_external_payload_scene_examples,
    scene_registration,
    scene_stitching,
    scene_to_group_attrs,
)


class MockZarrGroup:
    def __init__(self, attrs, shape_source=None):
        self.attrs = attrs
        self.shape_source = shape_source

    def __getitem__(self, path: str):
        if self.shape_source is None:
            raise ValueError("provide shape_source for tests that need group[] indexing")
        return self.shape_source(path)


@pytest.mark.parametrize("example", minimal_multiscale_examples_params())
def test_ome_zarr_group_parses_minimal_multiscale_examples(example: MultiscaleMetadataExample):
    zarr_group = MockZarrGroup(example.to_group_attrs(), make_all_singleton_shapes(example.ndim))
    ome_group = OmeZarrGroup.from_group(zarr_group)

    assert ome_group.kind is GroupKind.MULTISCALE
    assert len(ome_group.multiscales) == 1
    assert tuple(ome_group.multiscales[0].keys()) == example.expected_paths
    if "version" in example.metadata:
        assert ome_group.version == example.id


@pytest.mark.parametrize("example", maximal_multiscale_examples_params())
def test_ome_zarr_group_parses_maximal_multiscale_examples(example: MultiscaleMetadataExample):
    zarr_group = MockZarrGroup(example.to_group_attrs(), make_all_singleton_shapes(example.ndim))
    ome_group = OmeZarrGroup.from_group(zarr_group)

    assert ome_group.kind is GroupKind.MULTISCALE
    assert len(ome_group.multiscales) == 1
    assert tuple(ome_group.multiscales[0].keys()) == example.expected_paths
    assert ome_group.version == example.id


class TestOmeroAndImageLabel:
    """In "multiscales" OME-Zarr groups, the "omero" and "image-label" json keys sit *next to* "multiscales".
    They describe the multiscale objects, but live outside of them. Hence, tested here."""

    @pytest.mark.parametrize("example", group_metadata_examples_params("omero"))
    def test_ome_zarr_group_parses_omero_and_attaches_it_to_the_multiscale(self, example: MultiscaleMetadataExample):
        ome_group = OmeZarrGroup.from_group(
            MockZarrGroup(example.to_group_attrs(), make_all_singleton_shapes(example.ndim))
        )
        omero = ome_group.multiscales[0].ome.omero

        assert omero is not None
        assert omero.to_ome_zarr("0.6") == example.group_metadata["omero"]
        channel = omero.channels[0]
        window = channel.window
        assert window is not None
        assert (channel.color, window.start, window.end) == ("0000FF", 0, 1500)
        assert (window.min, window.max) == (0, 65535)
        assert (channel.label, channel.active, channel.inverted) == ("LaminB1", True, False)
        # Keys clearscale doesn't model are kept, not lost
        assert channel.extra == {"coefficient": 1, "family": "linear"}
        assert omero.extra["name"] == "example.tif"
        assert omero.extra["rdefs"] == {"defaultT": 0, "defaultZ": 118, "model": "color"}

    @pytest.mark.parametrize("example", group_metadata_examples_params("image-label"))
    def test_ome_zarr_group_parses_image_label_and_attaches_it_to_the_multiscale(
        self, example: MultiscaleMetadataExample
    ):
        ome_group = OmeZarrGroup.from_group(
            MockZarrGroup(example.to_group_attrs(), make_all_singleton_shapes(example.ndim))
        )
        image_label = ome_group.multiscales[0].ome.image_label

        assert image_label is not None
        assert image_label.source == "../../"
        assert list(image_label.labels) == [1, 2, 3]
        assert image_label.labels[1].color == (255, 0, 0, 128)
        assert image_label.labels[1].properties == {"class": "cell", "area (pixels)": 1200}
        assert image_label.labels[2].properties == {
            "@color:hexColor": "#00FF00",  # An "additional key under colors"
            "class": "nucleus",
            "confidence": 0.5,
        }
        assert image_label.labels[3].color is None
        assert image_label.labels[3].properties == {"class": "background"}

    @pytest.mark.parametrize("example", maximal_multiscale_examples_params())
    def test_ome_zarr_group_only_attaches_omero_and_image_label_if_present(self, example: MultiscaleMetadataExample):
        ome_group = OmeZarrGroup.from_group(
            MockZarrGroup(example.to_group_attrs(), make_all_singleton_shapes(example.ndim))
        )
        ms = ome_group.multiscales[0]

        assert (ms.ome.omero is not None) == ("omero" in example.group_metadata)
        assert (ms.ome.image_label is not None) == ("image-label" in example.group_metadata)

    @pytest.mark.parametrize("example", group_metadata_examples_params("omero", writable_only=True))
    def test_ome_zarr_group_roundtrips_omero(self, example: MultiscaleMetadataExample):
        assert example.id in SUPPORTED_VERSIONS_WRITE
        ome_group = OmeZarrGroup.from_group(
            MockZarrGroup(example.to_group_attrs(), make_all_singleton_shapes(example.ndim))
        )

        output: Dict[str, Any] = ome_group.to_attrs(version=example.id)
        ome_attrs = output["ome"] if "ome" in output else output

        assert ome_attrs["omero"] == example.group_metadata["omero"]
        assert "omero" not in ome_attrs["multiscales"][0], "omero is a group key, not a multiscale key"

    @pytest.mark.parametrize("example", group_metadata_examples_params("image-label", writable_only=True))
    def test_ome_zarr_group_roundtrips_image_label(self, example: MultiscaleMetadataExample):
        assert example.id in SUPPORTED_VERSIONS_WRITE  # also narrows the type for `to_attrs`
        ome_group = OmeZarrGroup.from_group(
            MockZarrGroup(example.to_group_attrs(), make_all_singleton_shapes(example.ndim))
        )

        output: Dict[str, Any] = ome_group.to_attrs(version=example.id)
        ome_attrs = output["ome"] if "ome" in output else output

        assert ome_attrs["image-label"] == example.group_metadata["image-label"]
        assert "image-label" not in ome_attrs["multiscales"][0], "image-label is a group key, not a multiscale key"

    @pytest.mark.parametrize("example", maximal_multiscale_examples_params("0.5"))
    def test_ome_zarr_group_writes_omero_and_image_label_in_other_writable_versions(
        self, example: MultiscaleMetadataExample
    ):
        """Read as 0.5, write as 0.4 and 0.6: omero is version-independent, image-label only carries its `version` in
        the versions that have one."""
        ome_group = OmeZarrGroup.from_group(
            MockZarrGroup(example.to_group_attrs(), make_all_singleton_shapes(example.ndim))
        )

        as_0_4 = ome_group.to_attrs(version="0.4")
        output_0_6: Dict[str, Any] = ome_group.to_attrs(version="0.6")
        as_0_6 = output_0_6["ome"] if "ome" in output_0_6 else output_0_6

        expected_image_label = example.group_metadata["image-label"]
        assert as_0_4["omero"] == as_0_6["omero"] == example.group_metadata["omero"]
        assert as_0_4["image-label"] == {**expected_image_label, "version": "0.4"}
        assert as_0_6["image-label"] == {k: v for k, v in expected_image_label.items() if k != "version"}

    def test_ome_zarr_group_ignores_invalid_omero(self):
        """A single invalid channel makes the whole omero unusable
        (dropping it would make omero.channels != image channels)."""
        example = cast(MultiscaleMetadataExample, maximal_multiscale_examples_params("0.4")[0].values[0])
        attrs = example.to_group_attrs()
        attrs["omero"]["channels"].append({"color": "not-a-color"})

        ome_group = OmeZarrGroup.from_group(MockZarrGroup(attrs, make_all_singleton_shapes(example.ndim)))

        assert ome_group.kind is GroupKind.MULTISCALE
        assert ome_group.multiscales[0].ome.omero is None
        assert ome_group.multiscales[0].ome.image_label is not None, "invalid omero must not affect image-label"

    def test_ome_zarr_group_ignores_omero_and_image_label_without_multiscales(self):
        attrs = {"omero": {"channels": []}, "image-label": {"source": {"image": "../../"}}}

        ome_group = OmeZarrGroup.from_group(MockZarrGroup(attrs))

        assert ome_group.kind is None
        assert not ome_group.multiscales


def _group_without_arrays(path: str):
    raise KeyError(path)


@pytest.mark.parametrize(
    "invalid_meta, shape_source, version",
    [
        pytest.param(
            {"multiscales": [{"datasets": [{"malformed": "idk"}]}]}, make_all_singleton_shapes(1), None, id="malformed"
        ),
        pytest.param(
            {
                "multiscales": [
                    {
                        "version": "0.4",
                        "axes": [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
                        "datasets": [{"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]}],
                    }
                ]
            },
            _group_without_arrays,
            "0.4",
            id="missing-array",
        ),
        pytest.param({"multiscales": [5]}, make_all_singleton_shapes(1), None, id="not-a-dict"),
    ],
)
def test_ome_zarr_group_ignores_invalid_multiscale(invalid_meta, shape_source, version):
    zarr_group = MockZarrGroup(invalid_meta, shape_source)
    ome_group = OmeZarrGroup.from_group(zarr_group)

    assert ome_group.kind is GroupKind.INVALID
    assert len(ome_group.multiscales) == 0
    assert ome_group.version == version
    assert [(obj.kind, obj.metadata) for obj in ome_group.invalid_objects] == [
        ("multiscale", invalid_meta["multiscales"][0])
    ]
    assert ome_group.invalid_objects[0].error


def test_group_records_invalid_multiscale_reason():
    invalid_meta = {
        "multiscales": [
            {
                "version": "0.4",
                "axes": [{"name": "y"}, {"name": "y"}],  # invalid: axis names MUST be unique
                "datasets": [{"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0]}]}],
            }
        ]
    }
    group = OmeZarrGroup.from_attrs(invalid_meta, shape_source="singletons")
    assert group.kind is GroupKind.INVALID and group.multiscales == ()
    assert group.version == "0.4"
    assert "Two axes named 'y'" in group.invalid_objects[0].error


def test_ome_zarr_group_parses_scene_stitching_example():
    zarr_group = MockZarrGroup(scene_to_group_attrs(scene_stitching()))
    ome_group = OmeZarrGroup.from_group(zarr_group)
    expected_paths = ["tile_0", "tile_1", "tile_2", "tile_3"]

    assert ome_group.kind is GroupKind.SCENE
    assert len(ome_group.scenes) == 1
    assert ome_group.scenes[0].unresolved_multiscale_paths == tuple(expected_paths)
    assert [child.path for child in ome_group.children] == expected_paths
    assert ome_group.version == "0.6"


def test_ome_zarr_group_rejects_scene_registration_example_due_to_path_backed_transform():
    """No public API for displacement paths -> reject until implemented (revert this test at that point)"""
    zarr_group = MockZarrGroup(scene_to_group_attrs(scene_registration()))
    ome_group = OmeZarrGroup.from_group(zarr_group)

    assert ome_group.kind is GroupKind.INVALID
    assert not ome_group.scenes
    assert not ome_group.children
    assert ome_group.invalid_objects[0].metadata == scene_registration()
    assert "displacements" in ome_group.invalid_objects[0].error
    assert ome_group.version == "0.6"


@pytest.mark.parametrize("meta", all_supported_scene_examples())
def test_ome_zarr_group_parses_scene_public_examples(meta):
    zarr_group = MockZarrGroup(scene_to_group_attrs(meta))
    ome_group = OmeZarrGroup.from_group(zarr_group)

    assert ome_group.kind is GroupKind.SCENE
    assert len(ome_group.scenes) == 1
    assert isinstance(ome_group.scenes[0], Scene)
    assert ome_group.version == "0.6"


@pytest.mark.parametrize("meta", all_external_payload_scene_examples())
def test_ome_zarr_group_collects_unsupported_scene_examples(meta):
    zarr_group = MockZarrGroup(scene_to_group_attrs(meta))
    ome_group = OmeZarrGroup.from_group(zarr_group)

    assert ome_group.kind is GroupKind.INVALID
    assert not ome_group.scenes
    assert not ome_group.children
    assert ome_group.invalid_objects[0].metadata == meta
    assert "Transforms with external data are currently unsupported" in ome_group.invalid_objects[0].error


@pytest.mark.parametrize("meta", all_invalid_scene_examples())
def test_ome_zarr_group_ignores_scene_invalid_examples(meta):
    zarr_group = MockZarrGroup(scene_to_group_attrs(meta))
    ome_group = OmeZarrGroup.from_group(zarr_group)

    assert ome_group.kind is GroupKind.INVALID
    assert not ome_group.scenes
    assert ome_group.version == "0.6"
    assert [obj.kind for obj in ome_group.invalid_objects] == ["scene"]


def test_group_reads_what_was_written_as_0_9_dev2():
    multiscale = Multiscale.from_single(Scale.from_lists("abcdefg"))
    scene = Scene.from_ome_zarr(scene_stitching())
    for item, attribute in [(multiscale, "multiscales"), (scene, "scenes")]:
        attrs = OmeZarrGroup.from_single(item).to_attrs(version="0.9.dev2")

        group = OmeZarrGroup.from_attrs(attrs, shape_source=lambda _: (1,) * 7)

        assert group.version == "0.9.dev2"
        assert group.invalid_objects == ()
        assert getattr(group, attribute) == (item,)
