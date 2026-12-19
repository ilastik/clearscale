from typing import Any, Dict
import copy

import pytest
from clearscale import Multiscale, OmeZarrGroup, Scale, Shape
from clearscale._services.ome_zarr import MultiscaleProperties
from clearscale.ome_zarr import (
    ImageLabel,
    LabelEntry,
    Omero,
    OmeroChannel,
    OmeroWindow,
)


def _multiscale(shape: Shape) -> Multiscale:
    return Multiscale({"s0": Scale(shape=shape)})


def _valid_0_4_channel(color="FF0000") -> OmeroChannel:
    return OmeroChannel(color=color, window=OmeroWindow(start=0, end=255, min=0, max=255))


@pytest.mark.parametrize("missing", ["start", "end"])
def test_omero_window_from_ome_zarr_requires_start_and_end(missing):
    full = {"start": 0, "end": 1, "min": 0, "max": 1}
    del full[missing]
    assert OmeroWindow.from_ome_zarr(full) is None


def test_omero_window_min_and_max_are_optional():
    window = OmeroWindow.from_ome_zarr({"start": 0, "end": 1})
    assert window is not None
    assert window == OmeroWindow(start=0, end=1)
    assert (window.min, window.max) == (None, None)
    assert window.to_ome_zarr("0.9.dev2") == {"start": 0.0, "end": 1.0}


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
@pytest.mark.parametrize("missing", ["min", "max"])
def test_omero_window_requires_min_and_max_to_write_0_4_to_0_6(version, missing):
    window = OmeroWindow(start=0, end=1, **{"min" if missing == "max" else "max": 1})
    with pytest.raises(ValueError, match=f"Cannot write OME-Zarr {version}: OmeroWindow.{missing}"):
        window.to_ome_zarr(version)


def test_omero_window_from_ome_zarr_rejects_non_mapping():
    assert OmeroWindow.from_ome_zarr("not a dict") is None
    assert OmeroWindow.from_ome_zarr(None) is None


def test_omero_channel_properties_are_all_optional():
    channel = OmeroChannel()
    assert (channel.color, channel.window, channel.label, channel.active, channel.inverted) == (None,) * 5
    assert channel.to_ome_zarr("0.9.dev2") == {}


@pytest.mark.parametrize(
    "bad",
    [{"window": "w"}, {"label": 1}, {"active": "yes"}, {"inverted": 0}],
    ids=["window", "label", "active", "inverted"],
)
def test_omero_channel_rejects_properties_of_the_wrong_type(bad):
    with pytest.raises(TypeError):
        OmeroChannel(**bad)


def test_omero_channel_normalizes_hex_color():
    assert _valid_0_4_channel("ff00aa").color == "FF00AA"
    assert _valid_0_4_channel("#ff00aa").color == "FF00AA"


@pytest.mark.parametrize("bad_color", ["ff00a", "gg0000", "#ff00aaff", 123])
def test_omero_channel_rejects_invalid_color(bad_color):
    with pytest.raises(ValueError):
        _valid_0_4_channel(bad_color)


def test_omero_channel_models_documented_keys_and_keeps_unknown_ones_in_extra():
    channel = OmeroChannel.from_ome_zarr(
        {
            "color": "FF0000",
            "window": {"start": 0, "end": 1, "min": 0, "max": 1},
            "label": "DAPI",
            "active": True,
            "inverted": False,
            "family": "linear",
        }
    )
    assert channel is not None
    assert (channel.label, channel.active, channel.inverted) == ("DAPI", True, False)
    assert channel.extra == {"family": "linear"}
    written = channel.to_ome_zarr("0.6")
    assert (written["label"], written["active"], written["inverted"], written["family"]) == (
        "DAPI",
        True,
        False,
        "linear",
    )


def test_omero_channel_properties_override_clashing_extra_keys():
    channel = OmeroChannel(label="real", extra={"label": "stale", "color": "00FF00", "family": "linear"})
    assert channel.to_ome_zarr("0.9.dev2") == {"label": "real", "family": "linear"}


def test_omero_channel_from_ome_zarr_ignores_missing_properties_optional_in_0_9_dev2():
    assert OmeroChannel.from_ome_zarr({}) == OmeroChannel()
    assert OmeroChannel.from_ome_zarr({"color": "FF0000"}) == OmeroChannel(color="FF0000")
    assert OmeroChannel.from_ome_zarr({"window": {"start": 0, "end": 1}}) == OmeroChannel(
        window=OmeroWindow(start=0, end=1)
    )


@pytest.mark.parametrize(
    "invalid",
    [{"color": "zzzzzz"}, {"window": {}}, {"window": "w"}, {"label": 1}, {"active": "yes"}, {"inverted": 1}],
    ids=["color", "window-without-start-end", "window-not-a-mapping", "label", "active", "inverted"],
)
def test_omero_channel_from_ome_zarr_rejects_present_but_invalid_optional_properties(invalid):
    assert OmeroChannel.from_ome_zarr(invalid) is None


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
@pytest.mark.parametrize(
    "channel_dict, missing",
    [
        ({"window": {"start": 0, "end": 1, "min": 0, "max": 1}}, "color"),
        ({"color": "FF0000"}, "window"),
        ({}, "color and OmeroChannel.window"),
    ],
)
def test_omero_channel_requires_color_and_window_to_write_0_4_to_0_6(version, channel_dict, missing):
    channel = OmeroChannel.from_ome_zarr(channel_dict)
    assert channel is not None
    with pytest.raises(ValueError, match=f"OME-Zarr {version} requires OmeroChannel.{missing}"):
        channel.to_ome_zarr(version)
    assert channel.to_ome_zarr("0.9.dev2") == channel_dict


def test_omero_requires_channels():
    with pytest.raises(ValueError, match="Omero.channels must contain at least one OmeroChannel"):
        Omero([])
    assert Omero.from_ome_zarr({}) is None
    assert Omero.from_ome_zarr({"channels": []}) is None
    assert Omero.from_ome_zarr({"channels": "not a list"}) is None
    assert Omero.from_ome_zarr("not a dict") is None


def test_omero_from_ome_zarr_drops_the_whole_object_on_one_bad_channel():
    """Silently dropping just the bad channel would misalign every later channel's index against the
    data, since channels has no other way to identify which image channel it belongs to."""
    omero = Omero.from_ome_zarr(
        {
            "channels": [
                {"color": "FF0000", "window": {"start": 0, "end": 1, "min": 0, "max": 1}},
                {"color": "not-a-color"},
            ]
        }
    )
    assert omero is None


def test_omero_keeps_unknown_top_level_keys_in_extra():
    omero = Omero.from_ome_zarr(
        {"channels": [{"color": "FF0000", "window": {"start": 0, "end": 1, "min": 0, "max": 1}}], "id": 1, "name": "x"}
    )
    assert omero is not None
    assert omero.extra == {"id": 1, "name": "x"}
    d: Dict[str, Any] = omero.to_ome_zarr("0.6")
    assert d["id"] == 1
    assert d["name"] == "x"
    assert len(d["channels"]) == 1


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_omero_round_trips_through_group_attrs(version):
    ms = _multiscale(Shape(c=2, y=4, x=4))
    ms.ome.omero = Omero(
        [_valid_0_4_channel("FF0000"), _valid_0_4_channel("00FF00")], extra={"id": 1, "name": "example.tif"}
    )
    group = OmeZarrGroup.from_single(ms)

    attrs: Dict[str, Any] = group.to_attrs(version=version)
    ome_attrs = attrs if version == "0.4" else attrs["ome"]
    assert ome_attrs["omero"]["channels"][0] == {
        "color": "FF0000",
        "window": {"start": 0.0, "end": 255.0, "min": 0.0, "max": 255.0},
    }
    assert ome_attrs["omero"]["id"] == 1

    read_back = OmeZarrGroup.from_attrs(attrs, shape_source={"s0": (2, 4, 4)})
    assert read_back.multiscales[0].ome.omero == ms.ome.omero


def test_incomplete_omero_writes_and_reads_in_0_9_dev2():
    ms = _multiscale(Shape(c=2, y=4, x=4))
    ms.ome.omero = Omero([OmeroChannel(label="DAPI"), OmeroChannel(color="00FF00", window=OmeroWindow(start=0, end=9))])
    group = OmeZarrGroup.from_single(ms)

    for version in ("0.4", "0.5", "0.6"):
        with pytest.raises(ValueError, match="Cannot write omero.channels"):
            group.to_attrs(version=version)
    attrs = group.to_attrs(version="0.9.dev2")

    assert OmeZarrGroup.from_attrs(attrs, shape_source={"s0": (2, 4, 4)}).multiscales[0].ome.omero == ms.ome.omero


@pytest.mark.parametrize(
    "channel, expected_version",
    [(_valid_0_4_channel(), "0.4"), (OmeroChannel(), "0.9.dev2"), (OmeroChannel(label="DAPI"), "0.9.dev2")],
)
def test_lowest_lossless_version_takes_omero_into_account(channel, expected_version):
    ms = _multiscale(Shape(c=2, y=4, x=4))
    ms.ome.omero = Omero([channel])
    assert ms.lowest_lossless_ome_zarr_version == expected_version


def test_omero_extra_deep_copies_so_writer_output_does_not_alias_the_stored_object():
    channel = _valid_0_4_channel()
    omero = Omero([channel], extra={"nested": {"a": 1}})
    d: Dict[str, Any] = omero.to_ome_zarr("0.6")
    d["nested"]["a"] = 999
    assert omero.extra["nested"]["a"] == 1


@pytest.mark.parametrize("metadata", [_valid_0_4_channel(), Omero([_valid_0_4_channel()])])
def test_omero_and_channels_explicitly_disable_hashing(metadata):
    assert type(metadata).__hash__ is None
    with pytest.raises(TypeError, match="unhashable type"):
        hash(metadata)


def test_omero_equality_includes_extra_metadata():
    assert Omero([_valid_0_4_channel()], extra={"name": "a"}) != Omero([_valid_0_4_channel()], extra={"name": "b"})
    assert _valid_0_4_channel() != OmeroChannel(
        color="FF0000", window=_valid_0_4_channel().window, extra={"label": "a"}
    )


####
# ImageLabel / LabelEntry
####


def test_label_entry_color_validates_on_assignment():
    entry = LabelEntry()
    entry.color = (255, 0, 0, 128)
    assert entry.color == (255, 0, 0, 128)

    with pytest.raises(ValueError):
        entry.color = (256, 0, 0, 0)
    with pytest.raises(ValueError):
        entry.color = (0, 0, 0)  # only 3 values


def test_label_entry_bool():
    assert not LabelEntry()
    assert LabelEntry(color=(0, 0, 0, 0))
    assert LabelEntry(properties={"class": "cell"})


def test_label_entry_repr_shows_color():
    entry = LabelEntry(color=(255, 0, 0, 128))
    assert "color=(255, 0, 0, 128)" in repr(entry)


def test_image_label_is_frozen_but_labels_dict_is_mutable():
    label = ImageLabel(source="../../", labels={1: LabelEntry(color=(255, 0, 0, 128))})

    with pytest.raises(AttributeError, match="cannot assign to field 'source'"):
        label.source = None  # type: ignore[reportAttributeAccessIssue]

    label.labels[1].properties["class"] = "cell"
    assert label.labels[1].properties == {"class": "cell"}


def test_image_label_bool_and_source_default():
    assert not ImageLabel()
    assert ImageLabel().to_ome_zarr("0.5") == {
        "version": "0.5"
    }, "empty ImageLabel must still become a non-empty JSON (its presence marks the multiscale as a label image)"
    assert ImageLabel(source="../../")
    assert ImageLabel(labels={1: LabelEntry(properties={"class": "cell"})})
    assert ImageLabel().source is None, "absence of 'source' must not be filled in as '../../'"


def test_image_label_rejects_non_label_entry_values():
    with pytest.raises(TypeError):
        ImageLabel(labels={1: {"color": (0, 0, 0, 0)}})  # type: ignore[arg-type]


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_image_label_to_ome_zarr_splits_colors_and_properties(version):
    label = ImageLabel(
        source="../../",
        labels={
            1: LabelEntry(color=(255, 0, 0, 128), properties={"class": "foo", "area (pixels)": 1200}),
            3: LabelEntry(),  # value-only declaration in properties
            4: LabelEntry(color=(0, 255, 255, 128)),
        },
    )
    d = label.to_ome_zarr(version=version)
    assert d["colors"] == [
        {"label-value": 1, "rgba": [255, 0, 0, 128]},
        {"label-value": 4, "rgba": [0, 255, 255, 128]},
    ]
    assert d["properties"] == [{"label-value": 1, "class": "foo", "area (pixels)": 1200}, {"label-value": 3}]
    assert d["source"] == {"image": "../../"}
    assert d.get("version") == (version if version in ("0.4", "0.5") else None)


def test_image_label_from_ome_zarr_merges_colors_and_properties_by_label_value():
    json = {
        "colors": [{"label-value": 1, "rgba": [255, 0, 0, 128]}, {"label-value": 3}],
        "properties": [{"label-value": 1, "class": "foo"}, {"label-value": 2, "class": "bar"}],
        "source": {"image": "../../raw"},
    }
    label = ImageLabel.from_ome_zarr(json)
    assert label is not None
    assert label.labels is not None
    assert set(label.labels.keys()) == {1, 2, 3}
    assert label.labels[1].color == (255, 0, 0, 128)
    assert label.labels[1].properties == {"class": "foo"}
    assert label.labels[2].properties == {"class": "bar"}
    assert not label.labels[3]
    assert label.source is not None
    assert label.source == "../../raw"


def test_image_label_from_ome_zarr_last_value_wins_on_duplicate_label_value():
    json = {"properties": [{"label-value": 1, "class": "foo"}, {"label-value": 1, "class": "bar"}]}
    label = ImageLabel.from_ome_zarr(json)
    assert label is not None
    assert label.labels[1].properties == {"class": "bar"}


def test_image_label_extra_color_keys_round_trip_via_properties_prefix():
    """0.6 allows arbitrary extra keys alongside 'rgba' under 'colors'. clearscale folds them into
    .properties with an '@color:' prefix rather than keeping a separate extra-keys concept, since that
    concept has no future (RFC-8 merges colors/properties into one list and drops the distinction)."""
    json = {"colors": [{"label-value": 1, "rgba": [255, 0, 0, 128], "hexColor": "#fff"}]}
    label = ImageLabel.from_ome_zarr(json)
    assert label is not None
    assert label.labels[1].properties == {"@color:hexColor": "#fff"}

    d = label.to_ome_zarr(version="0.6")
    assert d["colors"] == [{"label-value": 1, "rgba": [255, 0, 0, 128], "hexColor": "#fff"}]
    assert "properties" not in d  # the whole entry folded back into 'colors', nothing left for 'properties'


def test_image_label_invalid_rgba_is_dropped_rest_of_entry_kept():
    json = {"colors": [{"label-value": 1, "rgba": "not-a-color", "hexColor": "#fff"}]}
    label = ImageLabel.from_ome_zarr(json)
    assert label is not None
    assert label.labels[1].color is None
    assert label.labels[1].properties == {"@color:hexColor": "#fff"}


def test_image_label_from_ome_zarr_drops_color_entries_whose_only_content_was_an_invalid_rgba():
    json = {
        "colors": [{"label-value": 1, "rgba": [1, 2, 3]}, {"label-value": 2, "rgba": [1, 2, 3, 4]}],
        "properties": [{"label-value": 3}],
    }
    label = ImageLabel.from_ome_zarr(json)
    assert label is not None
    assert list(label.labels) == [2, 3], "1 dropped (invalid), 3 kept (empty but not invalid)"


@pytest.mark.parametrize("key", ["colors", "properties"])
@pytest.mark.parametrize("not_a_list", [5, "not-a-list", {"label-value": 1}])
def test_image_label_from_ome_zarr_ignores_colors_and_properties_that_are_not_lists(key, not_a_list):
    label = ImageLabel.from_ome_zarr({key: not_a_list, "source": {"image": "../../"}})
    assert label is not None
    assert not label.labels
    assert label.source == "../../"


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_image_label_value_only_entries_round_trip(version):
    """If the user intentionally specifies empty entries, keep them.
    The spec is unclear about whether one should only write entries for label values that actually have metadata,
    or for all label values in the image. Keeping them makes a cleaner roundtrip.
    https://ngff.openmicroscopy.org/specifications/dev/index.html#labels-md"""
    label = ImageLabel(
        labels={0: LabelEntry(), 1: LabelEntry(color=(255, 0, 0, 255)), 2: LabelEntry(properties={"name": "cell"})}
    )
    attrs = label.to_ome_zarr(version)
    assert attrs["properties"] == [{"label-value": 0}, {"label-value": 2, "name": "cell"}]
    assert ImageLabel.from_ome_zarr(attrs) == label


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_image_label_round_trips_through_group_attrs(version):
    ms = _multiscale(Shape(y=4, x=4))
    ms.ome.image_label = ImageLabel(
        source="../../", labels={1: LabelEntry(color=(255, 0, 0, 128), properties={"class": "foo"})}
    )
    group = OmeZarrGroup.from_single(ms)

    attrs = group.to_attrs(version=version)
    read_back = OmeZarrGroup.from_attrs(attrs, shape_source={"s0": (4, 4)})
    assert read_back.multiscales[0].ome.image_label == ms.ome.image_label


####
# OmeZarrGroup wiring: reading attaches per-Multiscale, writing reconciles across Multiscales
####


def test_from_attrs_shares_omero_but_copies_image_label_across_multiscales():
    """Omero is frozen with no mutable identity beyond a plain 'extra' dict, so sharing one instance
    across every Multiscale is safe. ImageLabel/LabelEntry are deliberately mutable, so each Multiscale
    must get its own copy - otherwise mutating one Multiscale's image_label would silently mutate every
    other Multiscale parsed from the same group."""
    ms = _multiscale(Shape(c=1, y=4, x=4))
    ms.ome.omero = Omero([_valid_0_4_channel()])
    ms.ome.image_label = ImageLabel(labels={1: LabelEntry(color=(255, 0, 0, 128))})
    attrs: Dict[str, Any] = OmeZarrGroup.from_single(ms).to_attrs(version="0.6", override_multi_multiscales=True)

    # Simulate a group whose "multiscales" list has two entries describing the same image
    attrs["ome"]["multiscales"] = attrs["ome"]["multiscales"] * 2
    group = OmeZarrGroup.from_attrs(attrs, shape_source={"s0": (1, 4, 4)})

    ms0, ms1 = group.multiscales
    assert ms0.ome.omero is ms1.ome.omero  # frozen: sharing is safe
    assert ms0.ome.image_label is not None
    assert ms0.ome.image_label.labels is not None
    assert ms1.ome.image_label is not None
    assert ms1.ome.image_label.labels is not None

    assert ms0.ome.image_label is not ms1.ome.image_label  # mutable: must not alias
    assert ms0.ome.image_label == ms1.ome.image_label  # but still equal in content

    ms0.ome.image_label.labels[1].properties["touched"] = True
    assert "touched" not in ms1.ome.image_label.labels[1].properties


def test_to_attrs_raises_on_omero_conflict_across_multiscales():
    ms1 = _multiscale(Shape(c=1, y=4, x=4))
    ms2 = _multiscale(Shape(c=1, y=2, x=2))
    ms1.ome.omero = Omero([_valid_0_4_channel("FF0000")])
    ms2.ome.omero = Omero([_valid_0_4_channel("00FF00")])
    group = OmeZarrGroup(multiscales=(ms1, ms2))

    with pytest.raises(ValueError, match="Can only write one omero per group"):
        group.to_attrs(version="0.6", override_multi_multiscales=True)


def test_to_attrs_writes_omero_if_only_some_multiscales_have_it():
    ms1 = _multiscale(Shape(c=1, y=4, x=4))
    ms2 = _multiscale(Shape(c=1, y=2, x=2))
    ms2.ome.omero = Omero([_valid_0_4_channel("00FF00")])
    group = OmeZarrGroup(multiscales=(ms1, ms2))

    attrs: Dict[str, Any] = group.to_attrs(version="0.6", override_multi_multiscales=True)
    assert attrs["ome"]["omero"]["channels"][0]["color"] == "00FF00"


def test_to_attrs_raises_on_image_label_conflict_across_multiscales():
    ms1 = _multiscale(Shape(y=4, x=4))
    ms2 = _multiscale(Shape(y=2, x=2))
    ms1.ome.image_label = ImageLabel(source="../../")
    ms2.ome.image_label = ImageLabel(source="../../elsewhere")
    group = OmeZarrGroup(multiscales=(ms1, ms2))

    with pytest.raises(ValueError, match="Can only write one image-label per group"):
        group.to_attrs(version="0.6", override_multi_multiscales=True)


def test_to_attrs_writes_shared_omero_and_image_label_when_multiscales_agree():
    ms1 = _multiscale(Shape(c=1, y=4, x=4))
    ms2 = _multiscale(Shape(c=1, y=2, x=2))
    ms1.ome.omero = Omero([_valid_0_4_channel("FF0000")])
    ms2.ome.omero = Omero([_valid_0_4_channel("FF0000")])  # equal, not the same instance
    group = OmeZarrGroup(multiscales=(ms1, ms2))

    attrs: Dict[str, Any] = group.to_attrs(version="0.6", override_multi_multiscales=True)
    assert attrs["ome"]["omero"]["channels"][0]["color"] == "FF0000"


def test_to_attrs_multi_multiscale_requires_override():
    ms1 = _multiscale(Shape(y=4, x=4))
    ms2 = _multiscale(Shape(y=2, x=2))
    group = OmeZarrGroup(multiscales=(ms1, ms2))

    with pytest.raises(ValueError, match="collection groups are not supported"):
        group.to_attrs(version="0.6")

    attrs: Dict[str, Any] = group.to_attrs(version="0.6", override_multi_multiscales=True)  # does not raise
    assert len(attrs["ome"]["multiscales"]) == 2


####
# MultiscaleProperties integration
####


def test_multiscale_properties_bool_includes_omero_and_image_label():
    assert not MultiscaleProperties()
    assert MultiscaleProperties(omero=Omero([_valid_0_4_channel()]))
    assert MultiscaleProperties(image_label=ImageLabel(source="../../"))


def test_multiscale_to_ome_zarr_never_writes_omero_or_image_label_into_the_entry():
    """omero/image-label are group-level keys; Multiscale.to_ome_zarr() must not leak them into the
    per-entry dict even though they live on the same .ome container as type/name/metadata."""
    ms = _multiscale(Shape(c=1, y=4, x=4))
    ms.ome.omero = Omero([_valid_0_4_channel()])
    ms.ome.image_label = ImageLabel(source="../../")
    ms.ome.name = "my-image"

    entry = ms.to_ome_zarr(version="0.5")
    assert "omero" not in entry
    assert "image-label" not in entry
    assert entry["name"] == "my-image"


def test_omero_and_image_label_deep_copy_cleanly():
    """Multiscale's carryover methods (with_coordinate_system, as_derived_from, ...) deep-copy the whole
    `.ome` container - this previously broke when OmeroChannel.extra was stored as a MappingProxyType,
    since mappingproxy objects cannot be deep-copied. Both stay plain dicts now."""
    omero = Omero([_valid_0_4_channel()], extra={"id": 1})
    image_label = ImageLabel(source="../../", labels={1: LabelEntry(color=(255, 0, 0, 128))})
    copy.deepcopy(omero)
    copy.deepcopy(image_label)


@pytest.mark.parametrize("source", ["", 3])
def test_image_label_rejects_empty_or_non_string_source(source):
    with pytest.raises(ValueError, match="source must be a non-empty string"):
        ImageLabel(source=source)


####
# OmeZarrGroup.update_attrs
####


class _Group:
    def __init__(self, attrs):
        self.attrs = attrs


def _group_with_omero_and_label():
    ms = _multiscale(Shape(c=1, y=4, x=4))
    ms.ome.omero = Omero([_valid_0_4_channel()])
    ms.ome.image_label = ImageLabel(source="../../", labels={1: LabelEntry()})
    return OmeZarrGroup.from_single(ms)


@pytest.mark.parametrize("field, key", [("omero", "omero"), ("image_label", "image-label")])
def test_update_attrs_removes_stale_display_metadata_of_flat_0_4_attrs(field, key):
    group = _Group({})
    metadata = _group_with_omero_and_label()
    metadata.update_attrs(group, "0.4")
    assert key in group.attrs

    read = OmeZarrGroup.from_attrs(group.attrs, shape_source={"s0": (1, 4, 4)})
    setattr(read.multiscales[0].ome, field, None)
    read.update_attrs(group, "0.4")

    assert key not in group.attrs
    assert "multiscales" in group.attrs
    assert group.attrs == read.to_attrs("0.4")
    reread = OmeZarrGroup.from_attrs(group.attrs, shape_source={"s0": (1, 4, 4)})
    assert getattr(reread.multiscales[0].ome, field) is None


@pytest.mark.parametrize("old", ["0.4", "0.5", "0.6"])
@pytest.mark.parametrize("new", ["0.4", "0.5", "0.6"])
def test_update_attrs_removes_leftovers_of_other_versions(old, new):
    group = _Group({"my-key": {"nested": [1, 2]}})
    metadata = _group_with_omero_and_label()
    metadata.update_attrs(group, old)
    metadata.update_attrs(group, new)
    assert group.attrs == {"my-key": {"nested": [1, 2]}, **metadata.to_attrs(new)}


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_update_attrs_keeps_foreign_keys_and_clears_ome_zarr_keys_for_empty_metadata(version):
    group = _Group(
        {
            "my-key": {"nested": [1, 2]},
            "ome": {},
            "multiscales": [],
            "omero": {},
            "image-label": {},
            "labels": [],
        }
    )

    OmeZarrGroup().update_attrs(group, version)
    assert group.attrs == {"my-key": {"nested": [1, 2]}}


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_update_attrs_replaces_stale_keys_when_group_kind_changes(version):
    labels_group = _Group({"labels": ["old-labels"], "my-key": 1})
    metadata = _group_with_omero_and_label()

    metadata.update_attrs(labels_group, version)  # converts it into a MULTISCALE

    assert labels_group.attrs == {"my-key": 1, **metadata.to_attrs(version)}


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_update_attrs_forwards_override_multi_multiscales(version):
    ms = _multiscale(Shape(y=4, x=4))
    metadata = OmeZarrGroup(multiscales=(ms, ms.with_keys(["s1"])))
    original_attrs = {"omero": {"keep": "me"}, "my-key": 1}
    group = _Group(copy.deepcopy(original_attrs))

    with pytest.raises(ValueError, match="not supported"):
        metadata.update_attrs(group, version)
    assert group.attrs == original_attrs

    metadata.update_attrs(group, version, override_multi_multiscales=True)
    assert group.attrs == {"my-key": 1, **metadata.to_attrs(version, override_multi_multiscales=True)}


def test_update_attrs_leaves_attrs_untouched_if_metadata_cannot_be_written():
    ms1 = _multiscale(Shape(c=1, y=4, x=4))
    ms2 = _multiscale(Shape(c=1, y=2, x=2))
    ms1.ome.omero = Omero([_valid_0_4_channel("FF0000")])
    ms2.ome.omero = Omero([_valid_0_4_channel("00FF00")])
    group = _Group({"omero": {"keep": "me"}})

    with pytest.raises(ValueError, match="Can only write one omero per group"):
        OmeZarrGroup(multiscales=(ms1, ms2)).update_attrs(group, "0.4", override_multi_multiscales=True)
    assert group.attrs == {"omero": {"keep": "me"}}
