# Changelog

Notable changes to clearscale. 0.9.0 was the first release.

While clearscale is at 0.9.x, breaking changes may happen in any release.
We recommend pinning the exact version you build on until 1.0 is released.

## 0.9.2

### Features

* `Scene` now lists coordinate systems similar to `Multiscale`: `Scene.coordinate_system_names` gives the Scene's own, `Scene.coordinate_system_keys` gives every space that `Scene.relation_from` accepts (its own names, resolved Multiscales, and `(multiscale, name)` for their other systems), and `Scene.coordinate_system_ome_zarr_axes(key)` returns the axis properties of any of them.
* Relations are retrieved about 30% faster now
* Typing of the `shape_source` parameter (e.g. on `OmeZarrGroup.from_group`) now matches what `zarr.open` returns

### Changed

* **Breaking:** `Scene.relation_from` raises `ValueError` for a Multiscale that is not part of the Scene, where it used to return `None`.
  Multiscales are matched by identity, so an equal copy of one of the Scene's Multiscales, or one that you read again, is also rejected: Use the instances in `Scene.multiscales`.
* **Breaking:** Removed the `singularity_tolerance` argument from `Linear.inverted()` and `Affine.inverted()`. Both use the same relative pivot cutoff of `1e-12` as transform inversion.

### Fixed

* `Scene.relation_from` raised for a coordinate system that the Scene declares but that no transform connects. It now finds it, and returns `SameSpace()` for its relation to itself.


## 0.9.1

### Features

* Partial support for experimental OME-Zarr version 0.9.dev2. Its removal of axis number, type and order restrictions (RFC-3), as well as loosening required "omero" properties, is supported; anatomical orientation (RFC-4) is not.
* Handling relations returned by `Multiscale.relation_to/from_coordinate_system` or `Scene.relation_from` should now be simpler: They now consist of at most one `Affine` for any physical changes, plus potentially `AxisRearrangementTo`/`PermutationTo`/`ProjectionTo` for axis changes, and `AxisRenaming`.

### Changed

* **Breaking:** A `Multiscale` can have any number, types and order of axes.
  Only distinct axis names are required when constructing one.
  Until now, constructing a `Multiscale` raised unless it had 2 to 5 axes, of which 2 or 3 were `"space"`, with `"time"` and `"channel"` axes first.
  Those are restrictions of OME-Zarr 0.4, 0.5 and 0.6, so they are checked in `Multiscale.to_ome_zarr` (and `OmeZarrGroup.to_attrs`) for those versions instead, which raise for axes they cannot hold.
  Code that relied on the constructor raising now sees the error when writing.
  This also means that data with such axes can be read, which was requested by users of data that does not follow the restrictions.
* **Breaking:** All `OmeroChannel` properties are optional (`OmeroChannel()` is valid), and `OmeroWindow.min` and `OmeroWindow.max` are optional.
  OME-Zarr 0.4, 0.5 and 0.6 require `color`, and `window` with all four of its numbers; this is now checked when writing those versions, naming the channel that lacks something.
  This also means that `omero` metadata that lacks them is no longer discarded when reading.
* **Breaking:** `OmeroChannel.label`, `.active` and `.inverted` are properties, and no longer in `OmeroChannel.extra`.
  If `extra` still has such a key, it is ignored when writing.
* **Breaking:** `Omero.to_ome_zarr`, `OmeroChannel.to_ome_zarr` and `OmeroWindow.to_ome_zarr` require the OME-Zarr `version` to write.
* **Breaking:** The relations returned by `Multiscale.relation_to/from_coordinate_system` and `Scene.relation_from` combine all consecutive scaling, rotation, shearing and translation into one `Affine`.
  Previously, e.g. a scale followed by a shift came back as `[Affine, Translation]`, and a chain could contain several `Affine`).
  Now, `Translation` is never returned: A pure translation is an `Affine` with identity `linear`, and the shift is `affine.translation`.
  The result contains at most one `Affine`, next to `ProjectionTo`, `PermutationTo`, `AxisRearrangementTo` or `AxisRenaming` if the transformation changes axes; if it does not, the result is that single `Affine` (or `SameSpace()`).
* Relation serialization to OME-Zarr: A transform that needs a general `affine` is written with its translation inside the `affine`, no longer as an additional `translation` (this applies to affines that also add or drop axes; those that don't already worked this way). The transformation is the same.
* `Multiscale.lowest_lossless_ome_zarr_version` considers `.ome.omero`, and skips versions that cannot write the axes or omero metadata of the Multiscale.
  It may return `"0.9.dev2"` if no other version can.

### Fixed

* Retrieving the relation of a coordinate system whose transformation inserts or drops axes and also mixes axes returned `None` or a spurious `AxisRenaming`, for example a tilted plane in 3D (insert `z`, then make it depend on `x`), or a dropped axis that is not the last one but feeds another.
  This also covers replacing one axis with another while keeping the same number of dimensions.
  Where axes are inserted and dropped is now kept when transformations are combined, and such an edge is written with a `projectAxis` followed by an `affine` (and a trailing `projectAxis` for dropped axes that are still needed).
  Still cannot retrieve `[insert, affine, drop]` when the inserted and dropped axis have the same name.
* `PermutationTo` combined with a shearing `Affine` now roundtrips through serialization correctly.
* Reading OME-Zarr raises a `ValueError` if the number of dimensions of a dataset does not match the number of axes. (Previously, the extra axes or dimensions were silently dropped.)

### Not yet supported

* Anatomical axis orientation (introduced in the in-development OME-Zarr version 0.9.dev2): Reading raises if an axis has an `orientation`, instead of dropping it.
  clearscale can write and read the other contents of 0.9.dev2, but does not support the version otherwise (so it is not documented as supported).
