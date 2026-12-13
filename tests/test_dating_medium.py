"""Unit tests for ``timemachine.dating.medium``: image type, colour and age hints from Commons metadata.

Inputs are hand-built ``ImageMetadata`` records (no fixtures, no pixels). Covered:

* the ``Medium`` labels and the ``PHOTOGRAPHIC`` set (photos and postcards only);
* ``classify_medium``: each type rule, the rule order (a photo *of* a painting is a painting, a plan beats
  everything, a postcard beats "photo"), the text that decided it, title and object name as evidence,
  maintenance categories ignored, the EXIF camera fallback, and ``unknown``;
* the colour hint (``bw`` before ``color`` before ``unknown``) and the historical hint, which also reads
  maintenance/licence categories, the licence and the credit line;
* ``MediumResult`` is immutable.

Runs in the core environment (``.venv``); pure Python.
"""
import dataclasses

import pytest

from timemachine.dating.medium import PHOTOGRAPHIC, Medium, MediumResult, classify_medium
from timemachine.megascenes.metadata import ImageMetadata


def meta(categories=(), title="View.jpg", object_name="", exif=None, license="", credit="") -> ImageMetadata:
    return ImageMetadata(pageid=1, title=title, file_key=title.replace(" ", "_"), upload_time="2015-01-01T00:00:00Z",
                         width=10, height=10, categories=list(categories), object_name=object_name,
                         exif=exif or {}, license=license, credit=credit)


def test_photographic_media_are_photos_and_postcards_only():
    assert PHOTOGRAPHIC == {Medium.PHOTO, Medium.POSTCARD} == {"photo", "postcard"}


# ----------------------------------------------------------------------------- type rules
@pytest.mark.parametrize("category, medium, evidence", [
    ("Maps of Paris", Medium.PLAN, "Maps"),
    ("Floor plans of Notre-Dame", Medium.PLAN, "Floor plans"),
    ("Cross-sections of churches", Medium.PLAN, "Cross-sections"),
    ("Oil on canvas paintings", Medium.PAINTING, "Oil on canvas"),
    ("Watercolors of Paris", Medium.PAINTING, "Watercolors"),
    ("Gemälde von Dresden", Medium.PAINTING, "Gemälde"),
    ("Engravings of Notre-Dame", Medium.PRINT, "Engravings"),
    ("Lithographs by X", Medium.PRINT, "Lithograph"),
    ("Stahlstich", Medium.PRINT, "Stahlstich"),
    ("Drawings of churches", Medium.DRAWING, "Drawings"),
    ("Sketches by X", Medium.DRAWING, "Sketches"),
    ("Postcards of Paris", Medium.POSTCARD, "Postcards"),
    ("Cartes postales de Paris", Medium.POSTCARD, "Cartes postales"),
    ("Ansichtskarten von Dresden", Medium.POSTCARD, "Ansichtskarten"),
    ("1900s photographs of Paris", Medium.PHOTO, "photograph"),
    ("Albumen prints", Medium.PHOTO, "Albumen"),
    ("Glass plate negatives", Medium.PHOTO, "Glass plate"),
    ("Stereo cards of Paris", Medium.PHOTO, "Stereo"),
    ("Autochromes", Medium.PHOTO, "Autochrom"),
    ("Notre-Dame in art", Medium.ARTWORK, "in art"),
])
def test_classify_medium_recognizes_each_type_and_reports_the_deciding_text(category, medium, evidence):
    result = classify_medium(meta([category]))
    assert (result.medium, result.evidence) == (medium, evidence)


@pytest.mark.parametrize("categories, medium", [
    (["Photographs of paintings"], Medium.PAINTING),           # a photo of a painting still shows a painting
    (["Photographs", "Maps of Paris"], Medium.PLAN),
    (["Engravings", "Paintings"], Medium.PAINTING),
    (["Photographs", "Postcards of Paris"], Medium.POSTCARD),
    (["Drawings", "Engravings"], Medium.PRINT),
    (["Notre-Dame in art", "Photographs"], Medium.PHOTO),
])
def test_classify_medium_applies_the_rules_in_order_whatever_the_category_order(categories, medium):
    assert classify_medium(meta(categories)).medium == medium


def test_classify_medium_matches_whole_words_only():
    assert classify_medium(meta(["Photosynthesis", "Mapsco", "Unplanned"])).medium == Medium.UNKNOWN


@pytest.mark.parametrize("kwargs", [dict(title="Notre-Dame, gravure 1850.jpg"),
                                    dict(object_name="Engraving of the west front")])
def test_classify_medium_reads_the_title_and_object_name_too(kwargs):
    assert classify_medium(meta(**kwargs)).medium == Medium.PRINT


def test_classify_medium_ignores_maintenance_categories():
    result = classify_medium(meta(["Files with paintings", "Pages with maps"]))
    assert result.medium == Medium.UNKNOWN and result.evidence == ""


@pytest.mark.parametrize("exif", [{"Make": "Canon"}, {"Model": "EOS 5D"}])
def test_classify_medium_falls_back_to_photo_when_exif_names_a_camera(exif):
    result = classify_medium(meta(exif=exif))
    assert (result.medium, result.evidence) == (Medium.PHOTO, "exif camera")


def test_classify_medium_prefers_the_text_over_the_exif_camera():
    assert classify_medium(meta(["Paintings of Paris"], exif={"Make": "Phase One"})).medium == Medium.PAINTING


def test_classify_medium_without_evidence_is_unknown():
    result = classify_medium(meta(exif={"Software": "Photoshop"}))
    assert result == MediumResult(Medium.UNKNOWN, "", "unknown", False)


# ----------------------------------------------------------------------------- colour hint
@pytest.mark.parametrize("category, color", [
    ("Black and white photographs of Paris", "bw"),
    ("Sepia photographs", "bw"),
    ("Grayscale images", "bw"),
    ("Schwarzweiß-Fotografien", "bw"),
    ("Colour photographs of Paris", "color"),
    ("Hand-colored photographs", "color"),
    ("Kodachrome slides", "color"),
    ("Photochrom prints", "color"),
    ("Photographs of Paris", "unknown"),
])
def test_classify_medium_reads_a_colour_hint(category, color):
    assert classify_medium(meta([category])).color == color


def test_classify_medium_black_and_white_wins_over_colour():
    assert classify_medium(meta(["Hand-colored photographs", "Black and white photographs"])).color == "bw"


# ----------------------------------------------------------------------------- historical hint
@pytest.mark.parametrize("kwargs", [
    dict(categories=["Historical images of Paris"]),
    dict(categories=["Paris in the 1890s"]),
    dict(categories=["19th century photographs"]),
    dict(categories=["Images from the Bundesarchiv"]),
    dict(categories=["PD-old-100"]),                            # a maintenance category still counts here
    dict(categories=["Author died more than 100 years ago public domain images"]),
    dict(title="Vintage view of Notre-Dame.jpg"),
    dict(license="PD-US-expired"),
    dict(credit="Library of Congress"),
])
def test_classify_medium_finds_a_historical_hint_in_categories_title_license_or_credit(kwargs):
    assert classify_medium(meta(**kwargs)).historical_hint is True


def test_classify_medium_has_no_historical_hint_for_a_modern_photo():
    result = classify_medium(meta(["Photographs taken on 2015-06-01"], exif={"Make": "Canon"}, license="CC BY-SA 4.0"))
    assert result.historical_hint is False


def test_medium_result_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        classify_medium(meta()).medium = Medium.PHOTO
