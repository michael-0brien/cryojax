"""The API-docs griffe extension (docs/_griffe), on a fixture package."""

import importlib.metadata
import pathlib
import textwrap

import pytest


griffe = pytest.importorskip("griffe")
try:
    importlib.metadata.version("griffelib")
except importlib.metadata.PackageNotFoundError:
    pytest.skip("needs griffe 2, from the docs extra", allow_module_level=True)

EXTENSION = pathlib.Path(__file__).parents[1] / "docs" / "_griffe" / "cryojax_api_docs.py"
KEY = "cryojax_api_docs"

SOURCE = """
import abc
from typing import ClassVar

import equinox as eqx
from equinox import AbstractClassVar, AbstractVar


class AbstractShape(eqx.Module):
    dimension: AbstractClassVar[int]
    size: AbstractVar[float]

    @abc.abstractmethod
    def area(self) -> float:
        'The area.'
        raise NotImplementedError

    def describe(self) -> str:
        return ""


class AbstractPolygon(AbstractShape):
    sides: AbstractClassVar[int]


class Square(AbstractPolygon):
    dimension: ClassVar[int] = 2
    sides: ClassVar[int] = 4
    size: float
    label: str
    _cache: int

    def __init__(self, size: float, tag: str):
        self.size = size
        self.label = tag
        self._cache = 0

    def scale(self) -> "Square":
        return self

    @classmethod
    def from_area(cls, area: float) -> "Square":
        return cls(area**0.5, "")

    def area(self) -> float:
        return self.size**2

    @property
    def perimeter(self) -> float:
        return 4 * self.size


class Circle(AbstractShape):
    dimension: ClassVar[int] = 2
    size: float

    def area(self) -> float:
        return 3.14 * self.size**2


class AbstractLonely(eqx.Module):
    @abc.abstractmethod
    def run(self) -> None:
        raise NotImplementedError

    def helper(self) -> None:
        pass
"""

PAGES = {
    "shapes.md": """
        ::: cryojax.AbstractShape

        ::: cryojax.Square

        ::: cryojax.Circle
        """,
    "lonely.md": "::: cryojax.AbstractLonely\n",
}


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    root = tmp_path_factory.mktemp("docs_api")
    (root / "src" / "cryojax").mkdir(parents=True)
    (root / "src" / "cryojax" / "__init__.py").write_text(SOURCE)
    for name, text in PAGES.items():
        (root / "docs").mkdir(exist_ok=True)
        (root / "docs" / name).write_text(textwrap.dedent(text))
    extensions = griffe.load_extensions(
        {str(EXTENSION): {"docs_dir": str(root / "docs")}}
    )
    return griffe.load(
        "cryojax",
        search_paths=[root / "src"],
        extensions=extensions,
        allow_inspection=False,
        try_relative_path=False,
    )


def test_abstract_class_lists_its_interface(package):
    shape = package["AbstractShape"]
    assert shape.extra[KEY]["user"] == ["dimension", "size", "area"]
    assert shape.extra[KEY]["developer"] == []


def test_abstract_field_is_unwrapped_and_labelled(package):
    size = package["AbstractShape"].members["size"]
    assert str(size.annotation) == "float"
    assert "AbstractVar" in size.labels
    assert "instance-attribute" not in size.labels


def test_abstract_class_alone_on_its_page_shows_helpers(package):
    assert package["AbstractLonely"].extra[KEY]["user"] == ["run", "helper"]


def test_concrete_class_order(package):
    # __init__, from_*, the interface root-first, then members new to the class.
    # `size` is an `__init__` parameter; `_cache` is private.
    assert package["Square"].extra[KEY]["user"] == [
        "__init__",
        "from_area",
        "area",
        "describe",
        "label",
        "scale",
        "perimeter",
    ]


def test_constants_go_to_the_developer_block(package):
    assert package["Square"].extra[KEY]["developer"] == [
        {
            "name": "dimension",
            "answers": "AbstractShape.dimension",
            "answers_identifier": "cryojax.AbstractShape",
        },
        {"name": "sides", "answers": "AbstractPolygon.sides", "answers_identifier": None},
    ]
    assert package["Square"].members["dimension"].value == "2"
    assert package["Square"].members["label"].value is None


def test_undocumented_bases_are_skipped_through(package):
    assert package["Square"].extra[KEY]["bases"] == [("cryojax.AbstractShape", True)]


def test_init_is_synthesized_from_fields(package):
    circle = package["Circle"]
    assert [p.name for p in circle.members["__init__"].parameters] == ["self", "size"]
    assert circle.extra[KEY]["user"] == ["__init__", "area", "describe"]


def test_overrides_inherit_docstrings(package):
    square = package["Square"]
    assert square.members["area"].docstring.value == "The area."
    assert square.members["__init__"].docstring is None
