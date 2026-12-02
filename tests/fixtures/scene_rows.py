"""Read the scalar Scene's declared columns in directed game positions."""

from manabot.semantic.learning import TOKEN_KINDS
import managym
from managym._managym import _Scene


def word(group: str, name: str) -> tuple[int, int]:
    return TOKEN_KINDS["variant"], managym.catalog_token_value(
        f"Scene::{group}::{name}"
    )


def columns(scene: _Scene, index: int) -> dict[str, int]:
    row = scene.rows[index]
    schema = dict(scene.columns())[row.kind]
    return dict(zip((field[0] for field in schema), row.values, strict=True))
