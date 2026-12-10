"""État d'une session Streamlit et invalidation des résultats dépassés."""
from dataclasses import dataclass

import pandas as pd

from .data import default_target
from .experiment import Run
from .preprocessing import Recipe, preview


@dataclass
class Workspace:
    filename: str
    source: pd.DataFrame
    frame: pd.DataFrame
    recipe: Recipe
    version: int = 0
    prepared: pd.DataFrame | None = None
    run: Run | None = None

    @classmethod
    def open(cls, filename, frame, version=0):
        return cls(filename, frame, frame.copy(), Recipe.default(frame, default_target(frame)), version)

    def revise(self, frame, target=None):
        self.frame = frame
        self.recipe = Recipe.default(frame, self.recipe.target if target is None else target)
        self.prepared = self.run = None
        self.version += 1

    def apply(self, recipe):
        prepared = preview(self.frame, recipe)
        if self.recipe != recipe:
            self.run = None
        self.recipe, self.prepared = recipe, prepared
