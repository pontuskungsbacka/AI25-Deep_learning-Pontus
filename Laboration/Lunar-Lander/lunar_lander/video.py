"""Filmar utvalda träningsepisoder till en enda video."""

import time
from pathlib import Path
from typing import Self

import gymnasium as gym
import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .environment import make_env

CAPTION_FONT_SIZE = 18
# PIL:s standardfont saknar å, ä och ö. DejaVu Sans följer med matplotlib.
CAPTION_FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
CAPTION_POSITION = (8, 8)


class TrainingVideo:
    """Skriver bildrutorna direkt till filen, så att även långa episoder tar lite minne.

    Filmas gör episod 1 i körningen, därefter var `every`:e episod och den sista.
    `every = 0` stänger av filmningen. Filen skapas först när den första bildrutan
    kommer, så en avstängd video lämnar ingen tom fil efter sig.
    """

    def __init__(
        self,
        env_id: str,
        path: Path,
        every: int,
        fps: int,
        first_episode: int,
        last_episode: int,
    ) -> None:
        self._env_id = env_id
        self._env: gym.Env | None = None
        self._path = path
        self._every = every
        self._fps = fps
        self._first_episode = first_episode
        self._last_episode = last_episode
        self._writer = None
        self._font = ImageFont.truetype(str(CAPTION_FONT), CAPTION_FONT_SIZE)
        self.seconds_spent = 0.0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_) -> None:
        if self._writer is not None:
            self._writer.close()
        if self._env is not None:
            self._env.close()

    @property
    def env(self) -> gym.Env:
        """Miljön som filmade episoder spelas i. Den skapas först när den behövs, eftersom
        en miljö med `render_mode` stegar ungefär 2,5 gånger långsammare (Gymnasium skapar
        då partiklar för motorröken) och vanlig träning inte ska betala för det."""
        if self._env is None:
            self._env = make_env(self._env_id, render_mode="rgb_array")
        return self._env

    def wants(self, episode: int) -> bool:
        if self._every == 0:
            return False
        is_sampled = (episode - self._first_episode) % self._every == 0
        return is_sampled or episode == self._last_episode

    def capture(self, caption: str) -> None:
        """Ritar filmmiljöns nuvarande bild med en bildtext och lägger den i videon."""
        started_at = time.monotonic()
        image = Image.fromarray(self.env.render())
        ImageDraw.Draw(image).text(CAPTION_POSITION, caption, fill="white", font=self._font)
        if self._writer is None:
            self._writer = imageio.get_writer(self._path, fps=self._fps, macro_block_size=1)
        self._writer.append_data(np.asarray(image))
        self.seconds_spent += time.monotonic() - started_at
