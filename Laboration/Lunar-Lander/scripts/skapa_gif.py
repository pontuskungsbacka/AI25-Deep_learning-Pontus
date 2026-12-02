"""Gör två GIF-filer med de första landningarna i rapportserien (serie B, frö 2 000 000 och uppåt):
en med slutmodellen och en med en otränad modell, så att de går att jämföra bredvid varandra.

Körs från mappen Lunar-Lander:  python -m scripts.skapa_gif

Landningarna är de tre första i serie B i `valj_slutmodell.py`, inte utvalda efter hur de gick, och
båda modellerna spelar exakt samma tre landningar (samma terräng). Den otränade modellen är samma
nätverk som slutmodellen hade innan träningen startade (samma inställningar och samma frö, alltså
samma slumpade startvikter) och väljer lika girigt som den tränade: den handling nätverket värderar
högst. Bildtexten visar landningens nummer, frö och poäng.
"""

from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

from lunar_lander.agent import DQNAgent
from lunar_lander.checkpoint import Checkpoint
from lunar_lander.environment import make_env

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "dqn-1m-seed3.pt"
TRAINED_OUTPUT = ROOT / "resultat" / "landning.gif"
UNTRAINED_OUTPUT = ROOT / "resultat" / "landning-otranad.gif"
ENV_ID = "LunarLander-v3"

TRAINING_SEED = 3  # slutmodellens träningsfrö (`--seed 3`), som även slumpar startvikterna
FIRST_SEED = 2_000_000  # samma frö som rapportserien B i valj_slutmodell.py
LANDINGS = 3
WIDTH = 400  # bredd i bildpunkter. Miljön ritas i 600 x 400
FRAME_STEP = 2  # varannan bildruta: hälften så stor fil, fortfarande jämn rörelse
FRAME_MS = 40  # visningstid per bildruta
PAUSE_MS = 1200  # paus på sista bilden så att man hinner se resultatet
COLORS = 64
FONT = ImageFont.truetype(
    str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), 14
)


def play(agent: DQNAgent, seed: int) -> tuple[list[Image.Image], float]:
    """Spelar en landning med greedy-policy och returnerar bildrutorna och poängen."""
    frames: list[Image.Image] = []
    with make_env(ENV_ID, render_mode="rgb_array") as env:
        state, _ = env.reset(seed=seed)
        total, step, done = 0.0, 0, False
        while not done:
            if step % FRAME_STEP == 0:
                frames.append(Image.fromarray(env.render()))
            state, reward, terminated, truncated, _ = env.step(agent.greedy_action(state))
            total += float(reward)
            done = terminated or truncated
            step += 1
        frames.append(Image.fromarray(env.render()))
    return frames, total


def captioned(frame: Image.Image, text: str) -> Image.Image:
    height = round(frame.height * WIDTH / frame.width)
    image = frame.resize((WIDTH, height), Image.Resampling.LANCZOS)
    ImageDraw.Draw(image).text((8, 6), text, fill="white", font=FONT)
    return image.convert("P", palette=Image.Palette.ADAPTIVE, colors=COLORS)


def write_gif(agent: DQNAgent, caption_prefix: str, output: Path) -> None:
    images: list[Image.Image] = []
    durations: list[int] = []
    for number in range(LANDINGS):
        seed = FIRST_SEED + number
        frames, score = play(agent, seed)
        caption = (
            f"{caption_prefix}Landning {number + 1} av {LANDINGS} (frö {seed}): {score:.0f} poäng"
        )
        print(caption, f"({len(frames)} bildrutor)", flush=True)
        images += [captioned(frame, caption) for frame in frames]
        durations += [FRAME_MS] * (len(frames) - 1) + [PAUSE_MS]
    output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        output,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Sparade {output} ({output.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    checkpoint = Checkpoint.load(MODEL)
    write_gif(checkpoint.restore_agent(), "", TRAINED_OUTPUT)
    untrained = DQNAgent(
        checkpoint.state_size, checkpoint.action_size, checkpoint.agent_config, TRAINING_SEED
    )
    write_gif(untrained, "Otränad. ", UNTRAINED_OUTPUT)


if __name__ == "__main__":
    main()
