"""Kartan över projektets körningar: vilka mappar som hör ihop och vilka frågor de besvarar.

Det här är kunskap om just den här laborationens experiment (vilken fas körde vilka frö), så den
ligger skild från jämförelsemotorn i `comparison.py`. Nya körningar läggs till här.
"""

from dataclasses import dataclass

from .comparison import Category, Group
from .config import OptimizerKind
from .optimizers import LABELS

REFERENCE_KEY = "referens"
FRESH_REFERENCE_KEY = "ref9"  # Adam (referensen) på frö 9–16, jämförelsen för alla bekräftelser
ADAM_KEY = "adam11"


def _names(prefix: str, seeds: range | tuple[int, ...]) -> tuple[str, ...]:
    return tuple(f"{prefix}-s{seed}" for seed in seeds)


@dataclass(frozen=True)
class OptimizerStage:
    """Ett steg i optimerarstudien: vilken fas som körde det, på vilka frö, och hur dess körningar
    och grupper namnges. Texten för inlärningstakten är exakt den som står i körningsnamnet."""

    name: str
    phase: int
    seeds: tuple[int, ...]
    key_prefix: str = ""
    seeds_in_label: bool = False

    @property
    def seed_range(self) -> str:
        return f"{min(self.seeds)}–{max(self.seeds)}"

    @property
    def tick_label(self) -> str:
        """Stegets namn och frö på två rader, för diagramaxlar."""
        return f"{self.name}\nfrö {self.seed_range}"

    def run_prefix(self, kind: OptimizerKind, learning_rate: str) -> str:
        return f"exp{self.phase}-{kind.value}-lr{learning_rate}"

    def group_key(self, kind: OptimizerKind, learning_rate: str) -> str:
        return f"{self.key_prefix}{kind.value}-{learning_rate}"

    def group(self, kind: OptimizerKind, learning_rate: str) -> Group:
        seeds = f" (frö {self.seed_range})" if self.seeds_in_label else ""
        return Group(
            self.group_key(kind, learning_rate),
            f"{LABELS[kind]}, lr {learning_rate}{seeds}",
            _names(self.run_prefix(kind, learning_rate), self.seeds),
        )


# Optimerarstudien (plan: docs/detaljer/OPTIMERARE.md). Steg 1, urvalet: tre inlärningstakter per
# optimerare på frö 1–3, placerade med en pilot (250 episoder, frö 101, alltså andra frö än
# studiens). Adam har sin referensinställning (6,3e-4) och ingår inte i rutnätet.
SELECTION = OptimizerStage(name="urval", phase=11, seeds=(1, 2, 3))
ADAM_LEARNING_RATE = "6.3e-4"
OPTIMIZER_GRID: dict[OptimizerKind, tuple[str, ...]] = {
    OptimizerKind.SGD: ("1e-2", "3e-2", "1e-1"),
    OptimizerKind.MOMENTUM: ("1e-3", "3e-3", "1e-2"),
    OptimizerKind.NESTEROV: ("3e-3", "1e-2", "3e-2"),
    OptimizerKind.ADAGRAD: ("1e-2", "3e-2", "1e-1"),
    OptimizerKind.RMSPROP: ("1e-4", "3e-4", "1e-3"),
}

# Steg 2, bekräftelsen (docs/detaljer/OPTIMERARE.md, avsnitt 5 och 8.2). Kandidaterna är de som
# regeln i `optimizer_study.stage_two_candidates` pekade ut efter urvalet: bästa inlärningstakt per
# optimerare, högst tre, bäst först. Körs på frö 9–16 mot `exp9-ref` (Adam, samma frö).
CONFIRMATION = OptimizerStage(
    name="bekräftelse",
    phase=12,
    seeds=tuple(range(9, 17)),
    key_prefix="bekrafta-",
    seeds_in_label=True,
)
CONFIRMATION_CANDIDATES: tuple[tuple[OptimizerKind, str], ...] = (
    (OptimizerKind.ADAGRAD, "1e-1"),
    (OptimizerKind.MOMENTUM, "1e-3"),
    (OptimizerKind.NESTEROV, "3e-3"),
)


def default_groups() -> dict[str, Group]:
    """Alla grupper i projektet. Samma inställning kan ha körts i flera omgångar (t.ex. frö 1–3 i
    fas 2 och frö 4–8 i fas 3 eller 4), så en grupp kan bestå av körningar från flera prefix."""
    first, rest, five, eight = range(1, 4), range(4, 9), range(1, 6), range(1, 9)
    fresh, third = range(9, 17), range(17, 29)

    def two_part(label: str, key: str, early: str, late: str) -> Group:
        return Group(key, label, _names(early, first) + _names(late, rest))

    groups = [
        Group(
            "standard",
            "Standard",
            ("run1-standard-s42", "run2-standard-s7", *_names("exp1-standard", first)),
        ),
        Group(
            REFERENCE_KEY,
            "Referens (frö 1–8)",
            _names("exp1-ref", first) + _names("exp3-ref", rest),
        ),
        two_part("tau 0,001", "tau001", "exp2-slowtarget", "exp3-slowtarget"),
        Group("tau002", "tau 0,002", _names("exp6-tau002", eight)),
        Group("tau004", "tau 0,004", _names("exp4-tau004", five)),
        Group("tau05", "tau 0,05", _names("exp3-tau005", five)),
        two_part("Nätverk 64", "hidden64", "exp2-hidden64", "exp3-hidden64"),
        Group("hidden128", "Nätverk 128", _names("exp3-hidden128", five)),
        Group("hidden512", "Nätverk 512", _names("exp3-hidden512", five)),
        two_part(
            "Långsam epsilon (0,995, slut 0,01)",
            "slowepsilon",
            "exp2-slowepsilon",
            "exp4-slowepsilon",
        ),
        Group(
            "stepslow",
            "Epsilon per steg, lika långsamt som referensen",
            _names("exp5-stepslow", eight),
        ),
        Group("stepfast", "Epsilon per steg, snabbare", _names("exp5-stepfast", eight)),
        two_part("Batch 64", "batch64", "exp2-batch64", "exp4-batch64"),
        two_part("Buffert 100 000", "buffer100k", "exp2-buffer100k", "exp4-buffer100k"),
        two_part("Inlärningstakt 5e-4", "lr5e4", "exp2-lr5e4", "exp4-lr5e4"),
        two_part("Utan Double DQN", "nodouble", "exp2-nodouble", "exp4-nodouble"),
        Group(
            "long",
            "DQN, 2000 episoder (fortsatt referens)",
            _names("exp6-long", eight),
            REFERENCE_KEY,
        ),
        Group("dqn1m", "DQN, 1 000 000 miljösteg", _names("exp8-dqn1m", eight)),
        Group("ppo", "PPO (Zoo), 1 000 000 miljösteg", _names("exp7-ppo", eight)),
        # Bekräftelse med nya frö: alla jämförs mot en egen referens på samma frö.
        Group(FRESH_REFERENCE_KEY, "Referens (frö 9–16)", _names("exp9-ref", fresh)),
        Group("buffer100k9", "Buffert 100 000", _names("exp9-buffer100k", fresh)),
        Group("hidden5129", "Nätverk 512", _names("exp9-hidden512", fresh)),
        Group("ppo9", "PPO (Zoo), 1 000 000 miljösteg", _names("exp9-ppo", fresh)),
        # Tredje frö-set, bara buffert 100 000 mot referensen
        # (plan: docs/detaljer/KALLKRITIK-OPTIMERING.md, avsnitt 4.10).
        Group("ref17", "Referens (frö 17–28)", _names("exp10-ref", third)),
        Group("buffer100k17", "Buffert 100 000", _names("exp10-buffer100k", third)),
        # Optimerarstudien, urval på frö 1–3. Adam är omkörd med ny loggning (samma resultat).
        Group(
            ADAM_KEY,
            "Adam (referens, frö 1–3)",
            _names(SELECTION.run_prefix(OptimizerKind.ADAM, ADAM_LEARNING_RATE), SELECTION.seeds),
        ),
        *(
            SELECTION.group(kind, learning_rate)
            for kind, learning_rates in OPTIMIZER_GRID.items()
            for learning_rate in learning_rates
        ),
        *(CONFIRMATION.group(kind, rate) for kind, rate in CONFIRMATION_CANDIDATES),
    ]
    return {group.key: group for group in groups}


def default_categories() -> tuple[Category, ...]:
    return (
        Category(
            "Utgångsläge",
            "Är referensen bättre än standard?",
            ("standard",),
            reference_key=REFERENCE_KEY,
        ),
        Category(
            "Målnätverket (tau)",
            "Hur snabbt ska målnätverket följa efter?",
            ("tau001", "tau002", "tau004", "tau05"),
            reference_key=REFERENCE_KEY,
        ),
        Category(
            "Nätverksstorlek",
            "Hur många neuroner per lager?",
            ("hidden64", "hidden128", "hidden512"),
            reference_key=REFERENCE_KEY,
        ),
        Category(
            "Utforskning (epsilon)",
            "Hur snabbt ska slumpen tona ut?",
            ("slowepsilon", "stepslow", "stepfast"),
            reference_key=REFERENCE_KEY,
        ),
        Category(
            "Övriga inställningar",
            "Spelar batch, buffert, inlärningstakt eller Double DQN roll?",
            ("batch64", "buffer100k", "lr5e4", "nodouble"),
            reference_key=REFERENCE_KEY,
        ),
        Category(
            "Träningslängd och algoritm",
            "Vad händer med mer träning, och med PPO?",
            ("long", "dqn1m", "ppo"),
            reference_key=REFERENCE_KEY,
        ),
        Category(
            "Bekräftelse med nya frö (9–16)",
            "Håller de bästa kandidaterna på frön som inte valde ut dem?",
            (REFERENCE_KEY, "buffer100k9", "hidden5129", "ppo9"),
            reference_key=FRESH_REFERENCE_KEY,
        ),
        Category(
            "Bekräftelse, tredje frö-set (17–28)",
            "Håller buffert 100 000 på tolv nya frö, mot en förutbestämd regel?",
            ("ref17", "buffer100k17"),
            reference_key="ref17",
        ),
        *_optimizer_categories(),
        Category(
            "Optimerare: bekräftelse (frö 9–16)",
            "Håller de tre kandidaterna mot Adam på frön som inte valde ut dem?",
            tuple(CONFIRMATION.group_key(kind, rate) for kind, rate in CONFIRMATION_CANDIDATES),
            reference_key=FRESH_REFERENCE_KEY,
        ),
    )


def _optimizer_categories() -> tuple[Category, ...]:
    """En kategori per optimerare, alla mot Adam omkörd på samma frö (1–3)."""
    return tuple(
        Category(
            f"Optimerare: {LABELS[kind]}",
            f"Hur går {LABELS[kind]} mot Adam, vid tre inlärningstakter?",
            tuple(SELECTION.group_key(kind, rate) for rate in learning_rates),
            reference_key=ADAM_KEY,
        )
        for kind, learning_rates in OPTIMIZER_GRID.items()
    )
