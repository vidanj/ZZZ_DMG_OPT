"""Agent loading and full build stat aggregation.

Loads the preset agent list from ``data/agents.json`` (v1 shipped only the DUMMY
agent — Ellen's values, per Decision #1) and aggregates a complete build:

    agent base stats (incl. max core skill bonuses)
    + W-Engine (separate database, passed in explicitly — swap freely)
    + drive discs (validated mains + substat rolls)
    -> BuildStats (plain numbers ready for formulas.py)

Engines are deliberately *not* embedded in the agent: an agent only names a
``default_engine`` key, and :func:`aggregate_build` takes the engine as its
own argument so the same agent is trivially tested with different engines.

Bucket rules enforced here (plan §2):

- ATK% scales only (agent base + core flat ATK + engine base); flat ATK from
  discs is added after — the buckets never mix.
- "Attribute DMG%" from a slot-5 disc main lands in the DMG% bonus bracket
  only when the disc's ``element`` matches the agent's attack attribute
  (optimizer_plan.md §11 E1). A disc without an element (legacy data) keeps
  the original assume-it-matches behavior.
- Stats irrelevant to direct-hit damage (HP, DEF, Anomaly, Impact, Energy
  Regen) are aggregated into ``BuildStats.other`` so nothing is silently
  dropped, but they do not affect the damage math in v1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from .constants import Constants
from .discs import (
    Disc, DiscData, DiscSet, disc_stats, set_bonus_stats, set_gated_4pc_stats,
)
from .enemies import ELEMENTS
from .engines import Engine
from . import formulas

#: Default location of the agent data file, relative to this package.
DATA_FILE = Path(__file__).parent / "data" / "agents.json"


class AgentError(ValueError):
    """Raised for invalid agent data files or invalid build descriptions."""


#: Effect kinds a kit buff (core passive / mindscape / team buff) may carry.
#: Only damage-relevant effects are modeled (project convention): stat buffs
#: and enemy debuffs. Motion-value increases (skill Lv. +N) are documented in
#: notes but never modeled — the user enters multipliers manually.
#: Anomaly-mode kinds (Phase 5e): ``anomaly_buff`` joins the separate
#: Anomaly/Disorder "Buff Multiplier" bracket, ``disorder_mult_add`` adds to
#: the Disorder/Vortex burst base multiplier, ``anomaly_proficiency`` adds
#: flat AP.
#: Rupture kinds (Phase 5 Rupture): ``sheer_force`` adds flat Sheer Force,
#: ``hp_pct`` joins the combat Max-HP% bracket (multiplies the finished HP
#: panel, like Combat ATK%), ``sheer_dmg`` joins the dedicated Sheer DMG
#: bracket. ``def_red`` reduces enemy DEF (multiplicative with PEN Ratio in
#: the DEF zone — Sheer damage ignores DEF, so it matters in direct/anomaly
#: modes only).
#: Lumiflux kind (3.1, Remielle): ``refringe`` enhances a *teammate's*
#: Anomaly Effect Strength and forms its OWN multiplicative zone (see
#: :func:`~.formulas.refringe_mult`), kept apart from the additive
#: ``anomaly_buff`` bracket so a Refringe provider and ordinary
#: "Anomaly DMG +X%" buffs never dilute each other.
#: Anomaly-crit kinds (3.3, Phoenix's Sear): ``anomaly_crit_rate`` /
#: ``anomaly_crit_dmg`` let ANOMALY damage crit. They form their own
#: multiplicative zone ``1 + min(rate, cap) × dmg`` in the anomaly modes
#: (the datamine's ``anomaly_crit_mult_``, also used by Jane Doe), and are
#: deliberately separate from ``crit_rate``/``crit_dmg``: a build's CRIT
#: stats never reach anomaly damage.
#: ``anomaly_hits_add`` (Phoenix M2: Burn lasts 2s longer) adds procs to
#: the full-duration count of a plain anomaly; ``impact_pct`` is one of
#: the SCALING_ONLY_KINDS below.
#: ``abloom_ratio`` (3.4, Vivian's Potential: "Abloom DMG ratio +20%")
#: scales Vivian's AP-scaled Abloom multiplier by ``(1 + Σ ratio)`` — on
#: top of her M2's ×1.30 (multiplicative, user decision 2026-12-02,
#: PROVISIONAL). ``disorder_stun_floor`` (3.5, Kafka's core) raises the
#: Stun DMG Multiplier of DISORDER damage to at least ``1 + value``,
#: stunned or not ("an additional 40% special Stun DMG Multiplier ... if
#: already Stunned and no higher than 140%, treated as 140%"); several
#: sources combine by MAX, never by sum.
KIT_EFFECT_KINDS = ("crit_rate", "crit_dmg", "dmg_bonus", "res_shred",
                    "dmg_taken", "flat_atk", "atk_pct", "daze_bonus",
                    "anomaly_buff", "disorder_mult_add",
                    "anomaly_proficiency", "pen_ratio",
                    "sheer_force", "hp_pct", "sheer_dmg", "def_red",
                    "refringe", "anomaly_crit_rate", "anomaly_crit_dmg",
                    "anomaly_hits_add", "impact_pct",
                    "abloom_ratio", "disorder_stun_floor")

#: Kinds with NO damage term: they raise a stat of their OWNER that one of
#: the owner's real-time scaling inputs reads (``EffectScaling.realtime``).
#: Lighter's Morale-consumption Impact% feeds his Impact-scaled Elation.
#: The calculation never adds them to the damage totals.
SCALING_ONLY_KINDS = ("impact_pct",)

#: Calculation modes an effect may be gated to via its ``modes`` list.
#: An effect without ``modes`` applies in every mode (original behavior).
KIT_EFFECT_MODES = ("direct", "anomaly", "disorder", "vortex", "sheer")

#: Kit scaling inputs (``EffectScaling.input``) whose value is a PERCENT
#: stat, and so is read here as a fraction — 0.78 is 78% CRIT Rate. Every
#: other input (initial_atk, initial_max_hp, impact, initial_energy_regen,
#: sheer_force, ...) is the raw panel number.
PERCENT_SCALING_INPUTS = ("initial_crit_rate", "initial_crit_dmg",
                          "pen_ratio")

#: The one scaling input the ENGINE resolves instead of the user: the
#: owner's total combat CRIT DMG (panel + every combat buff). Anby S's
#: Silver Star grants Aftershocks 35% of it, and the in-game value
#: includes buffs no UI form can know up front (support mindscapes, disc
#: squad sets, the equipper's own W-Engine), so asking for it by hand was
#: the single largest source of error — CONFIRMED in-game 2026-08-02.
#: Self-referential by construction: an effect scaling on this input is
#: excluded from its own input. NOT in PERCENT_SCALING_INPUTS — no box is
#: ever rendered for it, so there is no unit to police.
TOTAL_CRIT_DMG_INPUT = "total_crit_dmg"

#: The CRIT Rate twin of TOTAL_CRIT_DMG_INPUT: the owner's total combat
#: CRIT Rate. Severian's Optimal Setup — "for every 1% CRIT Rate Severian
#: has, his ATK increases by 8.5" — has no "initial" in it, the wording
#: Anby S's Silver Star used before the in-game test proved it reads the
#: combat total. Only valid on a ``flat_atk`` effect gated to the
#: crit-capable modes (direct / sheer): the anomaly modes compute no CRIT
#: Rate total, so it is resolved by calculate() / calculate_sheer() once
#: every CRIT Rate source is summed, and the ATK follows from it.
TOTAL_CRIT_RATE_INPUT = "total_crit_rate"

#: Scaling inputs the calculator resolves itself — never asked of the user.
ENGINE_RESOLVED_INPUTS = (TOTAL_CRIT_DMG_INPUT, TOTAL_CRIT_RATE_INPUT)

#: Scaling inputs an effect may read in REAL TIME (``EffectScaling.
#: realtime``), mapped to the owner stat they stand for. The user enters
#: the owner's PANEL value; the calculator adds the owner's own combat
#: bonuses to that stat — their W-Engine's parts and their own active kit
#: effects — before resolving. Only kits whose text lacks "initial" read
#: real time (Qingyi / Lighter Impact, Yuzuha AM, Rina PEN Ratio, Remielle
#: AP, Anby S's support-role CRIT DMG). Squad buffs from OTHER supports
#: that raise a support's stat are not added: the data cannot tell an
#: "all squad members" buff from an "on-field character" one.
REALTIME_SCALING_STATS = {
    "impact": "impact",
    "anomaly_mastery": "anomaly_mastery",
    "anomaly_proficiency": "anomaly_proficiency",
    "initial_crit_dmg": "crit_dmg",
    "pen_ratio": "pen_ratio",
}

#: Attacker-role slots a team buff may mirror (``self_duplicate_of``).
#: See :class:`KitBuff` for why the duplication exists.
SELF_DUPLICATE_SLOTS = ("core_passive", "additional_ability", "potential")

#: Keys a rider's ``requires`` object may carry (see ``Agent.riders``):
#: the mindscape level that must be active, or the lowest Potential level.
RIDER_REQUIRES_KEYS = ("mindscape", "potential_min")

#: The game's agent Specialties, as used by ``Agent.specialty`` and by the
#: specialty lists inside a buff ``condition``. ``armorer`` is the 7th
#: (Claret, 2.x): no Armorer is in the roster and their Sharp DMG /
#: Laceration formula is not modeled, but Koleda's Potential-widened
#: ability requirement names it.
SPECIALTIES = ("attack", "stun", "anomaly", "support", "defense", "rupture",
               "armorer")

#: Keys a kit buff's ``condition`` object may carry. Every real ZZZ
#: Additional Ability requirement is a DISJUNCTION — "an Attack character
#: OR one sharing the same Faction" — so more than one key may appear and
#: they are OR-ed: the requirement is met when ANY holds. Modeling only
#: one clause is what mis-stated 10 agents' requirements (audit against
#: the nanoka 3.1 ability text, 2026-08-02).
#:
#: - ``teammate_specialty_any_of``: list of specialties, any of which a
#:   squadmate may have.
#: - ``teammate_shares_attribute``: a squadmate shares the owner's
#:   Attribute (Trigger, Yanagi — "shares the same attribute").
#: - ``teammate_shares_faction``: a squadmate shares the owner's Faction
#:   (Lighter, Qingyi, Norma… — "shares the same Faction").
#: - ``teammate_shares_attribute_or_faction``: either of the two above
#:   (Ellen, Lycaon, Nekomata, Rina…).
#: - ``potential_adds_specialty``: specialties the requirement ALSO
#:   accepts once the owner's Potential is unlocked. Kept separate from
#:   ``teammate_specialty_any_of`` because the base requirement is what
#:   every account has; encoding the widened form as the base is exactly
#:   the error found in Lycaon and Ellen.
#:
#: An ability with NO stated machine-checkable requirement (Caesar's
#: "can activate Defensive Assist" is a per-agent capability, not a
#: specialty) carries no ``condition`` at all: the front end then shows a
#: plain manual checkbox and the requirement lives in the buff's note.
CONDITION_KEYS = ("teammate_specialty_any_of", "teammate_shares_attribute",
                  "teammate_shares_faction",
                  "teammate_shares_attribute_or_faction",
                  "potential_adds_specialty")

#: Above this, a percent-typed scaling input can only be a percentage
#: typed into a fraction field (a panel stat of 500% is not a build) —
#: worth an error naming the unit, because the value would otherwise pass
#: silently: kit scaling caps hide it in the damage number, while the
#: optimizer turns it into a panel minimum no build can ever meet.
PERCENT_SCALING_INPUT_MAX = 5.0

#: The Lumiflux attribute (Remielle, 3.1): a special attribute OUTSIDE the
#: enemy-RES element list. Lumiflux damage undergoes ATTRIBUTE MUTATION —
#: it is treated as the attribute of the next agent in the squad — so a
#: Lumiflux agent's calculations take a runtime ``mutated_element`` (one of
#: ELEMENTS) instead of reading the attribute directly. Bosses never need a
#: "lumiflux" RES entry.
LUMIFLUX = "lumiflux"

#: Stat kinds ``core_skill_bonuses`` may carry (datamined coreStats at max
#: core rank). ``base_atk``/``base_hp`` are flat additions to the percent-
#: scaling base buckets; ``hp_pct`` joins the sheet HP% bracket (Zhao);
#: ``pen_ratio`` feeds the DEF zone (Rina); ``impact``/``energy_regen``
#: are flat additions to those base stats (panel/constraints only).
_CORE_BONUS_KINDS = frozenset({
    "base_atk", "base_hp", "crit_rate", "crit_dmg",
    "anomaly_proficiency", "anomaly_mastery",
    "impact", "energy_regen", "hp_pct", "pen_ratio",
})


@dataclass(frozen=True)
class EffectScaling:
    """A kit effect whose value scales with a build stat of its OWNER.

    Pilot: Zhao — her squad buffs scale with her initial Max HP, so the
    support entry asks for that number (``input`` names it) and the value
    resolves as ``base + floor(max(x - threshold, 0) / per_step) ×
    per_value``, clamped to ``cap`` when one is set.

    ``realtime`` marks an input that reads the owner's COMBAT stat, not the
    initial one (see ``REALTIME_SCALING_STATS``): the entered panel value
    gets the owner's own engine/kit combat bonuses added before resolving.
    """

    input: str                # e.g. "initial_max_hp" (asked at runtime)
    base: float = 0.0
    threshold: float = 0.0
    per_step: float = 1.0
    per_value: float = 0.0
    cap: float | None = None
    realtime: bool = False

    def resolve(self, x: float) -> float:
        # 1e-9 guard: fractional steps (Velina: 0.01 Energy Regen) would
        # otherwise lose a step to float error ((1.92-1.2)//0.01 -> 71).
        steps = (max(x - self.threshold, 0.0) + 1e-9) // self.per_step
        value = self.base + steps * self.per_value
        return min(value, self.cap) if self.cap is not None else value


@dataclass(frozen=True)
class KitEffect:
    """One damage-relevant effect of a kit buff, per active stack.

    ``kind`` routes the value into the damage formula: ``crit_rate`` /
    ``crit_dmg`` add to the crit totals, ``dmg_bonus`` joins the additive
    DMG% bracket, ``res_shred`` adds enemy RES ignore, ``dmg_taken`` adds
    a "DMG taken" bracket entry, ``flat_atk`` adds flat ATK to the final
    panel, ``daze_bonus`` adds to the stunned-state multiplier. Values are
    fractions per stack (``flat_atk`` is a plain number).

    ``skill_tag`` gates the effect to hits of that damage type (e.g.
    Nekomata's Catwalk applies only to EX Specials). ``scaling`` replaces
    the fixed ``value`` with an owner-stat-scaled one (see
    :class:`EffectScaling`).

    ``modes`` gates the effect to calculation modes (``direct`` /
    ``anomaly`` / ``disorder`` / ``vortex``); ``None`` applies everywhere.
    ``element`` gates it to damage dealt as that element; ``element_not``
    to damage dealt as any OTHER element (Lycaon: "DMG from other
    attributes +30%"). An effect that
    EXPLICITLY lists a disorder/vortex mode skips the element check there
    (those bursts deal another element on the kit owner's behalf); an
    effect without ``modes`` stays element-checked in every mode.

    ``at_max_stacks`` marks an effect that fires only when the buff is at
    FULL stacks, at its plain value (never multiplied by the stack count)
    — the kit analog of the disc sets' ``at_max_extra`` (e.g. Ellen's
    Potential: the Ice RES ignore applies only at 10 Rising Storm stacks,
    while the sibling CRIT DMG effect is per-stack).

    ``squad`` (Potential levels only) marks an effect that reaches the
    whole squad, so it also applies when the owner is an off-field
    SUPPORT (Koleda's "all Agents deal 35% more damage"). Unmarked
    potential effects are self-only (Rina's own PEN Ratio). The on-field
    owner always gets every effect — the squad includes them.

    ``abloom_only`` gates the effect to Abloom instances: anomaly mode
    with Vivian's ``abloom`` or an ``anomaly_mult_override`` (Phoenix's
    Abloom CRIT DMG +40% and her M6 DEF ignore).

    ``specialties`` gates the effect to an ON-FIELD agent of one of those
    Specialties — the RECEIVER, not the owner (Robin's "all Stun
    characters in the squad gain 800 ATK").

    ``disorder_variants`` gates the effect to the owner's own partial-
    Disorder variants (see :class:`DisorderVariant`): it applies only in
    Disorder mode while ``config.disorder_variant`` is one of these keys
    (Kafka's M1 "Lightning Surge ignores 15% RES", not her Polarity).

    ``disorder_replaced`` gates the effect to Disorders on one of these
    anomaly STATUSES: it applies only in Disorder mode while
    ``config.disorder_replaced`` (the anomaly being replaced — for a
    partial Disorder, the one on the enemy) is in the list. Vivian's
    Prophetic Tears: "the Corruption status' Disorder DMG +12%" =
    ``["ether"]``. The plain ``element`` gate cannot say this: an effect
    listing a disorder mode skips it (see above). Only valid with
    ``modes`` exactly ``["disorder"]``.
    """

    kind: str
    value: float = 0.0
    skill_tag: str | None = None
    scaling: EffectScaling | None = None
    modes: tuple[str, ...] | None = None
    element: str | None = None
    at_max_stacks: bool = False
    squad: bool = False
    abloom_only: bool = False
    element_not: str | None = None
    specialties: tuple[str, ...] | None = None
    disorder_variants: tuple[str, ...] | None = None
    disorder_replaced: tuple[str, ...] | None = None


@dataclass(frozen=True)
class KitBuff:
    """A conditional kit effect group (core passive, mindscape, additional
    ability, or team buff).

    Active stacks are a runtime input (0..``max_stacks``); ``max_stacks``
    of 1 means a plain on/off effect (the UI shows a checkbox).
    ``condition`` optionally describes a team-composition requirement as
    data (e.g. ``{"teammate_specialty_any_of": ["attack"]}`` or
    ``{"teammate_shares_attribute_or_faction": true}``) — the front ends
    use it to pre-check the toggle; the calculation itself always obeys
    the user's runtime choice.

    ``self_duplicate_of`` (team buffs only) names the attacker-role slot
    this buff mirrors — ``"core_passive"``, ``"additional_ability"`` or
    ``"potential"``. Anby S's kit exists twice, once for each role: her
    Silver Star CRIT DMG is a core passive when she is on-field and a
    team buff when she supports. The two are the SAME in-game effect, so
    activating both double-counts it (an in-game calibration on
    2026-08-02 found a build doing exactly that). Front ends hide these
    rows when the owner is the on-field agent, and ``api.calculate``
    rejects the pair outright.

    ``requires`` (riders only — see ``Agent.riders``) names the kit
    unlock the rider needs: ``{"mindscape": 2}`` or
    ``{"potential_min": 1}``.
    """

    name: str
    max_stacks: int
    effects: tuple[KitEffect, ...]
    note: str = ""
    condition: dict | None = None
    self_duplicate_of: str | None = None
    requires: dict | None = None

    def squad_part(self) -> KitBuff | None:
        """This buff cut down to its ``squad`` effects, or ``None`` if it
        has none — what an off-field support's Potential level delivers."""
        effects = tuple(e for e in self.effects if e.squad)
        return replace(self, effects=effects) if effects else None


@dataclass(frozen=True)
class Mindscape:
    """One Mindscape Cinema level (M1-M6), modeled or documentation-only.

    ``buff`` is ``None`` for levels with no damage-relevant effect (energy,
    motion values, QoL) — they stay in the data so the kit is complete, but
    the calculation ignores them (see ``note`` for why).

    Also reused for POTENTIAL AWAKENING levels (P1-P6): a potential is one
    named upgrade track whose levels REPLACE each other (the user owns
    exactly one level), so each level is stored as its own entry and the
    calculation activates at most one — see :class:`Agent.potentials`.
    """

    level: int
    name: str
    buff: KitBuff | None = None
    note: str = ""


@dataclass(frozen=True)
class LuminizeSkill:
    """One Remielle skill that fires Luminize instances.

    ``multiplier`` is the skill's own value at max skill level; the
    Luminize instance's multiplier is that times
    ``(1 + ap_scaling × her AP)`` — see :class:`LuminizeData`.
    """

    key: str
    name: str
    multiplier: float
    consumes_voidflares: bool = False
    note: str = ""


@dataclass(frozen=True)
class LuminizeData:
    """A Lumiflux agent's Luminize table (``luminize`` block).

    Present only on agents whose stored-anomaly payload is modeled as its
    own calculation mode (Remielle). ``ap_scaling`` is MULTIPLICATIVE on
    the skill multiplier, not additive. ``m1_res_ignore`` is the
    All-Attribute RES her M1 (Naive Oath) ignores on Luminize only.
    """

    ap_scaling: float
    m4_multiplier: float
    max_voidflares: int
    skills: dict[str, LuminizeSkill] = field(default_factory=dict)
    note: str = ""
    m1_res_ignore: float = 0.0

    def multiplier(self, skill_key: str, anomaly_proficiency: float,
                   m4: bool = False) -> float:
        """The Luminize instance's anomaly multiplier.

        Raises:
            AgentError: unknown skill key or negative AP.
        """
        skill = self.skills.get(skill_key)
        if skill is None:
            raise AgentError(
                f"Unknown Luminize skill {skill_key!r}; "
                f"options: {sorted(self.skills)}"
            )
        if anomaly_proficiency < 0:
            raise AgentError("Anomaly Proficiency must be >= 0")
        mult = skill.multiplier * (1.0 + self.ap_scaling * anomaly_proficiency)
        return mult * (self.m4_multiplier if m4 else 1.0)


@dataclass(frozen=True)
class DisorderVariant:
    """One PARTIAL Disorder an agent's skill fires (``disorder_variants``).

    Generalises Yanagi's Polarity Disorder: the trigger deals ``fraction``
    of a Disorder on the enemy's EXISTING anomaly (same element allowed,
    nothing is consumed) plus an AP term — per trigger the burst
    multiplier is ``fraction × (base + time decay) + Disorder-mult
    additives at FULL + ap_coeff × AP / 100``, the rule calibrated in-game
    on Yanagi 2026-07-05. ``ap_coeff`` is the datamine's display "X% of
    Anomaly Proficiency" / 10000 at skill Lv. 12 (Yanagi's 3200% = 0.32).

    ``requires_mindscape`` names the Mindscape that unlocks the trigger
    (Kafka's M4 Lightning Surge). The API refuses the variant without
    that toggle when the mindscape HAS one; a documentation-only
    mindscape cannot be ticked, so there picking the variant is the
    user's ownership declaration (front ends label it with the level).
    """

    key: str
    name: str
    fraction: float
    ap_coeff: float = 0.0
    requires_mindscape: int | None = None
    note: str = ""


@dataclass(frozen=True)
class Agent:
    """Preset agent at Lv. 60 with max core skill.

    ``base_atk`` already *excludes* core bonuses; use :meth:`total_base_atk`
    for the ATK%-scaling agent bucket (same for ``base_hp`` /
    :meth:`total_base_hp`). The engine is *not* part of the agent —
    ``default_engine`` only names a key in ``data/engines.json``.

    ``sheer_force_hp_conversion`` is the Rupture HP → Sheer Force rate:
    only Yixuan converts HP (0.10); it is 0 for everyone else, so the HP
    term of :func:`~.formulas.sheer_force` vanishes.
    """

    key: str
    name: str
    attribute: str
    level: int
    base_hp: float
    base_atk: float
    base_def: float
    base_anomaly_mastery: float
    base_anomaly_proficiency: float
    core_bonus_atk: float
    core_bonus_crit_rate: float
    core_bonus_anomaly_proficiency: float
    core_bonus_anomaly_mastery: float
    default_engine: str
    core_bonus_hp: float = 0.0
    # Base Impact / Energy Regen (Lv. 60 panel values, datamined): read
    # only by the optimizer's min-stat constraints (Impact / Energy Regen
    # panel totals) — neither stat affects the modeled damage.
    base_impact: float = 0.0
    base_energy_regen: float = 0.0
    # Core stat boosts beyond ATK/HP/CRIT/AP/AM (datamined coreStats at
    # max rank): flat Impact (stunners +18), flat Energy Regen (+0.36),
    # sheet HP% (Zhao +18% — joins the disc HP% bracket), and PEN Ratio
    # (Rina +14.4% — feeds the DEF zone like disc PEN Ratio).
    core_bonus_impact: float = 0.0
    core_bonus_energy_regen: float = 0.0
    core_bonus_hp_pct: float = 0.0
    core_bonus_pen_ratio: float = 0.0
    # Core stat boost kinds beyond the classic ATK/CRIT Rate pairs: Seed's
    # core grants CRIT DMG (+28.8% at max rank) — added to the base CRIT
    # DMG exactly like core CRIT Rate adds to base CRIT Rate.
    core_bonus_crit_dmg: float = 0.0
    sheer_force_hp_conversion: float = 0.0
    specialty: str = ""          # attack / stun / anomaly / support / defense / rupture
    faction: str | None = None
    core_passive: KitBuff | None = None
    additional_ability: KitBuff | None = None
    mindscapes: dict[int, Mindscape] = field(default_factory=dict)
    team_buffs: tuple[KitBuff, ...] = ()
    # Self-only kit parts that need their OWN toggle beside the slot they
    # belong to: a squad-composition clause of a core (Severian's +30% DMG
    # with another Wind agent) or a one-hit rider of a mindscape/Potential
    # (Starlight Billy M2's Turbocharged Cool Wheelie). Each may carry a
    # ``condition`` (pre-checks the toggle) and ``requires`` (the unlock
    # the API checks against the active mindscapes / Potential level).
    riders: tuple[KitBuff, ...] = ()
    # Potential Awakening (2.x system, mindscape-like): one named track
    # whose levels replace each other — the user activates at most ONE
    # level (their unlocked one). Levels without damage-relevant effects
    # are documentation-only, exactly like mindscapes.
    potential_name: str = ""
    potential_note: str = ""
    potentials: dict[int, Mindscape] = field(default_factory=dict)
    # Lumiflux only: the Luminize skill table (Remielle). ``None`` for
    # every other agent — the Luminize mode refuses to run without it.
    luminize: LuminizeData | None = None
    # Partial-Disorder triggers of the agent's own skills (Kafka's
    # Polarity Disorder and Lightning Surges), keyed, in data order.
    # Empty for everyone else; Yanagi keeps her legacy polarity path.
    disorder_variants: dict[str, DisorderVariant] = field(default_factory=dict)

    def total_base_atk(self) -> float:
        """Agent-side base ATK bucket: own base + flat core skill ATK."""
        return self.base_atk + self.core_bonus_atk

    def total_base_hp(self) -> float:
        """Agent-side base HP bucket: own base + flat core skill HP.

        Core flat HP (Yixuan's +420) is *base* HP — it scales with HP%,
        exactly like core flat ATK scales with ATK% (datamine: core flat
        hp/atk enter the base bucket; only hp_/atk_ core boosts are
        initial-bracket).
        """
        return self.base_hp + self.core_bonus_hp


@dataclass
class BuildStats:
    """Aggregated build totals, ready to feed ``formulas.py``.

    Attributes:
        atk: Final ATK (all buckets combined).
        crit_rate: Total CRIT Rate (uncapped — the formula layer caps it).
        crit_dmg: Total CRIT DMG.
        pen_ratio / pen_flat: Penetration stats for the DEF zone.
        anomaly_proficiency: Total AP (agent base + core + engine + discs).
        anomaly_mastery: Total AM (buildup speed — informational; not part
            of the per-proc damage formula).
        dmg_bonuses: DMG% bracket contributions (attribute DMG% from discs
            and sets, plus generic DMG%; external buffs are appended by the
            API layer).
        generic_dmg_bonuses: The element-agnostic subset of
            ``dmg_bonuses`` (generic "DMG%", e.g. Fanged Metal 4pc). It
            reaches EVERY damage the agent deals — including a Disorder /
            Vortex dealt as another element, where the attribute part does
            not apply.
        hp: Panel Max HP: ``hp_base × (1 + hp_pct) + hp_flat``. Team HP%
            buffs multiply this finished panel at the API layer (combat
            bracket, like Combat ATK%). Feeds Sheer Force (Phase 5 Rupture).
        hp_base: Agent base HP + core flat HP (the HP%-scaling bucket).
        hp_pct: Sheet HP% total (disc mains/subs + engine advanced stat).
        hp_flat: Flat HP total (disc mains/subs) — added after HP%.
        sheer_dmg_bonuses: Dedicated Sheer DMG bracket entries from the
            build itself (Yunkui Tales 4pc's "at 3 stacks Sheer DMG +10%"
            — calibrated in-game 2026-07-10); the API adds kit/engine/
            external entries on top. Only the sheer mode reads it.
        other: Aggregated stats that don't affect damage in v1.
    """

    atk: float
    crit_rate: float
    crit_dmg: float
    pen_ratio: float
    pen_flat: float
    anomaly_proficiency: float = 0.0
    anomaly_mastery: float = 0.0
    dmg_bonuses: list[float] = field(default_factory=list)
    generic_dmg_bonuses: list[float] = field(default_factory=list)
    hp: float = 0.0
    hp_base: float = 0.0
    hp_pct: float = 0.0
    hp_flat: float = 0.0
    sheer_dmg_bonuses: list[float] = field(default_factory=list)
    other: dict[str, float] = field(default_factory=dict)
    # Panel ATK before the combat bracket, and that bracket's sum — kept
    # separate so team ATK% buffs can join the same additive bracket
    # (in-game finding 2026-07-03): atk = atk_pre_combat × (1 + bracket).
    atk_pre_combat: float = 0.0
    combat_atk_pct: float = 0.0


def _parse_kit_buff(raw, where: str, allow_squad: bool = False,
                    rider: bool = False) -> KitBuff:
    """Validate and build one kit buff (core passive / modeled mindscape).

    ``allow_squad`` is True only for Potential levels — the one slot whose
    effects may be marked ``squad`` (everywhere else the slot itself says
    who it reaches: team buffs are squad-wide, the rest are self-only).
    ``rider`` is True only for ``riders`` entries — the one slot that may
    carry ``requires`` (and never ``self_duplicate_of``).

    Raises:
        AgentError: missing name, bad stacks, unknown effect kind, a
            non-positive value, or ``squad`` outside a Potential level.
    """
    if not isinstance(raw, dict):
        raise AgentError(f"{where} must be an object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise AgentError(f"{where} is missing a valid 'name'")
    max_stacks = raw.get("max_stacks", 1)
    if isinstance(max_stacks, bool) or not isinstance(max_stacks, int) or max_stacks < 1:
        raise AgentError(f"{where}: 'max_stacks' must be an integer >= 1")
    effects_raw = raw.get("effects")
    if not isinstance(effects_raw, list) or not effects_raw:
        raise AgentError(f"{where}: 'effects' must be a non-empty list")
    effects: list[KitEffect] = []
    for item in effects_raw:
        if not isinstance(item, dict):
            raise AgentError(f"{where}: effect entries must be objects")
        kind = item.get("kind")
        if kind not in KIT_EFFECT_KINDS:
            raise AgentError(
                f"{where}: unknown effect kind {kind!r}; "
                f"options: {list(KIT_EFFECT_KINDS)}"
            )
        scaling = None
        scaling_raw = item.get("scaling")
        if scaling_raw is not None:
            if not isinstance(scaling_raw, dict) or not isinstance(
                    scaling_raw.get("input"), str):
                raise AgentError(
                    f"{where}: effect 'scaling' must be an object with an "
                    f"'input' name"
                )
            def scale_num(key: str, default: float) -> float:
                v = scaling_raw.get(key, default)
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise AgentError(
                        f"{where}: scaling '{key}' must be a number"
                    )
                return float(v)
            per_step = scale_num("per_step", 1.0)
            if per_step <= 0:
                raise AgentError(f"{where}: scaling 'per_step' must be > 0")
            cap_raw = scaling_raw.get("cap")
            realtime = scaling_raw.get("realtime", False)
            if not isinstance(realtime, bool):
                raise AgentError(f"{where}: scaling 'realtime' must be a boolean")
            if realtime and scaling_raw["input"] not in REALTIME_SCALING_STATS:
                raise AgentError(
                    f"{where}: scaling input {scaling_raw['input']!r} cannot "
                    f"be 'realtime'; options: {list(REALTIME_SCALING_STATS)}"
                )
            if scaling_raw["input"] == TOTAL_CRIT_RATE_INPUT:
                # Resolved only where a CRIT Rate total exists; anywhere
                # else it would be parked and silently never applied.
                gated = item.get("modes")
                if (kind != "flat_atk" or not isinstance(gated, list)
                        or not gated
                        or any(m not in ("direct", "sheer") for m in gated)):
                    raise AgentError(
                        f"{where}: a '{TOTAL_CRIT_RATE_INPUT}' scaling must "
                        f"be a 'flat_atk' effect with 'modes' drawn from "
                        f"['direct', 'sheer']"
                    )
            scaling = EffectScaling(
                input=scaling_raw["input"],
                base=scale_num("base", 0.0),
                threshold=scale_num("threshold", 0.0),
                per_step=per_step,
                per_value=scale_num("per_value", 0.0),
                cap=None if cap_raw is None else scale_num("cap", 0.0),
                realtime=realtime,
            )
            value = 0.0
        else:
            value = item.get("value")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise AgentError(f"{where}: effect 'value' must be positive")
        skill_tag = item.get("skill_tag")
        if skill_tag is not None and (not isinstance(skill_tag, str) or not skill_tag.strip()):
            raise AgentError(f"{where}: effect 'skill_tag' must be a string")
        modes = item.get("modes")
        if modes is not None:
            if (not isinstance(modes, list) or not modes
                    or any(m not in KIT_EFFECT_MODES for m in modes)):
                raise AgentError(
                    f"{where}: effect 'modes' must be a non-empty list from "
                    f"{list(KIT_EFFECT_MODES)}"
                )
            modes = tuple(modes)
        element = item.get("element")
        element_not = item.get("element_not")
        for gate_key, gate in (("element", element),
                               ("element_not", element_not)):
            if gate is not None and gate not in ELEMENTS:
                raise AgentError(
                    f"{where}: effect '{gate_key}' must be one of "
                    f"{list(ELEMENTS)}, got {gate!r}"
                )
        if element is not None and element_not is not None:
            raise AgentError(
                f"{where}: an effect takes 'element' or 'element_not', "
                f"not both"
            )
        flags = {}
        for flag in ("at_max_stacks", "squad", "abloom_only"):
            flags[flag] = item.get(flag, False)
            if not isinstance(flags[flag], bool):
                raise AgentError(
                    f"{where}: effect '{flag}' must be a boolean"
                )
        if flags["squad"] and not allow_squad:
            raise AgentError(
                f"{where}: effect 'squad' is only valid on Potential "
                f"levels (team buffs are squad-wide already)"
            )
        specialties = item.get("specialties")
        if specialties is not None:
            if (not isinstance(specialties, list) or not specialties
                    or any(s not in SPECIALTIES for s in specialties)):
                raise AgentError(
                    f"{where}: effect 'specialties' must be a non-empty list "
                    f"from {list(SPECIALTIES)}"
                )
            specialties = tuple(specialties)
        variants = item.get("disorder_variants")
        if variants is not None:
            # Keys are checked against the owner's own variant block once
            # the whole agent is parsed (load_agents).
            if (not isinstance(variants, list) or not variants
                    or any(not isinstance(v, str) or not v.strip()
                           for v in variants)):
                raise AgentError(
                    f"{where}: effect 'disorder_variants' must be a "
                    f"non-empty list of variant keys"
                )
            variants = tuple(variants)
        replaced = item.get("disorder_replaced")
        if replaced is not None:
            if (not isinstance(replaced, list) or not replaced
                    or any(e not in ELEMENTS for e in replaced)):
                raise AgentError(
                    f"{where}: effect 'disorder_replaced' must be a "
                    f"non-empty list from {list(ELEMENTS)}"
                )
            if modes != ("disorder",):
                raise AgentError(
                    f"{where}: effect 'disorder_replaced' needs 'modes' "
                    f"exactly ['disorder'] (it gates Disorders on a "
                    f"given anomaly status)"
                )
            replaced = tuple(replaced)
        effects.append(KitEffect(kind=kind, value=float(value),
                                 skill_tag=skill_tag, scaling=scaling,
                                 modes=modes, element=element,
                                 at_max_stacks=flags["at_max_stacks"],
                                 squad=flags["squad"],
                                 abloom_only=flags["abloom_only"],
                                 element_not=element_not,
                                 specialties=specialties,
                                 disorder_variants=variants,
                                 disorder_replaced=replaced))
    condition = raw.get("condition")
    if condition is not None:
        if not isinstance(condition, dict) or not condition:
            raise AgentError(
                f"{where}: 'condition' must be a non-empty object (omit it "
                f"entirely for a manually-toggled buff)"
            )
        for ckey, cval in condition.items():
            if ckey not in CONDITION_KEYS:
                raise AgentError(
                    f"{where}: unknown condition key {ckey!r}; "
                    f"options: {list(CONDITION_KEYS)}"
                )
            if ckey in ("teammate_specialty_any_of",
                        "potential_adds_specialty"):
                if (not isinstance(cval, list) or not cval
                        or any(s not in SPECIALTIES for s in cval)):
                    raise AgentError(
                        f"{where}: condition '{ckey}' must be a non-empty "
                        f"list of specialties from {list(SPECIALTIES)}"
                    )
            elif cval is not True:
                raise AgentError(
                    f"{where}: condition '{ckey}' must be true"
                )
    mirrors = raw.get("self_duplicate_of")
    if mirrors is not None and (rider or mirrors not in SELF_DUPLICATE_SLOTS):
        raise AgentError(
            f"{where}: 'self_duplicate_of' must be one of "
            f"{list(SELF_DUPLICATE_SLOTS)} (team buffs only), got {mirrors!r}"
        )
    requires = raw.get("requires")
    if requires is not None:
        if (not rider or not isinstance(requires, dict) or len(requires) != 1
                or not set(requires) <= set(RIDER_REQUIRES_KEYS)):
            raise AgentError(
                f"{where}: 'requires' is only valid on riders, as one of "
                f"{{\"mindscape\": n}} or {{\"potential_min\": n}}"
            )
        (req_key, req_level), = requires.items()
        if (isinstance(req_level, bool) or not isinstance(req_level, int)
                or not 1 <= req_level <= 6):
            raise AgentError(
                f"{where}: 'requires' {req_key} must be an integer 1..6"
            )
    return KitBuff(
        name=name,
        max_stacks=max_stacks,
        effects=tuple(effects),
        self_duplicate_of=mirrors,
        note=str(raw.get("note", "")),
        condition=condition,
        requires=requires,
    )


def _parse_mindscapes(raw, agent_key: str) -> dict[int, Mindscape]:
    """Validate the optional 'mindscapes' block (levels "1".."6").

    A level with an 'effects' list is modeled (parsed as a kit buff);
    a level without one is documentation-only (name + note).
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise AgentError(f"Agent '{agent_key}': 'mindscapes' must be an object")
    mindscapes: dict[int, Mindscape] = {}
    for level_str, entry in raw.items():
        if level_str not in {"1", "2", "3", "4", "5", "6"}:
            raise AgentError(
                f"Agent '{agent_key}': mindscape level must be '1'..'6', "
                f"got {level_str!r}"
            )
        level = int(level_str)
        if not isinstance(entry, dict):
            raise AgentError(
                f"Agent '{agent_key}': mindscape {level} must be an object"
            )
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise AgentError(
                f"Agent '{agent_key}': mindscape {level} is missing a 'name'"
            )
        buff = None
        if entry.get("effects") is not None:
            buff = _parse_kit_buff(
                entry, f"Agent '{agent_key}' mindscape {level}"
            )
        mindscapes[level] = Mindscape(
            level=level,
            name=name,
            buff=buff,
            note=str(entry.get("note", "")),
        )
    return mindscapes


def _parse_potential(raw, agent_key: str) -> tuple[str, str, dict[int, Mindscape]]:
    """Validate the optional 'potential' block.

    Shape: ``{"name": ..., "note": ..., "levels": {"1": {...}, ...}}`` —
    each level entry follows the mindscape shape (a level with an
    'effects' list is modeled; one without is documentation-only).
    Returns ``(name, note, levels)``.
    """
    if raw is None:
        return "", "", {}
    if not isinstance(raw, dict):
        raise AgentError(f"Agent '{agent_key}': 'potential' must be an object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise AgentError(
            f"Agent '{agent_key}': 'potential' is missing a valid 'name'"
        )
    levels_raw = raw.get("levels")
    levels: dict[int, Mindscape] = {}
    if levels_raw is not None:
        if not isinstance(levels_raw, dict):
            raise AgentError(
                f"Agent '{agent_key}': potential 'levels' must be an object"
            )
        for level_str, entry in levels_raw.items():
            if level_str not in {"1", "2", "3", "4", "5", "6"}:
                raise AgentError(
                    f"Agent '{agent_key}': potential level must be '1'..'6', "
                    f"got {level_str!r}"
                )
            level = int(level_str)
            if not isinstance(entry, dict):
                raise AgentError(
                    f"Agent '{agent_key}': potential level {level} must be "
                    f"an object"
                )
            entry_name = entry.get("name")
            if not isinstance(entry_name, str) or not entry_name.strip():
                raise AgentError(
                    f"Agent '{agent_key}': potential level {level} is "
                    f"missing a 'name'"
                )
            buff = None
            if entry.get("effects") is not None:
                buff = _parse_kit_buff(
                    entry, f"Agent '{agent_key}' potential level {level}",
                    allow_squad=True,
                )
            levels[level] = Mindscape(
                level=level,
                name=entry_name,
                buff=buff,
                note=str(entry.get("note", "")),
            )
    return name, str(raw.get("note", "")), levels


def _parse_luminize(raw, agent_key: str) -> LuminizeData | None:
    """Validate the optional 'luminize' block (Lumiflux agents)."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise AgentError(f"Agent '{agent_key}': 'luminize' must be an object")

    def number(key: str, minimum: float = 0.0) -> float:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AgentError(
                f"Agent '{agent_key}': luminize '{key}' must be a number"
            )
        if value < minimum:
            raise AgentError(
                f"Agent '{agent_key}': luminize '{key}' must be >= {minimum}"
            )
        return float(value)

    skills_raw = raw.get("skills")
    if not isinstance(skills_raw, dict) or not skills_raw:
        raise AgentError(
            f"Agent '{agent_key}': luminize 'skills' must be a non-empty "
            f"object of key -> skill"
        )
    skills: dict[str, LuminizeSkill] = {}
    for key, entry in skills_raw.items():
        if not isinstance(entry, dict):
            raise AgentError(
                f"Agent '{agent_key}': luminize skill '{key}' must be an object"
            )
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise AgentError(
                f"Agent '{agent_key}': luminize skill '{key}' needs a 'name'"
            )
        mult = entry.get("multiplier")
        if isinstance(mult, bool) or not isinstance(mult, (int, float)) or mult <= 0:
            raise AgentError(
                f"Agent '{agent_key}': luminize skill '{key}' needs a "
                f"positive 'multiplier'"
            )
        skills[key] = LuminizeSkill(
            key=key, name=name, multiplier=float(mult),
            consumes_voidflares=bool(entry.get("consumes_voidflares", False)),
            note=str(entry.get("note", "")),
        )
    max_vf = raw.get("max_voidflares", 3)
    if isinstance(max_vf, bool) or not isinstance(max_vf, int) or max_vf < 1:
        raise AgentError(
            f"Agent '{agent_key}': luminize 'max_voidflares' must be an "
            f"integer >= 1"
        )
    m1_res_ignore = number("m1_res_ignore")
    if m1_res_ignore > 1:
        raise AgentError(
            f"Agent '{agent_key}': luminize 'm1_res_ignore' must be a "
            f"fraction <= 1"
        )
    return LuminizeData(
        ap_scaling=number("ap_scaling"),
        m4_multiplier=number("m4_multiplier", minimum=1.0),
        max_voidflares=max_vf,
        skills=skills,
        note=str(raw.get("note", "")),
        m1_res_ignore=m1_res_ignore,
    )


def _parse_disorder_variants(raw, agent_key: str,
                             mindscapes: dict[int, Mindscape]
                             ) -> dict[str, DisorderVariant]:
    """Validate the optional 'disorder_variants' list (Kafka).

    Each entry: ``{"key", "name", "fraction" (0 < f <= 1), "ap_coeff"
    (>= 0, default 0), "requires_mindscape" (optional 1..6, must be a
    defined mindscape), "note"}``.
    """
    if raw is None:
        return {}
    where = f"Agent '{agent_key}' disorder_variants"
    if not isinstance(raw, list) or not raw:
        raise AgentError(f"{where} must be a non-empty list")
    variants: dict[str, DisorderVariant] = {}
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise AgentError(f"{where}[{i}] must be an object")
        key = entry.get("key")
        if not isinstance(key, str) or not key.strip():
            raise AgentError(f"{where}[{i}] needs a 'key'")
        if key in variants:
            raise AgentError(f"{where}: duplicate key {key!r}")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise AgentError(f"{where} '{key}' needs a 'name'")
        fraction = entry.get("fraction")
        if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
                or not 0 < fraction <= 1):
            raise AgentError(
                f"{where} '{key}': 'fraction' must be a number in (0, 1]"
            )
        ap_coeff = entry.get("ap_coeff", 0.0)
        if (isinstance(ap_coeff, bool) or not isinstance(ap_coeff, (int, float))
                or ap_coeff < 0):
            raise AgentError(f"{where} '{key}': 'ap_coeff' must be >= 0")
        requires = entry.get("requires_mindscape")
        if requires is not None and (
                isinstance(requires, bool) or not isinstance(requires, int)
                or requires not in mindscapes):
            raise AgentError(
                f"{where} '{key}': 'requires_mindscape' must name one of the "
                f"agent's mindscapes {sorted(mindscapes)}"
            )
        variants[key] = DisorderVariant(
            key=key, name=name, fraction=float(fraction),
            ap_coeff=float(ap_coeff), requires_mindscape=requires,
            note=str(entry.get("note", "")),
        )
    return variants


def load_agents(path: Path = DATA_FILE) -> dict[str, Agent]:
    """Load and validate the preset agent list.

    Raises:
        AgentError: if the file is missing, malformed, or an entry is invalid.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise AgentError(f"Agent data file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise AgentError(f"Agent data file is not valid JSON: {exc}") from None

    entries = raw.get("agents")
    if not isinstance(entries, dict) or not entries:
        raise AgentError("'agents' must be a non-empty object of key -> agent")

    def number(entry: dict, key: str, agent_key: str, minimum: float = 0.0) -> float:
        value = entry.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AgentError(f"Agent '{agent_key}': '{key}' must be a number")
        if value < minimum:
            raise AgentError(f"Agent '{agent_key}': '{key}' must be >= {minimum}")
        return float(value)

    agents: dict[str, Agent] = {}
    for key, entry in entries.items():
        if not isinstance(entry, dict):
            raise AgentError(f"Agent '{key}' must be an object")

        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise AgentError(f"Agent '{key}' is missing a valid 'name'")

        attribute = entry.get("attribute")
        if attribute not in ELEMENTS and attribute != LUMIFLUX:
            raise AgentError(
                f"Agent '{key}': 'attribute' must be one of "
                f"{[*ELEMENTS, LUMIFLUX]}, got {attribute!r}"
            )

        core = entry.get("core_skill_bonuses", {})
        if not isinstance(core, dict):
            raise AgentError(f"Agent '{key}': 'core_skill_bonuses' must be an object")
        unknown_core = set(core) - _CORE_BONUS_KINDS
        if unknown_core:
            # A typo here would be DROPPED silently (found the hard way:
            # Rina's core PEN Ratio sat unread for a week) — hard-fail.
            raise AgentError(
                f"Agent '{key}': unknown core_skill_bonuses "
                f"{sorted(unknown_core)}; kinds: {sorted(_CORE_BONUS_KINDS)}"
            )

        default_engine = entry.get("default_engine")
        if not isinstance(default_engine, str) or not default_engine.strip():
            raise AgentError(
                f"Agent '{key}' is missing 'default_engine' (a key into "
                f"data/engines.json)"
            )

        core_passive = None
        if entry.get("core_passive") is not None:
            core_passive = _parse_kit_buff(
                entry["core_passive"], f"Agent '{key}' core_passive"
            )
        additional_ability = None
        if entry.get("additional_ability") is not None:
            additional_ability = _parse_kit_buff(
                entry["additional_ability"], f"Agent '{key}' additional_ability"
            )
        mindscapes = _parse_mindscapes(entry.get("mindscapes"), key)
        potential_name, potential_note, potentials = _parse_potential(
            entry.get("potential"), key
        )

        team_buffs_raw = entry.get("team_buffs", [])
        if not isinstance(team_buffs_raw, list):
            raise AgentError(f"Agent '{key}': 'team_buffs' must be a list")
        team_buffs = tuple(
            _parse_kit_buff(item, f"Agent '{key}' team_buffs[{i}]")
            for i, item in enumerate(team_buffs_raw)
        )
        seen_names = [b.name for b in team_buffs]
        if len(seen_names) != len(set(seen_names)):
            raise AgentError(f"Agent '{key}': duplicate team buff names")

        riders_raw = entry.get("riders", [])
        if not isinstance(riders_raw, list):
            raise AgentError(f"Agent '{key}': 'riders' must be a list")
        riders = tuple(
            _parse_kit_buff(item, f"Agent '{key}' riders[{i}]", rider=True)
            for i, item in enumerate(riders_raw)
        )
        rider_names = [b.name for b in riders]
        if len(rider_names) != len(set(rider_names)):
            raise AgentError(f"Agent '{key}': duplicate rider names")
        for rider in riders:
            # The unlock is checked against the ACTIVE toggles, so it must
            # name a slot that has one — otherwise the rider could never
            # be switched on.
            required = rider.requires or {}
            level = required.get("mindscape")
            if level is not None and (level not in mindscapes
                                      or mindscapes[level].buff is None):
                raise AgentError(
                    f"Agent '{key}' rider '{rider.name}': requires "
                    f"Mindscape {level}, which has no modeled toggle"
                )
            if "potential_min" in required and not potentials:
                raise AgentError(
                    f"Agent '{key}' rider '{rider.name}': requires a "
                    f"Potential level, but the agent has none modeled"
                )

        disorder_variants = _parse_disorder_variants(
            entry.get("disorder_variants"), key, mindscapes)
        # A variant-gated effect must name the OWNER's variants — a typo
        # would otherwise silently never apply.
        all_buffs = [b for b in (core_passive, additional_ability) if b]
        all_buffs += [m.buff for m in (*mindscapes.values(),
                                       *potentials.values()) if m.buff]
        all_buffs += [*team_buffs, *riders]
        for buff in all_buffs:
            for effect in buff.effects:
                unknown = set(effect.disorder_variants or ()) - set(
                    disorder_variants)
                if unknown:
                    raise AgentError(
                        f"Agent '{key}' '{buff.name}': unknown "
                        f"disorder_variants {sorted(unknown)}; the agent "
                        f"defines {list(disorder_variants)}"
                    )

        hp_conversion = entry.get("sheer_force_hp_conversion", 0.0)
        if isinstance(hp_conversion, bool) or not isinstance(
                hp_conversion, (int, float)) or hp_conversion < 0:
            raise AgentError(
                f"Agent '{key}': 'sheer_force_hp_conversion' must be a "
                f"number >= 0"
            )

        agents[key] = Agent(
            key=key,
            name=name,
            attribute=attribute,
            level=int(number(entry, "level", key, minimum=1)),
            base_hp=number(entry, "base_hp", key),
            base_atk=number(entry, "base_atk", key),
            base_def=number(entry, "base_def", key),
            base_impact=number(entry, "impact", key),
            base_energy_regen=number(entry, "energy_regen", key),
            base_anomaly_mastery=number(entry, "anomaly_mastery", key),
            base_anomaly_proficiency=number(entry, "anomaly_proficiency", key),
            core_bonus_atk=float(core.get("base_atk", 0.0)),
            core_bonus_crit_rate=float(core.get("crit_rate", 0.0)),
            core_bonus_crit_dmg=float(core.get("crit_dmg", 0.0)),
            core_bonus_anomaly_proficiency=float(
                core.get("anomaly_proficiency", 0.0)
            ),
            core_bonus_anomaly_mastery=float(core.get("anomaly_mastery", 0.0)),
            core_bonus_hp=float(core.get("base_hp", 0.0)),
            core_bonus_impact=float(core.get("impact", 0.0)),
            core_bonus_energy_regen=float(core.get("energy_regen", 0.0)),
            core_bonus_hp_pct=float(core.get("hp_pct", 0.0)),
            core_bonus_pen_ratio=float(core.get("pen_ratio", 0.0)),
            sheer_force_hp_conversion=float(hp_conversion),
            default_engine=default_engine,
            specialty=str(entry.get("specialty", "")),
            faction=entry.get("faction"),
            core_passive=core_passive,
            additional_ability=additional_ability,
            mindscapes=mindscapes,
            team_buffs=team_buffs,
            riders=riders,
            potential_name=potential_name,
            potential_note=potential_note,
            potentials=potentials,
            luminize=_parse_luminize(entry.get("luminize"), key),
            disorder_variants=disorder_variants,
        )
    return agents


def _fold_stat(build: BuildStats, stat: str, value: float) -> None:
    """Route one named stat total into the right BuildStats bucket.

    Shared by disc totals and the engine's advanced stat so both use the
    exact same stat names (defined in discs.json / agents.json).

    Percent-ATK and flat-ATK are accumulated in ``other`` under internal keys
    first; :func:`aggregate_build` combines them into final ATK at the end.
    """
    if stat == "ATK%":
        build.other["_atk_pct"] = build.other.get("_atk_pct", 0.0) + value
    elif stat == "HP%":
        build.hp_pct += value
    elif stat == "HP":
        build.hp_flat += value
    elif stat == "Combat ATK%":
        # In-combat ATK buffs multiply final (panel) ATK — measured in-game
        # 2026-07-02 (Woodpecker 4pc: +300/+599 on a 3330 panel) — unlike
        # sheet ATK% which only scales base ATK.
        build.other["_combat_atk_pct"] = (
            build.other.get("_combat_atk_pct", 0.0) + value
        )
    elif stat == "ATK":
        build.other["_atk_flat"] = build.other.get("_atk_flat", 0.0) + value
    elif stat == "CRIT Rate":
        build.crit_rate += value
    elif stat == "CRIT DMG":
        build.crit_dmg += value
    elif stat == "PEN Ratio":
        build.pen_ratio += value
    elif stat == "PEN":
        build.pen_flat += value
    elif stat == "Anomaly Proficiency":
        build.anomaly_proficiency += value
    elif stat == "Anomaly Mastery":
        build.anomaly_mastery += value
    elif stat == "Anomaly Mastery%":
        # Percent AM (slot-6 main +30%, Phaethon's Melody 2pc +8%) —
        # multiplies the flat AM total at the end of aggregate_build.
        build.other["_am_pct"] = build.other.get("_am_pct", 0.0) + value
    elif stat == "Attribute DMG%":
        build.dmg_bonuses.append(value)
    elif stat == "DMG%":
        # Generic (element-agnostic) DMG bonus, e.g. Fanged Metal 4pc —
        # same additive bracket as Attribute DMG%, but it applies to all of
        # the agent's damage whatever element it is dealt as.
        build.dmg_bonuses.append(value)
        build.generic_dmg_bonuses.append(value)
    elif stat == "Sheer DMG%":
        # Dedicated Sheer DMG bracket (Yunkui Tales 4pc at max stacks) —
        # separate multiplicative zone, calibrated in-game 2026-07-10.
        build.sheer_dmg_bonuses.append(value)
    else:
        # HP, DEF, HP%, DEF%, Impact%, Energy Regen%, ... — tracked but not
        # part of damage in v1.
        build.other[stat] = build.other.get(stat, 0.0) + value


def aggregate_build(
    agent: Agent,
    engine: Engine,
    discs: list[Disc],
    disc_data: DiscData,
    consts: Constants,
    disc_sets: dict[str, DiscSet] | None = None,
    set_stacks: dict[str, int] | None = None,
    attack_element: str | None = None,
) -> BuildStats:
    """Aggregate agent + engine + discs (+ set bonuses) into build stats.

    Args:
        agent: Preset agent from :func:`load_agents`.
        engine: W-Engine from :func:`~.engines.load_engines` — passed
            explicitly so the same agent can be aggregated with different
            engines (e.g. in comparison tests).
        discs: 0-6 user discs; slots must be unique. Each disc is validated
            against ``disc_data`` (raises :class:`~.discs.DiscError` if bad).
        disc_data: Loaded disc tables.
        consts: Loaded constants (base crit values).
        disc_sets: Set registry; when given, 2-piece bonuses apply
            automatically and modeled 4-piece effects apply at
            ``set_stacks`` active stacks (see :func:`~.discs.set_bonus_stats`).
            ``None`` skips set bonuses entirely.
        set_stacks: set key -> active stacks for 4-piece effects.
        attack_element: The element the agent's damage is DEALT as, for
            the slot-5 Attribute-DMG% element match. ``None`` = the
            agent's own attribute (every agent but Lumiflux ones). A
            Lumiflux agent (Attribute Mutation) passes the runtime
            ``mutated_element`` here — with none given, "lumiflux" never
            matches a disc element, so element-tagged Attribute DMG% is
            tracked as off-element (the panel path).

    Raises:
        AgentError: on duplicate disc slots.
        DiscError: if any disc fails validation, or on set/stack errors.
    """
    seen_slots: set[int] = set()
    for disc in discs:
        if disc.slot in seen_slots:
            raise AgentError(f"Duplicate disc slot {disc.slot}")
        seen_slots.add(disc.slot)

    dealt_element = (attack_element if attack_element is not None
                     else agent.attribute)

    build = BuildStats(
        atk=0.0,
        crit_rate=consts.base_crit_rate + agent.core_bonus_crit_rate,
        crit_dmg=consts.base_crit_dmg + agent.core_bonus_crit_dmg,
        # Core PEN Ratio (Rina +14.4%) enters the same DEF-zone total as
        # disc PEN Ratio; core sheet HP% (Zhao +18%) joins the disc HP%
        # bracket — both datamined coreStats kinds at max rank.
        pen_ratio=agent.core_bonus_pen_ratio,
        pen_flat=0.0,
        anomaly_proficiency=(
            agent.base_anomaly_proficiency
            + agent.core_bonus_anomaly_proficiency
        ),
        anomaly_mastery=(
            agent.base_anomaly_mastery + agent.core_bonus_anomaly_mastery
        ),
        hp_base=agent.total_base_hp(),
        hp_pct=agent.core_bonus_hp_pct,
    )

    for stat, value in engine.advanced_stat.items():
        _fold_stat(build, stat, value)

    for disc in discs:
        for stat, value in disc_stats(disc, disc_data).items():
            if (stat == "Attribute DMG%" and disc.element is not None
                    and disc.element != dealt_element):
                # Off-element disc: the DMG% buffs a different element, so
                # it contributes nothing to this agent (tracked, not lost).
                build.other["Attribute DMG% (off-element)"] = (
                    build.other.get("Attribute DMG% (off-element)", 0.0)
                    + value
                )
                continue
            _fold_stat(build, stat, value)

    if disc_sets is not None:
        # dealt_element gates an element-specific 2pc (Fanged Metal's
        # Physical DMG +10%) exactly as it gates an element-tagged disc.
        for stat, value in set_bonus_stats(
                discs, disc_sets, set_stacks, dealt_element).items():
            _fold_stat(build, stat, value)

    build.atk_pre_combat = formulas.atk_final(
        agent_base_atk=agent.total_base_atk(),
        engine_base_atk=engine.base_atk,
        atk_pct_total=build.other.pop("_atk_pct", 0.0),
        atk_flat_total=build.other.pop("_atk_flat", 0.0),
    )
    # Combat ATK% buffs (set 4pc stacks, team ATK% buffs) multiply the
    # finished panel ATK in ONE additive bracket — measured in-game
    # 2026-07-03 (validation #4: Puffer 15% + Half-Sugar Bunny 10% each
    # applied to the unbuffed panel, not compounding). The API adds team
    # ATK% entries into the same bracket.
    build.combat_atk_pct = build.other.pop("_combat_atk_pct", 0.0)
    build.atk = build.atk_pre_combat * (1.0 + build.combat_atk_pct)
    # Max HP panel: base bucket × (1 + sheet HP%) + flat HP. Team HP% buffs
    # (Lucia, Dreamlit Hearth) multiply this finished panel at the API layer
    # — the combat HP bracket mirrors the combat ATK% structure (datamine:
    # final hp = initial hp × (1 + combat hp_) + combat hp).
    build.hp = build.hp_base * (1.0 + build.hp_pct) + build.hp_flat
    # Panel Anomaly Mastery: AM% (slot-6 main, Phaethon's Melody 2pc)
    # multiplies the flat total (agent base + core; discs have no flat AM
    # sources). Verified in-game 2026-07-17: Yuzuha (88+36)×1.38 = 171.
    build.anomaly_mastery *= 1.0 + build.other.pop("_am_pct", 0.0)
    # Stat-gated 4pc bases (Branch & Blade Song: CRIT DMG +30% while AM >=
    # 115) — only now is the gating stat final. In combat only: the panel
    # (set_stacks=None) carries no 4-piece part.
    if disc_sets is not None and set_stacks is not None:
        for stat, value in set_gated_4pc_stats(
                discs, disc_sets,
                {"Anomaly Mastery": build.anomaly_mastery}).items():
            _fold_stat(build, stat, value)
    return build
