"""Local web UI server for direct-hit calculations (Phase A).

Design and scope: see DOCS/ui_plan.md.

Zero-dependency front end: this stdlib HTTP server serves one
self-contained page (``index.html``) whose form builds a
:class:`~zzz_dmg_calc.api.CalcConfig` and calls the same
:func:`~zzz_dmg_calc.api.calculate` the CLI uses. The server is a thin
adapter — all rules/validation stay in the layers below; rejected input
comes back as HTTP 400 carrying the layer's error message, which the
page shows inline instead of crashing.

Endpoints::

    GET    /            the form page
    GET    /data        databases the form needs (agents, engines, bosses,
                        disc tables, sets, user disc inventory, loadouts)
    POST   /calculate   CalcConfig fields as JSON -> CalcResults as JSON
    POST   /optimize    same payload + an ``optimize`` options object ->
                        best build from the saved disc inventory
                        (DOCS/optimizer_plan.md); an optional
                        ``optimize.search_id`` makes it stoppable
    POST   /optimize/cancel  {search_id} -> stop that running search
                        (it answers 409 with ``"cancelled": true``)
    POST   /disc-advice same payload + an optional ``advice`` object ->
                        each equipped disc's damage contribution and the
                        slot to replace first (DOCS/disc_advice_plan.md)
    POST   /discs       save one disc to the inventory (deduped) -> its id
    DELETE /discs/{id}  remove an inventory disc (blocked if referenced)
    POST   /loadouts    save equipped discs as a loadout of inventory
                        references (name collision asks before overwrite)
    DELETE /loadouts/{name}  remove a saved loadout (its discs stay in
                        the inventory and stop being reserved)

Run either way::

    python run_ui.py                  # root launcher (opens the browser)
    python -m zzz_dmg_calc.ui.server  # from the project root

The server binds to 127.0.0.1 only — it is a local app, not a website.
"""

from __future__ import annotations

import json
import webbrowser
from dataclasses import asdict, dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Timer
from urllib.parse import unquote

try:
    from ..api import (
        CalcConfig, LuminizeConfig, SupportConfig, attack_element, calculate,
        calculate_anomaly, calculate_sheer, panel_stats,
        panel_stats_for_build,
    )
    from ..agent import Agent, load_agents
    from ..anomalies import AnomalyData, load_anomalies
    from ..constants import Constants, load_constants
    from ..disc_advisor import (
        analyze_discs, analyze_discs_anomaly, analyze_discs_sheer,
    )
    from ..discs import (
        Disc, DiscData, DiscSet, DropModel, Loadout, delete_loadout,
        delete_user_disc, load_disc_data, load_disc_sets, load_drop_model,
        load_loadouts, load_user_discs, save_loadout, save_user_disc,
        set_bonus_stats, set_gated_4pc_stats, set_tagged_dmg_bonuses,
        set_toggle_names,
    )
    from ..enemies import Boss, load_bosses
    from ..engines import Engine, load_engines
    from ..optimizer import (
        DEFAULT_MAXIMIZE_TOLERANCE, OptimizeCancelled, OptimizeOptions,
        optimize, optimize_anomaly, optimize_sheer,
    )
except ImportError:
    # Executed directly as a script (``py server.py``): no parent package,
    # so relative imports fail. Same fallback as main.py.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from zzz_dmg_calc.api import (
        CalcConfig, LuminizeConfig, SupportConfig, attack_element, calculate,
        calculate_anomaly, calculate_sheer, panel_stats,
        panel_stats_for_build,
    )
    from zzz_dmg_calc.agent import Agent, load_agents
    from zzz_dmg_calc.anomalies import AnomalyData, load_anomalies
    from zzz_dmg_calc.constants import Constants, load_constants
    from zzz_dmg_calc.disc_advisor import (
        analyze_discs, analyze_discs_anomaly, analyze_discs_sheer,
    )
    from zzz_dmg_calc.discs import (
        Disc, DiscData, DiscSet, DropModel, Loadout, delete_loadout,
        delete_user_disc, load_disc_data, load_disc_sets, load_drop_model,
        load_loadouts, load_user_discs, save_loadout, save_user_disc,
        set_bonus_stats, set_gated_4pc_stats, set_tagged_dmg_bonuses,
        set_toggle_names,
    )
    from zzz_dmg_calc.enemies import Boss, load_bosses
    from zzz_dmg_calc.engines import Engine, load_engines
    from zzz_dmg_calc.optimizer import (
        DEFAULT_MAXIMIZE_TOLERANCE, OptimizeCancelled, OptimizeOptions,
        optimize, optimize_anomaly, optimize_sheer,
    )


#: The single page served at ``/`` (self-contained: inline CSS/JS).
INDEX_FILE = Path(__file__).parent / "index.html"

DEFAULT_PORT = 8765


@dataclass(frozen=True)
class AppData:
    """All databases, loaded once at startup and shared by every request.

    ``user_discs`` and ``loadouts`` are user data the UI can write; after a
    write the handler swaps in a fresh AppData (see ``_refresh_user_data``).
    ``drop_model`` (the disc advisor's odds) is loaded on first use when
    absent.
    """

    consts: Constants
    disc_data: DiscData
    bosses: dict[str, Boss]
    agents: dict[str, Agent]
    engines: dict[str, Engine]
    disc_sets: dict[str, DiscSet]
    anomalies: AnomalyData
    user_discs: dict[str, Disc]
    loadouts: dict[str, Loadout]
    drop_model: DropModel | None = None


def load_app_data() -> AppData:
    """Load every data file; raises the loader's error if one is invalid."""
    disc_data = load_disc_data()
    user_discs = load_user_discs(disc_data)
    agents = load_agents()
    engines = load_engines()
    return AppData(
        consts=load_constants(),
        disc_data=disc_data,
        bosses=load_bosses(),
        agents=agents,
        engines=engines,
        disc_sets=load_disc_sets(),
        anomalies=load_anomalies(),
        user_discs=user_discs,
        loadouts=load_loadouts(disc_data, user_discs=user_discs,
                               valid_agents=set(agents),
                               valid_engines=set(engines)),
        drop_model=load_drop_model(disc_data),
    )


def _disc_json(disc: Disc) -> dict:
    """One disc in the JSON form the page uses (substats = total rolls)."""
    return {
        "slot": disc.slot,
        "main_stat": disc.main_stat,
        "substats": disc.substats,
        "set": disc.disc_set,
        "element": disc.element,
    }


def user_discs_payload(data: AppData) -> dict:
    """The inventory as id -> disc JSON."""
    return {disc_id: _disc_json(d) for disc_id, d in data.user_discs.items()}


def loadout_panel(data: AppData, loadout: Loadout) -> dict | None:
    """The character panel a saved build produces, or ``None``.

    These are the "initial value" numbers a support's kit asks for
    (Astra's initial ATK, Zhao's initial Max HP): the out-of-combat
    panel, no combat buffs — exactly what :func:`panel_stats` reports for
    the build the loadout holds. Derived on every payload rather than
    stored, so it always describes the loadout's current contents and no
    saved number can go stale behind the user's back.

    ``None`` when the panel cannot be derived: an untagged loadout (no
    agent, so nothing to compute it for), one saved before engines were
    recorded (the engine is a large part of the panel — assuming the
    signature one would quietly report someone else's ATK), or a build
    the calculation layer rejects. The page falls back to manual entry.
    """
    if not loadout.agent or not loadout.engine:
        return None
    try:
        return panel_stats_for_build(
            loadout.agent, loadout.engine, loadout.discs,
            consts=data.consts, disc_data=data.disc_data, agents=data.agents,
            engines=data.engines, disc_sets=data.disc_sets,
        )
    except ValueError:
        # One unusable loadout must never break the whole page load.
        return None


def loadouts_payload(data: AppData) -> dict:
    """Loadouts with their discs fully resolved (references included).

    Each disc carries its inventory ``id`` (None for inline discs) and the
    loadout its owning ``agent``, so the page can mark discs reserved by
    other characters' builds. ``engine`` and the derived ``panel`` let the
    page fill a support's kit scaling inputs from a saved build (both
    ``None`` for loadouts saved before engines were recorded).
    """
    return {
        name: {
            "description": l.description,
            "agent": l.agent,
            "engine": l.engine,
            "panel": loadout_panel(data, l),
            "discs": [
                dict(_disc_json(d), id=disc_id)
                for d, disc_id in zip(l.discs, l.disc_ids)
            ],
        }
        for name, l in data.loadouts.items()
    }


def frontend_payload(data: AppData) -> dict:
    """Serialize the databases into the JSON the form page consumes."""
    def kit_buff(buff) -> dict | None:
        if buff is None:
            return None
        return {
            "name": buff.name,
            "max_stacks": buff.max_stacks,
            "effects": [
                {
                    "kind": e.kind,
                    "value": e.value,
                    "skill_tag": e.skill_tag,
                    "modes": list(e.modes) if e.modes else None,
                    "element": e.element,
                    "element_not": e.element_not,
                    "at_max_stacks": e.at_max_stacks,
                    "squad": e.squad,
                    "abloom_only": e.abloom_only,
                    "specialties": (list(e.specialties)
                                    if e.specialties else None),
                    "disorder_variants": (list(e.disorder_variants)
                                          if e.disorder_variants else None),
                    "disorder_replaced": (list(e.disorder_replaced)
                                          if e.disorder_replaced else None),
                    "scaling": (
                        None if e.scaling is None else {
                            "input": e.scaling.input,
                            "base": e.scaling.base,
                            "threshold": e.scaling.threshold,
                            "per_step": e.scaling.per_step,
                            "per_value": e.scaling.per_value,
                            "cap": e.scaling.cap,
                            "realtime": e.scaling.realtime,
                        }
                    ),
                }
                for e in buff.effects
            ],
            "note": buff.note,
            "condition": buff.condition,
            "self_duplicate_of": buff.self_duplicate_of,
            "requires": buff.requires,
        }

    return {
        "agents": {
            key: {
                "name": a.name,
                "attribute": a.attribute,
                "specialty": a.specialty,
                "faction": a.faction,
                "level": a.level,
                "default_engine": a.default_engine,
                "sheer_force_hp_conversion": a.sheer_force_hp_conversion,
                "core_passive": kit_buff(a.core_passive),
                "additional_ability": kit_buff(a.additional_ability),
                "team_buffs": [kit_buff(b) for b in a.team_buffs],
                "riders": [kit_buff(b) for b in a.riders],
                # Base Impact (agent + core): what Impact% parts multiply
                # when the page previews a real-time Impact input.
                "base_impact": a.base_impact + a.core_bonus_impact,
                "mindscapes": {
                    str(level): {
                        "name": m.name,
                        "note": m.note,
                        "buff": kit_buff(m.buff),
                    }
                    for level, m in sorted(a.mindscapes.items())
                },
                "luminize": None if a.luminize is None else {
                    "ap_scaling": a.luminize.ap_scaling,
                    "m4_multiplier": a.luminize.m4_multiplier,
                    "max_voidflares": a.luminize.max_voidflares,
                    "note": a.luminize.note,
                    "skills": {
                        k: {"name": sk.name, "multiplier": sk.multiplier,
                            "consumes_voidflares": sk.consumes_voidflares,
                            "note": sk.note}
                        for k, sk in a.luminize.skills.items()
                    },
                },
                # Partial-Disorder triggers (Kafka), in data order — the
                # Disorder mode's "variant" select.
                "disorder_variants": [
                    {"key": v.key, "name": v.name, "fraction": v.fraction,
                     "ap_coeff": v.ap_coeff,
                     "requires_mindscape": v.requires_mindscape,
                     "note": v.note}
                    for v in a.disorder_variants.values()
                ],
                "potential_name": a.potential_name,
                "potential_note": a.potential_note,
                "potentials": {
                    str(level): {
                        "name": p.name,
                        "note": p.note,
                        "buff": kit_buff(p.buff),
                        # Offered in a SUPPORT slot's Potential select only
                        # when the level reaches the squad (Koleda, Rina).
                        "has_squad_effects": (
                            p.buff is not None
                            and p.buff.squad_part() is not None),
                    }
                    for level, p in sorted(a.potentials.items())
                },
            }
            for key, a in data.agents.items()
        },
        "engines": {
            key: {
                "name": e.name,
                "base_atk": e.base_atk,
                "advanced_stat": e.advanced_stat,
                "refinement_rank": e.refinement_rank,
                "max_rank": e.max_rank,
                "passive_note": e.passive_note,
                "passive_dmg": [
                    {
                        "element": pd.element,
                        "values_by_rank": list(pd.values_by_rank),
                        "note": pd.note,
                    }
                    for pd in e.passive_dmg
                ],
                "passive_ap_by_rank": list(e.passive_ap_by_rank),
                "passive_crit_by_rank": list(e.passive_crit_by_rank),
                # One stack counter may drive several buff parts (Qingming
                # Birdcage); 'conditional_buff' stays as the first part for
                # the page's single stacks control.
                "conditional_buffs": [
                    {
                        "name": b.name,
                        "element": b.element,
                        "bracket": b.bracket,
                        "modes": list(b.modes) if b.modes else None,
                        "skill_tags": (
                            list(b.skill_tags) if b.skill_tags else None
                        ),
                        "per_stack_by_rank": list(b.per_stack_by_rank),
                        "max_stacks": b.max_stacks,
                        "at_max_only": b.at_max_only,
                        "auto": b.auto,
                        "always_on": b.always_on,
                        "note": b.note,
                    }
                    for b in e.conditional_buffs
                ],
                "passive_crit_dmg_by_rank": list(e.passive_crit_dmg_by_rank),
                "conditional_buff": (
                    None if e.conditional_buff is None else {
                        "name": e.conditional_buff.name,
                        "element": e.conditional_buff.element,
                        "bracket": e.conditional_buff.bracket,
                        "modes": (
                            list(e.conditional_buff.modes)
                            if e.conditional_buff.modes else None
                        ),
                        "per_stack_by_rank": list(
                            e.conditional_buff.per_stack_by_rank
                        ),
                        "max_stacks": e.conditional_buff.max_stacks,
                        "at_max_only": e.conditional_buff.at_max_only,
                        "auto": e.conditional_buff.auto,
                        "note": e.conditional_buff.note,
                    }
                ),
                "squad_buffs": [
                    {
                        "name": b.name,
                        "kind": b.kind,
                        "values_by_rank": list(b.values_by_rank),
                        "max_stacks": b.max_stacks,
                        "auto": b.auto,
                        "elements": list(b.elements) if b.elements else None,
                        "modes": list(b.modes) if b.modes else None,
                        "skill_tags": (
                            list(b.skill_tags) if b.skill_tags else None),
                        "note": b.note,
                    }
                    for b in e.squad_buffs
                ],
            }
            for key, e in data.engines.items()
        },
        "bosses": [
            {
                "name": b.name,
                "base_def": b.base_def,
                "res": b.res,
                "stun_dmg_multiplier": b.stun_dmg_multiplier,
            }
            for b in data.bosses.values()
        ],
        "disc": {
            "main_stats": {
                str(slot): table
                for slot, table in data.disc_data.main_stats.items()
            },
            "substat_rolls": data.disc_data.substat_rolls,
            "substats_per_disc": data.disc_data.substats_per_disc,
            "max_rolls_per_substat": data.disc_data.max_rolls_per_substat,
            "max_total_rolls": data.disc_data.max_total_rolls,
        },
        "sets": {
            key: {
                "name": s.name,
                "bonus_2pc": s.bonus_2pc,
                "bonus_4pc": (
                    None if s.bonus_4pc is None else {
                        "stat": s.bonus_4pc.stat,
                        "per_stack": s.bonus_4pc.per_stack,
                        "max_stacks": s.bonus_4pc.max_stacks,
                        "auto": s.bonus_4pc.auto,
                        # Optimizer team-element gate (§18): the page
                        # notes it on the 4pc control.
                        "needs_squad_element":
                            s.bonus_4pc.needs_squad_element,
                        "note": s.bonus_4pc.note,
                        # Auto-apply sweep (2026-10-24): unconditional
                        # base, extra per-stack stats, element and
                        # wearer-stat gates.
                        "base": s.bonus_4pc.base,
                        "also": s.bonus_4pc.also,
                        "attributes": (list(s.bonus_4pc.attributes)
                                       if s.bonus_4pc.attributes else None),
                        "base_min_stat": (
                            list(s.bonus_4pc.base_min_stat)
                            if s.bonus_4pc.base_min_stat else None),
                    }
                ),
                # Windowed 4pc parts shown as checkboxes: toggle name ->
                # its tagged DMG% parts.
                "toggles": {
                    name: [
                        {"skill_tag": b.skill_tag, "value": b.value,
                         "note": b.note}
                        for b in s.bonus_4pc_dmg if b.toggle == name
                    ]
                    for name in set_toggle_names(s)
                },
                "auto_4pc_dmg": s.auto_4pc_dmg,
                "auto_4pc_anomaly_dmg": s.auto_4pc_anomaly_dmg,
                "auto_4pc_attribute": s.auto_4pc_attribute,
                "squad_4pc": (
                    None if s.squad_4pc is None else {
                        "value": s.squad_4pc.value,
                        "kind": s.squad_4pc.kind,
                        "max_stacks": s.squad_4pc.max_stacks,
                        "auto": s.squad_4pc.auto,
                        "note": s.squad_4pc.note,
                    }
                ),
                "notes": s.notes,
            }
            for key, s in data.disc_sets.items()
        },
        "anomalies": {
            element: {
                "name": a.name,
                "supported": a.supported,
                "mult": a.mult,
                "hits": a.hits,
                "interval": a.interval,
                "duration": a.duration,
                "debuff_note": a.debuff_note,
            }
            for element, a in data.anomalies.anomalies.items()
        },
        "disorder": {
            element: {"base": r.base, "time_mult": r.time_mult,
                      "window": r.window}
            for element, r in data.anomalies.disorder.items()
        },
        "vortex": {
            element: {"mult": r.mult, "time_mult": r.time_mult,
                      "window": r.window}
            for element, r in data.anomalies.vortex.items()
        },
        "skill_tags": data.consts.skill_tags,
        "user_discs": user_discs_payload(data),
        "loadouts": loadouts_payload(data),
    }


def _parse_disc(entry) -> Disc:
    """A request-body disc entry -> :class:`Disc` (substats = total rolls)."""
    if not isinstance(entry, dict):
        raise ValueError("Each disc must be a JSON object")
    substats_raw = entry.get("substats") or {}
    if not isinstance(substats_raw, dict):
        raise ValueError("Disc 'substats' must be an object of stat -> rolls")
    return Disc(
        slot=int(entry.get("slot", 0)),
        main_stat=str(entry.get("main_stat", "")),
        substats={str(s): int(r) for s, r in substats_raw.items()},
        disc_set=entry.get("set") or None,
        element=entry.get("element") or None,
    )


def _number(body: dict, key: str, default: float = 0.0) -> float:
    """A numeric field from the request body; missing/null -> ``default``."""
    value = body.get(key)
    if value is None or value == "":
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{key}' must be a number, got {value!r}")
    return float(value)


#: Calculation modes the UI may request. ``rupture`` runs the Sheer
#: Force pipeline (:func:`~zzz_dmg_calc.api.calculate_sheer`).
CALC_MODES = ("direct", "anomaly", "disorder", "vortex", "rupture",
              "luminize")

#: Share of the buildup the anomaly floor treats as unbuffed (teammate
#: dilution / buff downtime): results show the [floor, optimal] range,
#: assuming the user keeps their entered state up for >= 70% of it.
UNBUFFED_FLOOR_SHARE = 0.30


def _body_mode(body: dict) -> str:
    """The request's calculation mode (default ``direct``).

    Raises:
        ValueError: unknown mode.
    """
    mode = str(body.get("mode") or "direct")
    if mode not in CALC_MODES:
        raise ValueError(
            f"Unknown mode '{mode}'; options: {list(CALC_MODES)}"
        )
    return mode


def _parse_luminize(body: dict) -> LuminizeConfig:
    """The request's ``luminize`` block -> :class:`LuminizeConfig`.

    Raises:
        ValueError: missing/invalid fields (the API layer validates the
            game rules — unknown skill, provider without a table, ...).
    """
    raw = body.get("luminize") or {}
    if not isinstance(raw, dict):
        raise ValueError("'luminize' must be a JSON object")
    skill = str(raw.get("skill") or "")
    if not skill:
        raise ValueError(
            "Luminize mode needs a 'skill' (which of Remielle's skills "
            "fires the Luminize)"
        )
    bonuses = raw.get("anomaly_dmg_bonuses")
    if bonuses is None:
        single = raw.get("anomaly_dmg_bonus")
        bonuses = [float(single)] if single else []
    if not isinstance(bonuses, list):
        raise ValueError("'luminize.anomaly_dmg_bonuses' must be a list")
    return LuminizeConfig(
        skill=skill,
        anomaly_proficiency=_number(raw, "anomaly_proficiency"),
        provider_key=str(raw.get("provider_key") or "remielle"),
        m4=bool(raw.get("m4")),
        voidflares=int(raw.get("voidflares") or 1),
        anomaly_dmg_bonuses=[float(v) for v in bonuses if v],
        res_ignore=bool(raw.get("res_ignore")),
    )


def _build_config(body: dict) -> CalcConfig:
    """Build a CalcConfig from a request body (shared by /calculate and
    /optimize).

    The body mirrors :class:`~zzz_dmg_calc.api.CalcConfig` (fractions, not
    human percentages — the page converts). Substats arrive as TOTAL rolls,
    same convention as ``loadouts.json``. Mode-specific fields
    (``disorder_replaced`` / ``vortex_infused`` / ``anomaly_mult_override``) are
    only taken from the body when the mode uses them, so a stale field
    from a previous mode can never leak into the calculation.

    Raises:
        ValueError: malformed body fields (the lower layers validate the
            game rules later, during calculation).
    """
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    mode = _body_mode(body)

    discs = [_parse_disc(entry) for entry in body.get("discs", [])]

    set_stacks_raw = body.get("set_stacks") or {}
    if not isinstance(set_stacks_raw, dict):
        raise ValueError("'set_stacks' must be an object of set key -> stacks")
    set_stacks = {str(k): int(v) for k, v in set_stacks_raw.items() if int(v)}

    # Windowed 4pc parts: set key -> {toggle name -> 0/1}; only the ON
    # ones are kept (the API validates the names).
    set_toggles_raw = body.get("set_toggles") or {}
    if not isinstance(set_toggles_raw, dict) or not all(
            isinstance(v, dict) for v in set_toggles_raw.values()):
        raise ValueError(
            "'set_toggles' must be an object of set key -> {toggle: 0/1}")
    set_toggles = {
        str(key): {str(n): 1 for n, on in picks.items() if on}
        for key, picks in set_toggles_raw.items()
        if any(picks.values())
    }

    engine_squad_raw = body.get("engine_squad_buffs") or {}
    if not isinstance(engine_squad_raw, dict):
        raise ValueError(
            "'engine_squad_buffs' must be an object of buff name -> stacks"
        )
    engine_squad_buffs = {
        str(n): int(s) for n, s in engine_squad_raw.items() if int(s)
    }

    own_team_raw = body.get("own_team_buffs") or {}
    if not isinstance(own_team_raw, dict):
        raise ValueError(
            "'own_team_buffs' must be an object of buff name -> stacks"
        )
    own_team_buffs = {
        str(n): int(s) for n, s in own_team_raw.items() if int(s)
    }

    riders_raw = body.get("riders") or {}
    if not isinstance(riders_raw, dict):
        raise ValueError("'riders' must be an object of rider name -> stacks")
    riders = {str(n): int(s) for n, s in riders_raw.items() if int(s)}

    dmg_bonus = _number(body, "external_dmg_bonus")
    dmg_taken = _number(body, "external_dmg_taken")
    stun_raw = body.get("stun_multiplier_override")
    anomaly_buff = _number(body, "external_anomaly_buff")

    engine_rank_raw = body.get("engine_rank")
    mindscapes_raw = body.get("mindscapes") or {}
    if not isinstance(mindscapes_raw, dict):
        raise ValueError("'mindscapes' must be an object of level -> stacks")
    potentials_raw = body.get("potentials") or {}
    if not isinstance(potentials_raw, dict):
        raise ValueError("'potentials' must be an object of level -> stacks")

    supports_raw = body.get("supports") or []
    if not isinstance(supports_raw, list):
        raise ValueError("'supports' must be a list")
    supports = []
    for entry in supports_raw:
        if not isinstance(entry, dict):
            raise ValueError("Each support must be a JSON object")
        buffs_raw = entry.get("buffs") or {}
        scaling_raw = entry.get("scaling_inputs") or {}
        if not isinstance(buffs_raw, dict) or not isinstance(scaling_raw, dict):
            raise ValueError("Support 'buffs'/'scaling_inputs' must be objects")
        engine_buffs_raw = entry.get("engine_buffs") or {}
        if not isinstance(engine_buffs_raw, dict):
            raise ValueError("Support 'engine_buffs' must be an object")
        support_potentials_raw = entry.get("potentials") or {}
        if not isinstance(support_potentials_raw, dict):
            raise ValueError(
                "Support 'potentials' must be an object of level -> stacks")
        rank_raw = entry.get("engine_rank")
        supports.append(SupportConfig(
            agent_key=str(entry.get("agent_key", "")),
            buffs={str(n): int(s) for n, s in buffs_raw.items() if int(s)},
            scaling_inputs={str(n): float(v) for n, v in scaling_raw.items()
                            if isinstance(v, (int, float))},
            squad_set=entry.get("squad_set") or None,
            squad_set_stacks=int(entry.get("squad_set_stacks") or 0),
            engine_key=entry.get("engine_key") or None,
            engine_rank=None if rank_raw in (None, "") else int(rank_raw),
            engine_buffs={str(n): int(s)
                          for n, s in engine_buffs_raw.items() if int(s)},
            potentials={int(level): int(stacks)
                        for level, stacks in support_potentials_raw.items()
                        if int(stacks)},
            engine_buff_stacks=_number(entry, "engine_buff_stacks"),
        ))

    return CalcConfig(
        agent_key=str(body.get("agent_key", "")),
        # Lumiflux Attribute Mutation (Remielle): the element her damage
        # counts as. Sent for Lumiflux agents only — the API rejects it
        # for anyone else, so an empty/absent field must stay None.
        mutated_element=(str(body.get("mutated_element") or "") or None),
        engine_key=body.get("engine_key") or None,
        engine_rank=(
            None if engine_rank_raw in (None, "") else int(engine_rank_raw)
        ),
        boss_name=str(body.get("boss_name", "")),
        skill_multiplier=_number(body, "skill_multiplier"),
        skill_tag=body.get("skill_tag") or None,
        counts_as_aftershock=bool(body.get("counts_as_aftershock")),
        core_passive_active=bool(body.get("core_passive_active")),
        mindscapes={
            int(level): int(stacks)
            for level, stacks in mindscapes_raw.items() if int(stacks)
        },
        potentials={
            int(level): int(stacks)
            for level, stacks in potentials_raw.items() if int(stacks)
        },
        additional_ability_stacks=int(body.get("additional_ability_stacks") or 0),
        scaling_inputs={
            str(n): float(v)
            for n, v in (body.get("scaling_inputs") or {}).items()
            if isinstance(v, (int, float))
        },
        supports=supports,
        discs=discs,
        set_stacks=set_stacks,
        set_toggles=set_toggles,
        engine_squad_buffs=engine_squad_buffs,
        own_team_buffs=own_team_buffs,
        riders=riders,
        engine_buff_stacks=_number(body, "engine_buff_stacks"),
        external_dmg_bonuses=[dmg_bonus] if dmg_bonus else [],
        external_crit_rate=_number(body, "external_crit_rate"),
        external_crit_dmg=_number(body, "external_crit_dmg"),
        external_res_shred=_number(body, "external_res_shred"),
        external_dmg_taken=[dmg_taken] if dmg_taken else [],
        stun_multiplier_override=(
            None if stun_raw in (None, "") else _number(body, "stun_multiplier_override")
        ),
        # --- Anomaly-mode inputs (mode-gated; see docstring) ---------------
        external_anomaly_proficiency=_number(
            body, "external_anomaly_proficiency"
        ),
        external_anomaly_buff=[anomaly_buff] if anomaly_buff else [],
        disorder_replaced=(
            str(body.get("disorder_replaced") or "") or None
            if mode == "disorder" else None
        ),
        vortex_infused=(
            str(body.get("vortex_infused") or "") or None
            if mode == "vortex" else None
        ),
        disorder_elapsed_seconds=(
            _number(body, "disorder_elapsed_seconds")
            if mode in ("disorder", "vortex") else 0.0
        ),
        external_disorder_mult_add=(
            _number(body, "external_disorder_mult_add")
            if mode in ("disorder", "vortex") else 0.0
        ),
        polarity_disorder=(
            bool(body.get("polarity_disorder")) if mode == "disorder" else False
        ),
        polarity_special_level=int(body.get("polarity_special_level") or 12),
        # Kafka's partial-Disorder trigger (the API validates the key).
        disorder_variant=(
            (str(body.get("disorder_variant") or "") or None)
            if mode == "disorder" else None
        ),
        anomaly_mult_override=(
            (_number(body, "anomaly_mult_override") or None)
            if mode == "anomaly" else None
        ),
        abloom=bool(body.get("abloom")) if mode == "anomaly" else False,
        abloom_element=(
            (str(body.get("abloom_element") or "") or None)
            if mode == "anomaly" else None
        ),
        # --- Luminize (Lumiflux) -------------------------------------------
        luminize=_parse_luminize(body) if mode == "luminize" else None,
        # --- Sheer/Rupture inputs (mode-gated) ------------------------------
        sheer_force_flat=(
            _number(body, "sheer_force_flat") if mode == "rupture" else 0.0
        ),
        external_sheer_dmg=(
            [_number(body, "external_sheer_dmg")]
            if mode == "rupture" and _number(body, "external_sheer_dmg")
            else []
        ),
    )


def run_calculation(data: AppData, body: dict) -> dict:
    """Run one calculation for the request body (see :func:`_build_config`).

    ``body["mode"]`` picks the pipeline: ``direct`` (default) runs
    :func:`calculate`; ``anomaly``/``disorder``/``vortex`` run
    :func:`calculate_anomaly`. The response carries ``mode`` back so the
    page renders the matching results panel.

    Raises:
        ValueError: any invalid input — malformed body fields, or the lower
            layers' CalcError/DiscError/etc. (all ValueError subclasses)
            with their own messages.
    """
    mode = _body_mode(body)
    config = _build_config(body)
    if mode == "direct":
        results = calculate(
            config, consts=data.consts, disc_data=data.disc_data,
            bosses=data.bosses, agents=data.agents, engines=data.engines,
            disc_sets=data.disc_sets,
        )
    elif mode == "rupture":
        results = calculate_sheer(
            config, consts=data.consts, disc_data=data.disc_data,
            bosses=data.bosses, agents=data.agents, engines=data.engines,
            disc_sets=data.disc_sets,
        )
    else:
        results = calculate_anomaly(
            config, consts=data.consts, disc_data=data.disc_data,
            bosses=data.bosses, agents=data.agents, engines=data.engines,
            disc_sets=data.disc_sets, anomaly_data=data.anomalies,
        )

    payload = asdict(results)
    payload["mode"] = mode
    if mode not in ("direct", "rupture"):
        # Pessimistic floor: assume only UNBUFFED_FLOOR_SHARE of the
        # buildup lacked the entered buffs (teammate dilution / buffs
        # dropping) — the page shows the floor–optimal range.
        floor = calculate_anomaly(
            replace(config, unbuffed_share=UNBUFFED_FLOOR_SHARE),
            consts=data.consts, disc_data=data.disc_data,
            bosses=data.bosses, agents=data.agents, engines=data.engines,
            disc_sets=data.disc_sets, anomaly_data=data.anomalies,
        )
        payload["floor"] = {
            "unbuffed_share": UNBUFFED_FLOOR_SHARE,
            "per_proc": floor.per_proc,
            "per_proc_stunned": floor.per_proc_stunned,
            "full": floor.full,
            "full_stunned": floor.full_stunned,
            "atk_final": floor.atk_final,
            "anomaly_proficiency": floor.anomaly_proficiency,
            "per_proc_non_crit": floor.per_proc_non_crit,
            "per_proc_crit": floor.per_proc_crit,
            "per_proc_non_crit_stunned": floor.per_proc_non_crit_stunned,
            "per_proc_crit_stunned": floor.per_proc_crit_stunned,
        }
    # Echo the applied set bonuses so the page can display them (the
    # calculation already validated the discs, so this cannot raise).
    # The dealt element must be passed, or an element-gated 2pc the
    # calculation dropped (Fanged Metal on a non-Physical hit) would
    # still be listed as applied.
    payload["set_bonuses"] = set_bonus_stats(
        config.discs, data.disc_sets, config.set_stacks,
        attack_element(data.agents[config.agent_key], config),
    )
    payload["tag_dmg_bonuses"] = {
        data.disc_sets[key].name: value
        for key, value in set_tagged_dmg_bonuses(
            config.discs, data.disc_sets, config.skill_tag,
            counts_as_aftershock=config.counts_as_aftershock,
            toggles=config.set_toggles,
        ).items()
    }
    # Approximate in-game character-panel stats for the equipped build
    # (no combat-time buffs) — the page's "Final stats" section.
    payload["panel_stats"] = panel_stats(
        config, consts=data.consts, disc_data=data.disc_data,
        agents=data.agents, engines=data.engines,
        disc_sets=data.disc_sets,
    )
    # Stat-gated 4pc bases the build earned (Branch & Blade Song's CRIT
    # DMG at AM >= 115) — gated on the panel AM, as the calculation is.
    for stat, value in set_gated_4pc_stats(
            config.discs, data.disc_sets,
            {"Anomaly Mastery": payload["panel_stats"]["Anomaly Mastery"]},
    ).items():
        payload["set_bonuses"][stat] = (
            payload["set_bonuses"].get(stat, 0.0) + value)
    return payload


def run_optimization(data: AppData, body: dict,
                     cancel: Event | None = None) -> dict:
    """Search the saved disc inventory for the best build (plan §3/§7).

    The body is the same payload as ``/calculate`` plus an ``optimize``
    object: ``{objective, set_assumption, locked_slots, top_n, min_stats,
    min_panel_stats, required_4pc, required_2pc, maximize_stat,
    maximize_tolerance}``. ``min_stats`` are COMBAT minimums (every buff
    counted); ``min_panel_stats`` are BASE-STAT minimums the build itself
    must reach on the out-of-combat panel (no kit / team / combat buffs).
    The response also lists ``gated_sets`` — sets whose 4pc the search
    credited at 0 stacks because no squad member has the anomaly
    element that triggers it (§18). Direct mode runs
    :func:`~zzz_dmg_calc.optimizer.optimize`; rupture mode runs
    :func:`~zzz_dmg_calc.optimizer.optimize_sheer` (same crit objectives,
    Sheer-specific constraint stats); anomaly / Disorder / Vortex modes
    run :func:`~zzz_dmg_calc.optimizer.optimize_anomaly` (its objectives
    and default differ — full-duration anomaly damage). The candidate
    pool excludes discs reserved by another agent's loadout (the
    requesting agent's own loadouts don't exclude anything); the response
    reports the excluded count as ``discs_excluded``. Passing
    ``optimize.ignore_reserved`` (the page's "Bypass loadout locks"
    checkbox) skips that exclusion for this search only. The response
    serializes :class:`~zzz_dmg_calc.optimizer.OptimizeResult`; each
    build carries its discs (with inventory ids), the 4-piece stacks it
    was evaluated at (for Apply), and its full verified results table.
    ``cancel`` is the search's stop token (see ``/optimize/cancel``).

    Raises:
        ValueError: invalid body/options, an invalid baseline config, or
            an over-budget search (OptimizeError) — all with user-facing
            messages.
        OptimizeCancelled: ``cancel`` was set before the search finished.
    """
    mode = _body_mode(body)
    config = _build_config(body)
    opt_raw = body.get("optimize") or {}
    if not isinstance(opt_raw, dict):
        raise ValueError("'optimize' must be a JSON object")
    locked_raw = opt_raw.get("locked_slots") or []
    if not isinstance(locked_raw, list):
        raise ValueError("'locked_slots' must be a list of slot numbers")
    min_stats_raw = opt_raw.get("min_stats") or {}
    if not isinstance(min_stats_raw, dict):
        raise ValueError("'min_stats' must be an object of stat -> minimum")
    min_panel_raw = opt_raw.get("min_panel_stats") or {}
    if not isinstance(min_panel_raw, dict):
        raise ValueError(
            "'min_panel_stats' must be an object of stat -> minimum")
    slot_mains_raw = opt_raw.get("slot_main_stats") or {}
    if not isinstance(slot_mains_raw, dict):
        raise ValueError(
            "'slot_main_stats' must be an object of slot -> main stat"
        )
    # Anomaly modes default to full-duration damage; the crit-table modes
    # (direct hits and Sheer, which crits the same way) default to average.
    default_objective = "average" if mode in ("direct", "rupture") else "full"
    options = OptimizeOptions(
        objective=str(opt_raw.get("objective") or default_objective),
        set_assumption=str(opt_raw.get("set_assumption") or "max"),
        locked_slots=frozenset(int(s) for s in locked_raw),
        top_n=int(opt_raw.get("top_n") or 5),
        min_stats={str(stat): float(minimum)
                   for stat, minimum in min_stats_raw.items()},
        min_panel_stats={str(stat): float(minimum)
                         for stat, minimum in min_panel_raw.items()},
        required_4pc=opt_raw.get("required_4pc") or None,
        required_2pc=opt_raw.get("required_2pc") or None,
        slot_main_stats={int(slot): str(main)
                         for slot, main in slot_mains_raw.items()
                         if str(main)},
        sets_only=bool(opt_raw.get("sets_only")),
        candidate_cap=int(opt_raw.get("candidate_cap") or 0),
        # Maximize stat (§15 E5): the stat outranks damage, which becomes
        # a floor — 'maximize_tolerance' is the fraction of the best
        # damage found the search may give up (default 5%).
        maximize_stat=str(opt_raw.get("maximize_stat") or "") or None,
        maximize_tolerance=(
            float(opt_raw["maximize_tolerance"])
            if opt_raw.get("maximize_tolerance") is not None
            else DEFAULT_MAXIMIZE_TOLERANCE
        ),
        # Bypass the anytime budget (user-requested "search deeper"):
        # effectively unlimited — the search runs until finished, however
        # long that takes. The page warns and recommends filters instead.
        **({"combo_budget": 10 ** 15}
           if opt_raw.get("ignore_budget") else {}),
        cancel=cancel,
    )

    # Discs reserved by another agent's loadout are off-limits: the
    # candidate pool keeps only unreserved discs and the requesting
    # agent's own. 'ignore_reserved' (the page's "Bypass loadout locks"
    # checkbox, off by default) lifts the restriction for this search —
    # the loadouts themselves are not modified.
    ignore_reserved = bool(opt_raw.get("ignore_reserved"))
    reserved_owner: dict[str, tuple[str, str]] = {}
    if not ignore_reserved:
        for name, loadout in data.loadouts.items():
            if loadout.agent and loadout.agent != config.agent_key:
                for disc_id in loadout.disc_ids:
                    if disc_id:
                        reserved_owner.setdefault(disc_id,
                                                  (name, loadout.agent))
    pool = {
        disc_id: disc for disc_id, disc in data.user_discs.items()
        if disc_id not in reserved_owner
    }

    # The EQUIPPED cards bypass the pool (current discs enter the search
    # as virtual candidates) — a reserved disc lingering there, e.g.
    # another character's loadout loaded for viewing, must be dropped
    # before optimizing: this agent cannot actually equip it. Its slot
    # simply starts empty and the search fills it from the legal pool.
    reserved_discs = {
        disc_id: data.user_discs[disc_id]
        for disc_id in reserved_owner if disc_id in data.user_discs
    }
    kept_discs: list = []
    dropped: list[dict] = []
    for disc in config.discs:
        owner = next((reserved_owner[i] for i, d in reserved_discs.items()
                      if d == disc), None)
        if owner is None:
            kept_discs.append(disc)
            continue
        if disc.slot in options.locked_slots:
            raise ValueError(
                f"Slot {disc.slot} is locked, but its equipped disc is "
                f"reserved by '{owner[0]}' ({owner[1]}'s loadout) — "
                f"unlock the slot or free the disc"
            )
        dropped.append({"slot": disc.slot, "loadout": owner[0]})
    if dropped:
        counts: dict[str, int] = {}
        for disc in kept_discs:
            if disc.disc_set:
                counts[disc.disc_set] = counts.get(disc.disc_set, 0) + 1
        config = replace(config, discs=kept_discs, set_stacks={
            key: stacks for key, stacks in config.set_stacks.items()
            if counts.get(key, 0) >= 4
        })

    if mode == "direct":
        result = optimize(
            config, options, consts=data.consts, disc_data=data.disc_data,
            bosses=data.bosses, agents=data.agents, engines=data.engines,
            disc_sets=data.disc_sets, user_discs=pool,
        )
    elif mode == "rupture":
        result = optimize_sheer(
            config, options, consts=data.consts, disc_data=data.disc_data,
            bosses=data.bosses, agents=data.agents, engines=data.engines,
            disc_sets=data.disc_sets, user_discs=pool,
        )
    else:
        result = optimize_anomaly(
            config, options, consts=data.consts, disc_data=data.disc_data,
            bosses=data.bosses, agents=data.agents, engines=data.engines,
            disc_sets=data.disc_sets, anomaly_data=data.anomalies,
            user_discs=pool,
        )

    def build_option(option) -> dict:
        return {
            "value": option.value,
            "delta": option.delta,
            # Total of the maximized stat (§15 E5); null when the search
            # maximized damage only.
            "stat_value": option.stat_value,
            "discs": [
                dict(_disc_json(disc), id=disc_id)
                for disc, disc_id in zip(option.discs, option.disc_ids)
            ],
            "set_stacks": option.set_stacks,
            "changed_slots": list(option.changed_slots),
            "results": asdict(option.results),
            "set_bonuses": set_bonus_stats(
                list(option.discs), data.disc_sets, option.set_stacks
            ),
        }

    return {
        "objective": result.objective,
        "set_assumption": result.set_assumption,
        "baseline_value": result.baseline_value,
        "baseline_feasible": result.baseline_feasible,
        "already_optimal": result.already_optimal,
        "min_stats": result.min_stats,
        "required_4pc": result.required_4pc,
        "required_2pc": result.required_2pc,
        # Team-element gate (§18): set key -> the element no squad member
        # has; those 4pcs were credited at 0 stacks.
        "gated_sets": result.gated_sets,
        "slot_main_stats": {
            str(slot): main for slot, main in result.slot_main_stats.items()
        },
        "sets_only": result.sets_only,
        "budget_exhausted": result.budget_exhausted,
        "min_panel_stats": result.min_panel_stats,
        # Maximize stat (§15 E5): the stat that outranked damage, the
        # tolerance it was given, and the damage band that implied.
        "maximize_stat": result.maximize_stat,
        "maximize_tolerance": result.maximize_tolerance,
        "damage_ceiling": result.damage_ceiling,
        "damage_floor": result.damage_floor,
        "best": build_option(result.best),
        "alternatives": [build_option(o) for o in result.alternatives],
        "combos_evaluated": result.combos_evaluated,
        "candidates_per_slot": {
            str(slot): n for slot, n in result.candidates_per_slot.items()
        },
        "discs_pruned": result.discs_pruned,
        "discs_excluded": len(data.user_discs) - len(pool),
        # Equipped discs dropped because another agent's loadout reserves
        # them (their slots were optimized from empty).
        "reserved_equipped_dropped": dropped,
        # True when the search ran with loadout locks bypassed.
        "reserved_bypassed": ignore_reserved,
    }


def run_disc_advice(data: AppData, body: dict) -> dict:
    """Each equipped disc's damage contribution and the slot to replace
    first (DOCS/disc_advice_plan.md).

    The body is the same payload as ``/calculate`` plus an optional
    ``advice`` object ``{objective}`` — default ``average`` for direct
    hits and Sheer, ``full`` for the anomaly modes, as in
    :func:`run_optimization`. Direct mode runs
    :func:`~zzz_dmg_calc.disc_advisor.analyze_discs`, rupture
    :func:`~zzz_dmg_calc.disc_advisor.analyze_discs_sheer` and the anomaly
    family :func:`~zzz_dmg_calc.disc_advisor.analyze_discs_anomaly`. Each
    slot carries its disc (with its inventory id when it is saved), its
    set's display name, the contribution / odds metrics, and the best
    possible replacement (``ceiling_disc``).

    Raises:
        ValueError: invalid body, an invalid config, or an unknown
            objective — all with user-facing messages.
    """
    mode = _body_mode(body)
    config = _build_config(body)
    advice_raw = body.get("advice") or {}
    if not isinstance(advice_raw, dict):
        raise ValueError("'advice' must be a JSON object")
    default_objective = "average" if mode in ("direct", "rupture") else "full"
    objective = str(advice_raw.get("objective") or default_objective)
    common = dict(
        consts=data.consts, disc_data=data.disc_data, bosses=data.bosses,
        agents=data.agents, engines=data.engines, disc_sets=data.disc_sets,
        drop_model=(data.drop_model if data.drop_model is not None
                    else load_drop_model(data.disc_data)),
    )
    if mode == "direct":
        advice = analyze_discs(config, objective, **common)
    elif mode == "rupture":
        advice = analyze_discs_sheer(config, objective, **common)
    else:
        advice = analyze_discs_anomaly(config, objective, **common,
                                       anomaly_data=data.anomalies)

    def disc_payload(disc: Disc) -> dict:
        disc_id = next((i for i, d in data.user_discs.items() if d == disc),
                       None)
        return dict(_disc_json(disc), id=disc_id)

    def set_name(disc: Disc) -> str | None:
        entry = data.disc_sets.get(disc.disc_set) if disc.disc_set else None
        return entry.name if entry is not None else None

    return {
        "mode": mode,
        "objective": advice.objective,
        "baseline_value": advice.baseline_value,
        "recommended_slot": advice.recommended_slot,
        "empty_slots": list(advice.empty_slots),
        "relevant_substats": list(advice.relevant_substats),
        "provisional": advice.provisional,
        "sets_per_source": advice.sets_per_source,
        "gated_sets": advice.gated_sets,
        "slots": [
            {
                "slot": s.slot,
                "disc": disc_payload(s.disc),
                "set_name": set_name(s.disc),
                "damage_share": s.damage_share,
                "substat_share": s.substat_share,
                "useful_rolls": s.useful_rolls,
                "total_rolls": s.total_rolls,
                "load_bearing": s.load_bearing,
                "p_set": s.p_set,
                "p_slot": s.p_slot,
                "p_main": s.p_main,
                "p_beat": s.p_beat,
                "percentile": s.percentile,
                "avg_gain_when_beat": s.avg_gain_when_beat,
                "expected_gain": s.expected_gain,
                "ceiling_gain": s.ceiling_gain,
                "ceiling_disc": (_disc_json(s.ceiling_disc)
                                 if s.ceiling_disc is not None else None),
                "drops_needed": s.drops_needed,
                "gain_per_drop": s.gain_per_drop,
            }
            for s in advice.slots
        ],
    }


class UIRequestHandler(BaseHTTPRequestHandler):
    """Routes the endpoints; ``app_data`` is set once at startup.

    Write endpoints (disc inventory, loadouts) mutate the JSON files
    through the validated writers in ``discs.py``, then swap in a freshly
    loaded AppData so every later request sees the new state.
    """

    server_version = "ZZZDmgUI/0.1"
    app_data: AppData
    write_lock = Lock()
    # Stop tokens of running searches, by the page's search_id. Both the
    # search and its cancel use setdefault, so a Stop that lands before
    # the search registers still stops it.
    searches: dict[str, Event] = {}
    searches_lock = Lock()

    @classmethod
    def _search_event(cls, search_id: str) -> Event:
        with cls.searches_lock:
            return cls.searches.setdefault(search_id, Event())

    @classmethod
    def _refresh_user_data(cls) -> None:
        """Reload user-writable data after a write (caller holds the lock)."""
        disc_data = cls.app_data.disc_data
        user_discs = load_user_discs(disc_data)
        cls.app_data = replace(
            cls.app_data,
            user_discs=user_discs,
            loadouts=load_loadouts(disc_data, user_discs=user_discs,
                                   valid_agents=set(cls.app_data.agents),
                                   valid_engines=set(cls.app_data.engines)),
        )

    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:   # noqa: N802 (stdlib naming)
        if self.path in ("/", "/index.html"):
            raw = INDEX_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/data":
            self._send_json(frontend_payload(self.app_data))
        else:
            self._send_json({"error": f"Unknown path {self.path}"}, status=404)

    def do_POST(self) -> None:   # noqa: N802 (stdlib naming)
        routes = {
            "/calculate": self._post_calculate,
            "/optimize": self._post_optimize,
            "/optimize/cancel": self._post_optimize_cancel,
            "/disc-advice": self._post_disc_advice,
            "/discs": self._post_disc,
            "/loadouts": self._post_loadout,
        }
        handler = routes.get(self.path)
        if handler is None:
            self._send_json({"error": f"Unknown path {self.path}"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json({"error": "Request body is not valid JSON"}, status=400)
            return
        if not isinstance(body, dict):
            self._send_json({"error": "Request body must be a JSON object"},
                            status=400)
            return
        try:
            handler(body)
        except (ValueError, TypeError, KeyError) as exc:
            # Includes CalcError/DiscError/etc. — the layers' messages are
            # user-facing by design, so pass them through verbatim.
            self._send_json({"error": str(exc)}, status=400)

    def do_DELETE(self) -> None:   # noqa: N802 (stdlib naming)
        if self.path.startswith("/discs/"):
            disc_id = unquote(self.path[len("/discs/"):])
            try:
                with self.write_lock:
                    delete_user_disc(disc_id)
                    self._refresh_user_data()
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            self._send_json({"user_discs": user_discs_payload(self.app_data)})
        elif self.path.startswith("/loadouts/"):
            name = unquote(self.path[len("/loadouts/"):])
            try:
                with self.write_lock:
                    delete_loadout(name)
                    self._refresh_user_data()
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            self._send_json({"loadouts": loadouts_payload(self.app_data)})
        else:
            self._send_json({"error": f"Unknown path {self.path}"}, status=404)

    def _post_calculate(self, body: dict) -> None:
        self._send_json(run_calculation(self.app_data, body))

    def _post_optimize(self, body: dict) -> None:
        opt_raw = body.get("optimize")
        search_id = (str(opt_raw.get("search_id") or "")
                     if isinstance(opt_raw, dict) else "")
        cancel = self._search_event(search_id) if search_id else None
        try:
            payload = run_optimization(self.app_data, body, cancel=cancel)
        except OptimizeCancelled:
            self._send_json({"error": "Search stopped.", "cancelled": True},
                            status=409)
            return
        finally:
            if search_id:
                with self.searches_lock:
                    self.searches.pop(search_id, None)
        self._send_json(payload)

    def _post_disc_advice(self, body: dict) -> None:
        self._send_json(run_disc_advice(self.app_data, body))

    def _post_optimize_cancel(self, body: dict) -> None:
        """Stop the running search with this ``search_id`` (Stop button)."""
        search_id = str(body.get("search_id") or "")
        if not search_id:
            raise ValueError("'search_id' is required")
        self._search_event(search_id).set()
        self._send_json({"stopped": True})

    def _post_disc(self, body: dict) -> None:
        """Save one disc to the inventory (validated, deduped)."""
        disc = _parse_disc(body)
        with self.write_lock:
            disc_id, created = save_user_disc(disc, self.app_data.disc_data)
            self._refresh_user_data()
        self._send_json({
            "id": disc_id,
            "created": created,
            "user_discs": user_discs_payload(self.app_data),
        })

    def _post_loadout(self, body: dict) -> None:
        """Save the given discs as a loadout of inventory references.

        Each disc is first saved to the inventory (deduped), then the
        loadout is written referencing the resulting ids. ``agent_key``
        records whose build it is (its discs become reserved for that
        agent; see :func:`~zzz_dmg_calc.discs.save_loadout`), and
        ``engine_key`` the W-Engine it wears, which is what lets the page
        derive the build's panel later. A name collision without
        ``overwrite`` returns 400 with ``"exists": true`` so the page can
        ask the user to confirm.
        """
        name = str(body.get("name", "")).strip()
        overwrite = bool(body.get("overwrite"))
        agent = str(body.get("agent_key") or "").strip() or None
        if agent is not None and agent not in self.app_data.agents:
            raise ValueError(f"Unknown agent '{agent}'")
        engine = str(body.get("engine_key") or "").strip() or None
        if engine is not None and engine not in self.app_data.engines:
            raise ValueError(f"Unknown engine '{engine}'")
        discs = [_parse_disc(entry) for entry in body.get("discs", [])]
        if not discs:
            raise ValueError("A loadout needs at least one equipped disc")
        with self.write_lock:
            if name in self.app_data.loadouts and not overwrite:
                self._send_json(
                    {"error": f"Loadout '{name}' already exists", "exists": True},
                    status=400,
                )
                return
            disc_ids = [
                save_user_disc(d, self.app_data.disc_data)[0] for d in discs
            ]
            save_loadout(
                name, str(body.get("description", "")), disc_ids,
                self.app_data.disc_data, agent=agent, engine=engine,
                overwrite=overwrite,
            )
            self._refresh_user_data()
        self._send_json({
            "user_discs": user_discs_payload(self.app_data),
            "loadouts": loadouts_payload(self.app_data),
        })

    def log_message(self, format: str, *args) -> None:
        # Quiet: only calculation posts, not every asset fetch.
        if self.command == "POST":
            print(f"  {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}")


def main(port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    """Load data, start the server on 127.0.0.1, and open the browser."""
    handler = UIRequestHandler
    handler.app_data = load_app_data()

    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"=== ZZZ DMG Optimizer UI ===\nServing on {url}  (Ctrl+C to stop)")
    if open_browser:
        Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ZZZ DMG Optimizer local web UI")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true",
                        help="don't open the browser automatically")
    args = parser.parse_args()
    main(port=args.port, open_browser=not args.no_browser)
