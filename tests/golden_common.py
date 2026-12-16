"""Shared by the golden-equivalence tests and by the script that wrote the fixtures.

Everything here is parametrised by the package name (``pkg``): the fixtures in
``tests/fixtures/golden_*.json`` were produced by running these functions on the
original implementation of the method; the tests run the same functions on
``nesyprom`` and compare. Only synthetic content is used: the AI-written
interviews of ``synthetic_interviews_v1.json``, a scripted LLM and simulated
reads. This file imports nothing from the package under test at module level.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib
import json
import math
import random
import re
import tempfile
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

FIXTURES = Path(__file__).resolve().parent / "fixtures"
INTERVIEWS = FIXTURES / "synthetic_interviews_v1.json"
CSET = ("local_question", ("L",))
ITEM_COLUMNS = (
    "PHQ8_NoInterest",
    "PHQ8_Depressed",
    "PHQ8_Sleep",
    "PHQ8_Tired",
    "PHQ8_Appetite",
    "PHQ8_Failure",
    "PHQ8_Concentrating",
    "PHQ8_Moving",
)


def _gold_class(pkg: str) -> Any:
    records = importlib.import_module(f"{pkg}.records")
    if hasattr(records, "Gold"):
        return records.Gold
    return importlib.import_module(f"{pkg}.bench.metrics").Gold  # research layout


def load_interviews(records: Any, protocol_id: str | None = None) -> list[Any]:
    """The synthetic interviews as ``records.Record`` objects (``records`` is the
    ``records`` module of the package under test). Each row is a list of
    [speaker, text] turns; the participant's turns are the evidence segments and
    the preceding interviewer turn is kept as their question."""

    raw = json.loads(INTERVIEWS.read_text(encoding="utf-8"))
    out = []
    for row in raw["records"]:
        if protocol_id is not None and row["protocol"] != protocol_id:
            continue
        segments = []
        question = ""
        for speaker, text in row["turns"]:
            if speaker in ("Participant", "persona"):
                segments.append(
                    records.Segment(
                        f"t{len(segments) + 1:03d}", text, speaker, question
                    )
                )
            else:
                question = text
        out.append(
            records.Record(
                id=row["id"],
                source_id=row["source"],
                protocol_id=row["protocol"],
                segments=tuple(segments),
                gold=dict(row.get("intended", {})),
                metadata={"synthetic": True, "variant": row.get("variant", "")},
            )
        )
    return out


def modules(pkg: str) -> SimpleNamespace:
    def get(name: str) -> Any:
        return importlib.import_module(f"{pkg}.{name}")

    return SimpleNamespace(
        spec=get("spec"),
        pipeline=get("pipeline"),
        llm=get("llm"),
        base=get("llm.base"),
        daic=get("data.daic_woz"),
        obs=get("analysis.obs"),
        g2=get("analysis.g2"),
        joint=get("fusion.joint"),
        grm=get("fusion.grm"),
        records=get("records"),
        trace=get("trace"),
        gold=_gold_class(pkg),
    )


# ------------------------------------------------------------ scripted reader

_SEGMENT = re.compile(r'^\[(t\d+)\] .*"([^"]*)"$', re.MULTILINE)
_FREQUENCY = re.compile(
    r"(every (?:day|night)|most (?:days|nights)|\w+ (?:nights|days|times) a week"
    r"|all the time|lately|for (?:weeks|months|years))",
    re.IGNORECASE,
)
_STANCE = ("supports", "against", "supports", "unclear")
_RELEVANCE = ("high", "medium", "high", "low")
_SCOPE = ("in_window", "in_window", "historical", "unclear")


def _proposals(request: Any, every: int) -> list[dict[str, str]]:
    """Deterministic evidence proposals cut from the segments shown in the prompt:
    criteria and stances rotate, some quotes are invented (verifier rejects them)."""

    allowed = request.schema["properties"]["items"]["items"]["properties"]["criterion"][
        "enum"
    ]
    items = []
    for i, (segment, text) in enumerate(_SEGMENT.findall(request.user)):
        words = text.split()
        if len(words) < 3 or i % every:
            continue
        n = min(len(words), 3 + i % 5)
        start = i % (len(words) - n + 1)
        match = _FREQUENCY.search(text)
        if match:
            first = len(text[: match.start()].split())
            start = max(0, min(first, len(words) - n))
        quote = " ".join(words[start : start + n])
        phrase = match.group(0) if match and match.group(0) in quote else ""
        if i % 7 == 6:
            quote = "completely invented words nobody said"
        items.append(
            {
                "criterion": allowed[(i * 3 + len(text)) % len(allowed)],
                "segment": segment,
                "quote": quote,
                "stance": _STANCE[i % 4],
                "relevance": _RELEVANCE[(i + len(text)) % 4],
                "time_expression": match.group(0) if match else "",
                "temporal_scope": _SCOPE[(i + 1) % 4],
                "frequency_phrase": phrase,
            }
        )
    return items


def make_responder(pkg: str) -> Any:
    token = modules(pkg).base.TokenLogprob

    def draft(request: Any) -> Any:
        props = request.schema["properties"]
        allowed = props["option"]["enum"]
        h = zlib.crc32(request.user.encode("utf-8"))
        option = allowed[h % len(allowed)]
        weights = [1 + ((h >> (3 * k)) & 7) for k in range(len(allowed))]
        weights[allowed.index(option)] += 6
        probs = {a: w / sum(weights) for a, w in zip(allowed, weights, strict=True)}
        flag_types = props["flags"]["items"]["properties"]["type"]["enum"]
        found = re.search(r"\[(E\d+)\]", request.user)
        flags = (
            [{"type": flag_types[h % len(flag_types)], "evidence": found.group(1)}]
            if h % 3 == 0 and found
            else []
        )
        payload = {
            "reasoning": "scripted",
            "option": option,
            "plausible_options": [option],
            "flags": flags,
        }
        prefix = ['{"', "reason", "ing", '":', ' "', "scripted", '",', ' "']
        prefix += ["option", '":', " "]
        tokens = [token(t, 0.0) for t in prefix]
        top = tuple((str(k), math.log(v)) for k, v in probs.items())
        tokens.append(token(str(option), math.log(probs[option]), top))
        tokens.append(token(",", 0.0))
        return payload, tuple(tokens)

    def respond(request: Any) -> Any:
        if request.role == "m1.evidence":
            return {"items": _proposals(request, 1)}
        if request.role == "m1.recheck":
            return {"items": _proposals(request, 3)}
        if request.role == "m2.draft":
            return draft(request)
        raise AssertionError(f"unexpected role {request.role}")

    return respond


def scripted_caller(pkg: str) -> tuple[Any, Any]:
    ns = modules(pkg)
    client = ns.llm.ScriptedClient(make_responder(pkg))
    return ns.llm.StructuredCaller(client, ns.llm.CallLedger()), client


# ------------------------------------------------------------------ the stages


def normalise(value: Any) -> Any:
    """JSON round trip: tuples become lists, so live objects compare to fixtures."""

    return json.loads(json.dumps(value))


def reader_run(pkg: str, config_path: Path) -> dict[str, Any]:
    """The reader stage (``routing_mode=direct``, scripted LLM) on the six synthetic
    interviews: every LLM request and the trace fields the joint model consumes."""

    ns = modules(pkg)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    protocol = ns.spec.load_protocol(config["protocol"])
    source = ns.spec.load_source_profile(config["source"])
    criteria = [c.id for c in protocol.scored_criteria]
    out: dict[str, Any] = {
        "pipeline": config["pipeline"],
        "source": config["source"],
        "requests": {},
        "traces": {},
        "observations": {},
        "people": {},
    }
    for record in load_interviews(ns.records, protocol.id):
        caller, client = scripted_caller(pkg)
        pipeline = ns.pipeline.MindPipeline(
            caller,
            protocol,
            source,
            ns.pipeline.PipelineConfig.from_dict(config["pipeline"]),
        )
        result = pipeline.run(record)
        trace = result.to_dict()
        out["requests"][record.id] = [dataclasses.asdict(r) for r in client.requests]
        out["traces"][record.id] = {k: v for k, v in trace.items() if k != "config"}
        out["trace_config"] = trace["config"]
        obs = ns.obs.observe(result, criteria, None, path="final")
        out["observations"][record.id] = dataclasses.asdict(obs)
        cset = ns.g2.CandidateSet(*CSET)
        people, dropped = ns.g2.build_people(criteria, {}, cset, {"L": [obs]})
        assert not dropped
        out["people"][record.id] = dataclasses.asdict(people[0])
    return normalise(out)


def write_daic_files(root: Path) -> dict[str, str]:
    """The synthetic interviews as DAIC-WOZ files (transcripts and a train labels
    CSV with deterministic synthetic labels) under ``root``; returns id -> source id."""

    rows = json.loads(INTERVIEWS.read_text(encoding="utf-8"))["records"]
    (root / "transcripts").mkdir(parents=True)
    (root / "labels").mkdir()
    ids = {}
    labels = []
    for n, row in enumerate(rows, start=1):
        pid = str(900 + n)
        ids[pid] = row["id"]
        lines = ["start_time\tstop_time\tspeaker\tvalue"]
        for t, (speaker, text) in enumerate(row["turns"]):
            who = "Participant" if speaker in ("Participant", "persona") else "Ellie"
            lines.append(f"{t}.0\t{t}.9\t{who}\t{text}")
        (root / "transcripts" / f"{pid}_TRANSCRIPT.csv").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        items = [zlib.crc32(f"{pid}/{c}".encode()) % 4 for c in ITEM_COLUMNS]
        labels.append(
            {
                "Participant_ID": pid,
                "PHQ8_Binary": int(sum(items) >= 10),
                "PHQ8_Score": sum(items),
                "Gender": "female",
                **dict(zip(ITEM_COLUMNS, items, strict=True)),
            }
        )
    with open(root / "labels" / "train.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels[0]))
        writer.writeheader()
        writer.writerows(labels)
    return ids


#: fit settings of the end-to-end comparison (small, so that the test stays fast)
E2E_FIT = {"n_grid": 21, "max_iter": 10, "tol": 1e-4}


def end_to_end(pkg: str, config_path: Path) -> dict[str, Any]:
    """DAIC-format files -> reader traces -> JPI fit (``E2E_FIT``) -> predictions,
    the way the original scripts chained them. Returns the artifact and predictions."""

    ns = modules(pkg)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    protocol = ns.spec.load_protocol(config["protocol"])
    source = ns.spec.load_source_profile(config["source"])
    criteria = [c.id for c in protocol.scored_criteria]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_daic_files(root)
        records = ns.daic.load_daic_woz(
            protocol,
            transcripts_dir=root / "transcripts",
            labels_csv=root / "labels" / "train.csv",
            split="train",
            source=source,
        )
        rows = ns.daic.read_labels(root / "labels" / "train.csv")
    golds = {}
    for pid, row in rows.items():
        items = tuple(int(row[c]) for c in ITEM_COLUMNS)
        golds[pid] = ns.gold(items, int(row["PHQ8_Score"]))
    obs = []
    for record in records:
        caller, _ = scripted_caller(pkg)
        pipeline = ns.pipeline.MindPipeline(
            caller,
            protocol,
            source,
            ns.pipeline.PipelineConfig.from_dict(config["pipeline"]),
        )
        result = pipeline.run(record)
        obs.append(ns.obs.observe(result, criteria, golds[record.id], path="final"))
    cset = ns.g2.CandidateSet(*CSET)
    people, dropped = ns.g2.build_people(criteria, golds, cset, {"L": obs})
    assert not dropped
    model = ns.joint.fit_joint(
        people,
        ns.joint.JointConfig(
            n_grid=E2E_FIT["n_grid"], cutoff=10, absence_source="stage"
        ),
        max_iter=E2E_FIT["max_iter"],
        tol=E2E_FIT["tol"],
    )
    artifact = ns.g2.final_artifact(
        "joint",
        cset,
        criteria,
        model.to_dict(),
        {"estimator": "joint", "items": "joint"},
        {
            "split": "train",
            "n_participants": len(people),
            **E2E_FIT,
            "em_iterations": model.n_iter,
            "converged": model.converged,
        },
    )
    estimator = ns.g2.FinalEstimator.from_dict(normalise(artifact))
    blind = [
        dataclasses.replace(p, gold=None, gold_total=None) for p in people
    ]  # prediction needs no labels
    predictions = {
        p.participant: dataclasses.asdict(estimator.predict(p)) for p in blind
    }
    return normalise({"artifact": artifact, "predictions": predictions})


# ------------------------------------------------------------ JPI on a simulation


def simulate_people(pkg: str, n: int, seed: int, prefix: str) -> list[Any]:
    """Eight gold items and eight reads per participant, all driven by one latent
    severity; reads go missing with a probability that grows with severity."""

    ns = modules(pkg)
    gold_items = [
        ns.grm.GRMItem(1.0 + 0.1 * i, (-1.0 + 0.1 * i, 0.3, 1.4 + 0.05 * i))
        for i in range(8)
    ]
    read_items = [
        ns.grm.GRMItem(1.5 + 0.1 * i, (-0.6, 0.4 + 0.02 * i, 1.3)) for i in range(8)
    ]

    def draw(item: Any, theta: float, rng: random.Random) -> int:
        u, acc = rng.random(), 0.0
        for k, p in enumerate(item.probs(theta)):
            acc += p
            if u < acc:
                return k
        return 3

    rng = random.Random(seed)
    people = []
    for k in range(n):
        theta = rng.gauss(0.0, 1.0)
        gold = tuple(draw(it, theta, rng) for it in gold_items)
        reads, absent = [], []
        for it in read_items:
            gone = rng.random() < 1.0 / (1.0 + math.exp(0.5 + 1.0 * theta))
            absent.append(gone)
            reads.append(
                ns.joint.ChannelRead(None, "absent")
                if gone
                else ns.joint.ChannelRead(draw(it, theta, rng), "range")
            )
        people.append(
            ns.joint.JointParticipant(
                f"{prefix}{k}", {"L": tuple(reads)}, gold, sum(gold), tuple(absent)
            )
        )
    return people


def jpi_simulation(pkg: str) -> dict[str, Any]:
    """Fit the final joint model (J3, stage absence) on simulated people and
    predict held-out ones: parameters, EM state and predictive distributions."""

    ns = modules(pkg)
    train = simulate_people(pkg, 90, seed=11, prefix="p")
    held = simulate_people(pkg, 12, seed=12, prefix="h")
    config = ns.joint.JointConfig(n_grid=61, cutoff=10, absence_source="stage")
    model = ns.joint.fit_joint(train, config, max_iter=100, tol=1e-4)
    blind = [dataclasses.replace(p, gold=None, gold_total=None) for p in held]
    return normalise(
        {
            "model": model.to_dict(),
            "n_iter": model.n_iter,
            "converged": model.converged,
            "predictions": {
                p.participant: dataclasses.asdict(model.predict(p)) for p in blind
            },
        }
    )


# ------------------------------------------------------------------ comparison


def assert_close(case: Any, a: Any, b: Any, tol: float, path: str = "") -> None:
    """Equal structure and strings; floats within ``tol`` (absolute or relative)."""

    if isinstance(a, dict) and isinstance(b, dict):
        case.assertEqual(sorted(a), sorted(b), path)
        for key in a:
            assert_close(case, a[key], b[key], tol, f"{path}/{key}")
    elif isinstance(a, list) and isinstance(b, list):
        case.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_close(case, x, y, tol, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        case.assertTrue(
            math.isclose(a, b, rel_tol=tol, abs_tol=tol), f"{path}: {a} != {b}"
        )
    else:
        case.assertEqual(a, b, path)
