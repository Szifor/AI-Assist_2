"""
hara_generator.py  —  Rane Assist HARA Generator
==================================================
Full ISO 26262:2018 Part 3 chained pipeline:

  8.3  Item Definition
    ↓
  8.4  Hazard Identification            → hazard_json
    ↓
  8.4  Operational Situations           → situations_json  (per hazard)
    ↓
  8.5  Hazard Classification
         Severity       S0–S3           → classification_json
         Exposure       E0–E4
         Controllability C0–C3
    ↓
  8.5  ASIL Determination               → asil_json  (S × E × C matrix)
    ↓
  8.6  Safety Goals                     → goals_json  (one per ASIL hazard)
    ↓
  8.7  Functional Safety Concept        (derived from goals)
    ↓
  Appendix A — Safe States + FTTI + Sign-Off

Design principles (mirrors tara_generator.py):
  - Every section: one LLM call for prose/tables + extraction call for JSON
  - JSON injected as structured context into every downstream section
  - ISO 26262 S/E/C rubrics + ASIL table hardcoded in prompts
  - facts.json + RAG chunks always present as grounding context
  - python-docx renders the final Word document
"""

from __future__ import annotations

import io
import json
import os
import re
from datetime import datetime
from typing import Callable, Optional

from docx import Document as DocxDocument
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DOMAINS_PATH = "domains"
CONFIG_PATH  = "config.json"

# ─────────────────────────────────────────────────────────────────────────────
# ISO 26262 METRIC RUBRICS
# ─────────────────────────────────────────────────────────────────────────────

SEVERITY_RUBRIC = """
SEVERITY CLASSIFICATION (ISO 26262:2018 Part 3, Clause 8.5)
------------------------------------------------------------
S0 — No injuries
S1 — Light and moderate injuries
S2 — Severe and life-threatening injuries (survival probable)
S3 — Life-threatening injuries (survival uncertain), fatal injuries

Assessment basis: worst credible outcome of the hazardous event on road users.
"""

EXPOSURE_RUBRIC = """
EXPOSURE CLASSIFICATION (ISO 26262:2018 Part 3, Clause 8.5)
------------------------------------------------------------
E0 — Incredible (negligible probability)
E1 — Very low probability (< 1% of operating time)
E2 — Low probability (1%–10% of operating time)
E3 — Medium probability (10%–50% of operating time)
E4 — High probability (> 50% of operating time, almost every drive)

Assessment basis: frequency of the operational situation in which the
hazard can occur. Consider normal driving conditions.
"""

CONTROLLABILITY_RUBRIC = """
CONTROLLABILITY CLASSIFICATION (ISO 26262:2018 Part 3, Clause 8.5)
-------------------------------------------------------------------
C0 — Controllable in general (all drivers can avoid harm)
C1 — Simply controllable (> 99% of drivers/operators can avoid harm)
C2 — Normally controllable (> 90% of drivers/operators can avoid harm)
C3 — Difficult to control or uncontrollable (< 90% can avoid harm)

Assessment basis: ability of a typical driver to avoid harm when
the hazardous event occurs without prior warning.
"""

ASIL_MATRIX_RUBRIC = """
ASIL DETERMINATION MATRIX (ISO 26262:2018 Part 3, Table 4)
-----------------------------------------------------------
Result = f(Severity, Exposure, Controllability)

         |  C1   |  C2   |  C3
---------|-------|-------|-------
S1 + E1  |  QM   |  QM   |  QM
S1 + E2  |  QM   |  QM   |  QM
S1 + E3  |  QM   |  QM   |  A
S1 + E4  |  QM   |  A    |  B
S2 + E1  |  QM   |  QM   |  QM
S2 + E2  |  QM   |  QM   |  A
S2 + E3  |  QM   |  A    |  B
S2 + E4  |  A    |  B    |  C
S3 + E1  |  QM   |  QM   |  A
S3 + E2  |  QM   |  A    |  B
S3 + E3  |  A    |  B    |  C
S3 + E4  |  B    |  C    |  D

ASIL Levels: QM (Quality Management only) → A → B → C → D (most stringent)
S0 always results in QM regardless of E and C.
"""

FTTI_RUBRIC = """
FAULT TOLERANT TIME INTERVAL (FTTI) — ISO 26262:2018 Part 1
------------------------------------------------------------
FTTI = time span from occurrence of fault to potential occurrence of hazardous event
     = Emergency Operation Time (EOT) + Time to Detect (TTD)

Typical FTTI ranges for automotive systems:
  Steering systems  : 20–100 ms
  Braking systems   : 50–150 ms
  Powertrain        : 100–500 ms
  Body/comfort      : > 1000 ms

Safe State must be reached within FTTI.
"""

# ─────────────────────────────────────────────────────────────────────────────
# RAG + FACTS HELPERS (mirrors tara_generator.py)
# ─────────────────────────────────────────────────────────────────────────────

def _load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def _load_facts(domain: str) -> str:
    p = os.path.join(DOMAINS_PATH, domain, "facts.json")
    if not os.path.exists(p):
        return ""
    with open(p) as f:
        facts = json.load(f)
    return (
        "\n--- VERIFIED ISO 26262 FACTS ---\n"
        + json.dumps(facts, indent=2)
    )


_embeddings_cache: Optional[HuggingFaceEmbeddings] = None
_vs_cache: dict[str, FAISS] = {}


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings_cache
    if _embeddings_cache is None:
        _embeddings_cache = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return _embeddings_cache


def _get_vs(domain: str) -> FAISS:
    if domain not in _vs_cache:
        vs_path = os.path.join(DOMAINS_PATH, domain, "vectorstore")
        _vs_cache[domain] = FAISS.load_local(
            vs_path, _get_embeddings(),
            allow_dangerous_deserialization=True
        )
    return _vs_cache[domain]


def _rag(domain: str, query: str, k: int = 8) -> str:
    vs   = _get_vs(domain)
    docs = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": 20}
    ).invoke(query)
    chunks = "\n\n".join(d.page_content for d in docs)
    facts  = _load_facts(domain)
    if len(chunks.strip()) < 200:
        return facts
    return chunks + "\n" + facts


# ─────────────────────────────────────────────────────────────────────────────
# LLM HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _llm() -> OllamaLLM:
    # Fast model for structured generation — swap to llama3.1:8b for higher quality
    return OllamaLLM(model="llama3.2:3b", temperature=0)


def _generate(prompt_template: str, variables: dict, min_length: int = 100) -> str:
    """Run one LLM call. Retries once if output is too short."""
    prompt = PromptTemplate.from_template(prompt_template)
    chain  = prompt | _llm() | StrOutputParser()
    result = chain.invoke(variables)
    if len(result.strip()) < min_length:
        print("    ⚠️  Output too short, retrying...")
        result = chain.invoke(variables)
    return result


def _extract_json(raw_text: str, extraction_prompt: str) -> dict | list:
    """
    Extract structured JSON from LLM prose.
    Calls LLM directly — bypasses PromptTemplate to avoid { } parsing issues.
    """
    full_prompt = (
        "Extract structured data from the text below and return ONLY valid JSON.\n"
        "No explanation, no markdown fences, no preamble — raw JSON only.\n\n"
        + extraction_prompt
        + "\n\nTEXT TO EXTRACT FROM:\n"
        + raw_text[:4000]
        + "\n\nJSON:"
    )
    raw = _llm().invoke(full_prompt)
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"(\[.*\]|\{.*\})", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except Exception:
                pass
        return {}


def _normalize_ids(items: list, prefix: str, id_field: str = "id") -> list:
    """Force proper prefixed IDs (H-01, OS-01, SG-01 etc.) on all items."""
    id_map = {}
    for i, item in enumerate(items):
        old_id = str(item.get(id_field, "")).strip()
        new_id = f"{prefix}-{str(i+1).zfill(2)}"
        if not re.match(rf"^{re.escape(prefix)}-\d+$", old_id):
            id_map[old_id] = new_id
        item[id_field] = (
            id_map.get(old_id, old_id) if old_id in id_map
            else (old_id if re.match(rf"^{re.escape(prefix)}-\d+$", old_id) else new_id)
        )
    # Fix cross-reference fields
    for item in items:
        for field in ["hazard_id", "situation_id", "goal_id"]:
            if field in item:
                old = str(item[field]).strip()
                if old in id_map:
                    item[field] = id_map[old]
    return items


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE SECTION GENERATORS
# ─────────────────────────────────────────────────────────────────────────────

def gen_item_definition(product_name: str, product_description: str,
                        domain: str) -> tuple[str, dict]:
    ctx = _rag(domain, f"item definition functional safety boundary interfaces {product_name}", k=6)

    prose = _generate("""
You are a functional safety engineer performing HARA per ISO 26262:2018 Part 3.

PRODUCT: {product_name}
DESCRIPTION: {product_description}

Write SECTION 1 — ITEM DEFINITION (Clause 8.3) in professional technical report style.

1.1 Purpose and Scope
    - Objective of this HARA document
    - Applicable standards: ISO 26262:2018, ISO 21448:2022 (SOTIF) where relevant
    - Relationship to system design phase

1.2 Item Description
    - Primary functions of the item
    - Intended use and operating environment
    - Vehicle type, speed range, road conditions
    - Preliminary safety classification

1.3 System Boundary
    Write a boundary table with columns:
    | Element ID | Element Name | Type | Inside/Outside Boundary | Interface Description |
    Include: ECU hardware, software, sensors, actuators, communication buses,
    external systems (other ECUs, cloud, driver, road environment)

1.4 Functions and Sub-functions
    | Function ID | Function Name | Description | Safety-Relevant (Y/N) | Failure Mode |

1.5 Operational Modes
    List all modes: Normal operation | Degraded mode | Limp home | Off | Diagnostic
    For each: description and safety implications

1.6 Assumptions and Exclusions
    - Items assumed correct by design
    - What is explicitly out of scope for this HARA

Citation: [Source: ISO 26262:2018, Clause 8.3]
Do NOT invent clause sub-numbers.

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "context": ctx
    })

    data = _extract_json(prose, """
Extract a JSON object:
{
  "functions": [
    {"id": "F-01", "name": "function name", "safety_relevant": true}
  ],
  "operational_modes": ["Normal", "Degraded", "Limp Home", "Off"],
  "boundary_elements": [
    {"id": "BE-01", "name": "element name", "inside": true}
  ],
  "assumptions": ["assumption 1"]
}
""")
    return prose, data


def gen_hazard_identification(product_name: str, product_description: str,
                               domain: str, item_data: dict) -> tuple[str, list]:
    ctx = _rag(domain, f"hazard identification malfunction failure effect {product_name}", k=8)
    functions_json = json.dumps(item_data.get("functions", []), indent=2)

    prose = _generate("""
You are a functional safety engineer performing HARA per ISO 26262:2018 Part 3, Clause 8.4.

PRODUCT: {product_name}
DESCRIPTION: {product_description}
ITEM FUNCTIONS: {functions}

Write SECTION 2 — HAZARD IDENTIFICATION (Clause 8.4).

2.1 Hazard Identification Methodology
    Explain the guideword-based approach (based on FMEA / HAZOP principles).
    A hazard is a potential source of physical injury or damage to health.
    Hazards arise from malfunctions of safety-relevant functions.
    Use guidewords: No function | Partial function | Unintended function |
    Erroneous function | Reversed function | Too early | Too late

2.2 Hazard List
    Identify ALL hazards for EVERY safety-relevant function.
    | Hazard ID | Function ID | Function Name | Guideword | Hazard Description | Potential Effect on Road User |

    For a steering system consider:
    - Loss of steering assist (No function)
    - Unintended steering (Unintended function)
    - Reduced steering response (Partial function)
    - Erroneous torque output (Erroneous function)
    - Delayed response (Too late)
    - Premature activation (Too early)

    Produce MINIMUM 12 hazards across all safety-relevant functions.

2.3 Hazard Screening
    Identify which hazards are safety-relevant (S1 or higher possible) and
    which are QM (S0 only). QM hazards are excluded from further ASIL analysis.

Citation: [Source: ISO 26262:2018, Clause 8.4]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "functions": functions_json,
        "context": ctx
    })

    hazards = _extract_json(prose, """
Extract a JSON array of hazards:
[
  {
    "id": "H-01",
    "function_id": "F-01",
    "function_name": "function name",
    "guideword": "No function|Partial function|Unintended function|Erroneous function|Too early|Too late",
    "description": "Hazard description",
    "effect": "Potential effect on road user"
  }
]
Return only the JSON array.
""")
    if not isinstance(hazards, list):
        hazards = []
    hazards = _normalize_ids(hazards, "H")
    return prose, hazards


def gen_operational_situations(product_name: str, domain: str,
                                hazards: list) -> tuple[str, list]:
    ctx = _rag(domain, f"operational situation driving scenario exposure {product_name}", k=6)
    hazard_summary = json.dumps(
        [{"id": h.get("id"), "description": h.get("description"),
          "effect": h.get("effect")} for h in hazards[:15]],
        indent=2
    )

    prose = _generate("""
You are a functional safety engineer writing Section 3 of a HARA per ISO 26262:2018.

PRODUCT: {product_name}
HAZARDS IDENTIFIED: {hazards}

Write SECTION 3 — OPERATIONAL SITUATIONS AND SCENARIOS (Clause 8.4).

3.1 Operational Situation Methodology
    An operational situation is a driving scenario in which a hazard can lead to
    a hazardous event. Each hazard must be assessed across ALL relevant situations.

3.2 Operational Situations Catalogue
    Define ALL applicable operational situations for this item:
    | Situation ID | Situation Description | Road Type | Speed Range | Traffic | Weather | Frequency |

    Cover ALL of:
    - Highway driving (high speed, sustained)
    - Urban driving (low speed, frequent stops, pedestrians)
    - Parking / low speed manoeuvre
    - Emergency braking scenario
    - Wet / slippery road surface
    - Night driving / reduced visibility
    - Lane change manoeuvre
    - Intersection / junction negotiation
    - Vehicle following / platooning

3.3 Hazardous Event Matrix
    Map every hazard to the operational situations where it is relevant:
    | Hazard ID | Hazard Description | Applicable Situation IDs | Worst-Case Situation |

3.4 Hazardous Event Descriptions
    For the top 8 most critical combinations, write a full hazardous event description:
    | HE ID | Hazard ID | Situation ID | Hazardous Event Description | Potential Consequence |

Citation: [Source: ISO 26262:2018, Clause 8.4]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "hazards": hazard_summary,
        "context": ctx
    })

    situations = _extract_json(prose, """
Extract a JSON array of operational situations:
[
  {
    "id": "OS-01",
    "description": "Situation description",
    "speed_range": "e.g. 80-130 km/h",
    "frequency": "High|Medium|Low"
  }
]
Return only the JSON array.
""")
    if not isinstance(situations, list):
        situations = []
    situations = _normalize_ids(situations, "OS")
    return prose, situations


def gen_hazard_classification(product_name: str, domain: str,
                               hazards: list,
                               situations: list) -> tuple[str, list]:
    ctx = _rag(domain, f"severity exposure controllability hazard classification {product_name}", k=6)

    hazard_summary = json.dumps(
        [{"id": h.get("id"), "description": h.get("description"),
          "effect": h.get("effect")} for h in hazards[:15]],
        indent=2
    )
    situation_summary = json.dumps(
        [{"id": s.get("id"), "description": s.get("description"),
          "speed_range": s.get("speed_range")} for s in situations[:10]],
        indent=2
    )

    prose = _generate("""
You are a functional safety engineer writing Section 4 of a HARA per ISO 26262:2018 Part 3, Clause 8.5.

PRODUCT: {product_name}

HAZARDS: {hazards}
OPERATIONAL SITUATIONS: {situations}

{severity_rubric}
{exposure_rubric}
{controllability_rubric}

Write SECTION 4 — HAZARD CLASSIFICATION (Clause 8.5).

4.1 Classification Methodology
    Explain that each hazardous event (hazard × operational situation combination)
    is independently rated for S, E, and C. Worst-case combination drives the ASIL.

4.2 Severity Rating Table
    Rate EVERY hazard's worst-case consequence.
    | Hazard ID | Hazard Description | Worst-Case Consequence | Severity Rating | Justification |

    Use ONLY: S0 | S1 | S2 | S3

4.3 Exposure Rating Table
    Rate each operational situation.
    | Situation ID | Situation Description | Exposure Rating | Justification |

    Use ONLY: E0 | E1 | E2 | E3 | E4

4.4 Controllability Rating Table
    Rate each hazard in its worst-case operational situation.
    | Hazard ID | Situation ID | Controllability Rating | Justification |

    Use ONLY: C0 | C1 | C2 | C3

Citation: [Source: ISO 26262:2018, Clause 8.5]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "hazards": hazard_summary,
        "situations": situation_summary,
        "severity_rubric": SEVERITY_RUBRIC,
        "exposure_rubric": EXPOSURE_RUBRIC,
        "controllability_rubric": CONTROLLABILITY_RUBRIC,
        "context": ctx
    })

    classification = _extract_json(prose, """
Extract a JSON array of hazard classifications:
[
  {
    "hazard_id": "H-01",
    "severity": "S0|S1|S2|S3",
    "exposure": "E0|E1|E2|E3|E4",
    "controllability": "C0|C1|C2|C3",
    "worst_situation_id": "OS-01"
  }
]
Return only the JSON array.
""")
    if not isinstance(classification, list):
        classification = []
    return prose, classification


def gen_asil_determination(product_name: str, domain: str,
                            hazards: list,
                            classification: list) -> tuple[str, list]:
    ctx = _rag(domain, f"ASIL determination safety goal ISO 26262 {product_name}", k=6)

    # Merge hazard + classification data
    class_map = {c.get("hazard_id"): c for c in classification}
    combined  = []
    for i, h in enumerate(hazards[:20]):
        hid = h.get("id", f"H-{str(i+1).zfill(2)}")
        cls = class_map.get(hid, {})
        # Positional fallback
        if not cls and i < len(classification):
            cls = classification[i]
        combined.append({
            "hazard_id":       hid,
            "description":     h.get("description", ""),
            "effect":          h.get("effect", ""),
            "severity":        cls.get("severity", "S2"),
            "exposure":        cls.get("exposure", "E3"),
            "controllability": cls.get("controllability", "C2"),
        })

    prose = _generate("""
You are a functional safety engineer writing Section 5 of a HARA per ISO 26262:2018 Part 3.

PRODUCT: {product_name}

CLASSIFIED HAZARDS:
{combined}

{asil_matrix}

Write SECTION 5 — ASIL DETERMINATION (Clause 8.5).

5.1 ASIL Determination Methodology
    Explain that ASIL is determined by looking up the combination of S, E, C
    in the ISO 26262 Part 3 Table 4 matrix. ASIL D is the most stringent.
    QM means no specific functional safety requirements from ISO 26262.

5.2 ASIL Determination Table
    For EVERY hazard, determine the ASIL.
    | Hazard ID | Hazard Description | S | E | C | ASIL | Justification |

    Apply the matrix STRICTLY. Show your working (e.g. S3 + E4 + C3 → ASIL D).
    If multiple operational situations apply, use the one yielding the highest ASIL.

5.3 ASIL Distribution Summary
    Count: ASIL D / ASIL C / ASIL B / ASIL A / QM
    Identify which hazards drive the highest safety integrity requirements.

5.4 ASIL Decomposition Candidates
    For any ASIL C or D result, note whether ASIL decomposition
    (e.g. ASIL D → ASIL B(D) + ASIL B(D)) may be applicable in product development.

Citation: [Source: ISO 26262:2018, Clause 8.5]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "combined": json.dumps(combined, indent=2),
        "asil_matrix": ASIL_MATRIX_RUBRIC,
        "context": ctx
    })

    asil_data = _extract_json(prose, """
Extract a JSON array:
[
  {
    "hazard_id": "H-01",
    "description": "brief description",
    "severity": "S0|S1|S2|S3",
    "exposure": "E0|E1|E2|E3|E4",
    "controllability": "C0|C1|C2|C3",
    "asil": "QM|ASIL A|ASIL B|ASIL C|ASIL D"
  }
]
Return only the JSON array.
""")
    if not isinstance(asil_data, list):
        asil_data = []
    return prose, asil_data


def gen_safety_goals(product_name: str, product_description: str,
                     domain: str, asil_data: list,
                     hazards: list) -> tuple[str, list]:
    ctx = _rag(domain, f"safety goal ASIL functional safety requirement {product_name}", k=6)

    # Filter to non-QM hazards only — these require safety goals
    non_qm = [
        {"hazard_id": a.get("hazard_id"), "description": a.get("description"),
         "asil": a.get("asil"), "effect": next(
             (h.get("effect") for h in hazards if h.get("id") == a.get("hazard_id")), ""
         )}
        for a in asil_data if a.get("asil", "QM") != "QM"
    ]

    prose = _generate("""
You are a functional safety engineer writing Section 6 of a HARA per ISO 26262:2018 Part 3, Clause 8.6.

PRODUCT: {product_name}
DESCRIPTION: {product_description}

NON-QM HAZARDS REQUIRING SAFETY GOALS:
{non_qm}

Write SECTION 6 — SAFETY GOALS (Clause 8.6).

6.1 Safety Goal Derivation Methodology
    Each non-QM hazard must have at least one safety goal.
    A safety goal is a top-level safety requirement — it must be:
    - Expressed at vehicle/item level (not implementation level)
    - Stated as a constraint: "[Item] shall avoid [hazardous event]"
    - Assigned the ASIL of the hazard it addresses
    - Given a Safe State (the state the system must reach to avoid harm)

6.2 Safety Goals Table
    | SG ID | Safety Goal Statement | Linked Hazard IDs | ASIL | Safe State | FTTI (ms) | Verification Method |

    FTTI guidance: time from fault to hazardous event — typically 20–100ms for steering.
    Safe states: Loss of assist (vehicle still steerable manually) |
    Controlled deceleration | Degraded mode (reduced assist) | System shutdown

6.3 Safety Goal Rationale
    For each safety goal, provide:
    - Why this goal addresses the identified hazard
    - How the safe state prevents harm
    - What assumptions are made about driver reaction time

6.4 QM Hazards Register
    List all QM-rated hazards with justification for QM classification.
    These are handled by quality management processes, not ISO 26262 development.

Citation: [Source: ISO 26262:2018, Clause 8.6]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "non_qm": json.dumps(non_qm, indent=2),
        "context": ctx
    })

    goals = _extract_json(prose, """
Extract a JSON array of safety goals:
[
  {
    "id": "SG-01",
    "statement": "Full safety goal statement",
    "hazard_ids": ["H-01", "H-02"],
    "asil": "ASIL A|ASIL B|ASIL C|ASIL D",
    "safe_state": "Description of safe state",
    "ftti_ms": 100
  }
]
Return only the JSON array.
""")
    if not isinstance(goals, list):
        goals = []
    goals = _normalize_ids(goals, "SG")
    return prose, goals


def gen_functional_safety_concept(product_name: str, product_description: str,
                                   domain: str, goals: list,
                                   asil_data: list) -> str:
    ctx = _rag(domain, f"functional safety concept requirement allocation architecture {product_name}", k=6)
    goals_summary = json.dumps(
        [{"id": g.get("id"), "statement": g.get("statement"),
          "asil": g.get("asil"), "safe_state": g.get("safe_state"),
          "ftti_ms": g.get("ftti_ms")} for g in goals],
        indent=2
    )

    return _generate("""
You are a functional safety engineer writing Section 7 of a HARA per ISO 26262:2018 Part 3, Clause 8.7.

PRODUCT: {product_name}
DESCRIPTION: {product_description}

SAFETY GOALS: {goals}

Write SECTION 7 — FUNCTIONAL SAFETY CONCEPT (Clause 8.7).

7.1 Functional Safety Concept Derivation Methodology
    The FSC derives Functional Safety Requirements (FSR) from safety goals
    and allocates them to architectural elements.

7.2 Functional Safety Requirements Table
    For each safety goal, derive FSRs:
    | FSR ID | SG ID | ASIL | Functional Safety Requirement (SHALL statement) | Allocated Element | Rationale |

    Allocated elements: ECU Hardware | ECU Software | Sensor | Actuator |
    Communication Bus | Diagnostic System | Driver Interface

    Each FSR must be:
    - Testable and verifiable
    - Allocated to a specific architectural element
    - ASIL-tagged matching the parent safety goal

7.3 Safety Mechanism Candidates
    For each ASIL C/D requirement, identify candidate safety mechanisms:
    | FSR ID | ASIL | Candidate Safety Mechanism | Mechanism Type | Coverage Estimate |

    Mechanism types: Hardware redundancy | Software monitoring | Plausibility check |
    Watchdog | End-to-end protection | Diverse redundancy

7.4 Safety Architecture Overview
    Describe the conceptual safety architecture:
    - Single point of failure analysis summary
    - Redundancy strategy
    - Diagnostic coverage targets per ASIL level

7.5 Safety Goal — Requirement Traceability Matrix
    | SG ID | ASIL | FSR ID(s) | Safe State | FTTI |

7.6 HARA Work Product Completion Checklist (ISO 26262 Part 3)
    | Work Product | Clause | Status | Location |
    Include: WP-08-01 (item definition), WP-08-02 (hazard analysis),
    WP-08-03 (safety goals), WP-08-04 (functional safety concept)

Citation: [Source: ISO 26262:2018, Clause 8.7]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "goals": goals_summary,
        "context": ctx
    })


def gen_safe_states_and_signoff(product_name: str, domain: str,
                                 goals: list, asil_data: list) -> str:
    ctx = _rag(domain, f"safe state FTTI diagnostic coverage sign-off {product_name}", k=4)

    goal_summary = json.dumps(
        [{"id": g.get("id"), "asil": g.get("asil"),
          "safe_state": g.get("safe_state"), "ftti_ms": g.get("ftti_ms")} for g in goals],
        indent=2
    )
    asil_counts = {}
    for a in asil_data:
        level = a.get("asil", "QM")
        asil_counts[level] = asil_counts.get(level, 0) + 1

    return _generate("""
You are a functional safety engineer writing the final section of a HARA report
per ISO 26262:2018 Part 3.

PRODUCT: {product_name}
SAFETY GOALS: {goals}
ASIL DISTRIBUTION: {asil_counts}
{ftti_rubric}

Write APPENDIX A — SAFE STATES, FTTI AND SIGN-OFF.

A.1 Safe State Register
    For every safety goal, define the safe state in detail:
    | SG ID | ASIL | Safe State Description | How Safe State is Reached | Transition Time |
    Safe states must be reachable within the FTTI.

A.2 FTTI Analysis
    | SG ID | FTTI (ms) | Emergency Operation Time | Time to Detect | Basis for FTTI Value |
    Show the arithmetic: FTTI = EOT + TTD

A.3 Diagnostic Coverage Requirements
    Per ASIL level, state the required diagnostic coverage:
    | ASIL | Min Diagnostic Coverage | Applicable Safety Mechanisms |
    ASIL D: ≥ 99% | ASIL C: ≥ 97% | ASIL B: ≥ 90% | ASIL A: ≥ 60% | QM: none

A.4 HARA Summary Statistics
    - Total hazards identified: [count]
    - Safety-relevant hazards: [count]
    - ASIL distribution: D[n] | C[n] | B[n] | A[n] | QM[n]
    - Safety goals defined: [count]
    - Functional safety requirements: [count]

A.5 Key Findings and Assumptions
    Top 5 safety-critical findings from this HARA.
    Key assumptions that must hold for this analysis to remain valid.

A.6 Next Steps
    - Actions before system design phase (ISO 26262 Part 4)
    - Documents to produce: Safety Plan, Technical Safety Concept, FMEA
    - HARA review trigger conditions (design change, new operational mode, etc.)

A.7 Document Control
    | Version | Date | Author | Reviewer | Change Description |

A.8 Sign-Off
    | Role | Name | Signature | Date |
    Roles: HARA Author | Functional Safety Manager | System Architect |
    Project Manager | OEM Representative

A.9 References
    List all standards: ISO 26262:2018 Parts 1-3, ISO 21448:2022 (SOTIF),
    IEC 61508, any OEM-specific functional safety requirements.

Citation: [Source: ISO 26262:2018, Clause 8.5] for ASIL determination
Citation: [Source: ISO 26262:2018, Clause 8.6] for safety goals

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "goals": goal_summary,
        "asil_counts": json.dumps(asil_counts, indent=2),
        "ftti_rubric": FTTI_RUBRIC,
        "context": ctx
    })


# ─────────────────────────────────────────────────────────────────────────────
# DOCX RENDERER  (mirrors tara_generator.py style)
# ─────────────────────────────────────────────────────────────────────────────

NAVY  = RGBColor(0x1F, 0x4E, 0x79)
BLUE  = RGBColor(0x2E, 0x75, 0xB6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DGREEN = "375623"   # ASIL D — dark green header
LGREY  = "F2F2F2"
DBLUE  = "1F4E79"


def _shd(cell, fill_hex: str):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  fill_hex)
    tcPr.append(shd)


def _cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tc    = cell._tc
    tcPr  = tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom),
                      ("left", left), ("right", right)]:
        m = OxmlElement(f"w:{side}")
        m.set(qn("w:w"),    str(val))
        m.set(qn("w:type"), "dxa")
        tcMar.append(m)
    tcPr.append(tcMar)


def _style_doc(doc: DocxDocument):
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    for lvl, sz in [(1, 14), (2, 12), (3, 11)]:
        s = doc.styles[f"Heading {lvl}"]
        s.font.name      = "Calibri"
        s.font.size      = Pt(sz)
        s.font.bold      = True
        s.font.color.rgb = NAVY


def _cover_page(doc: DocxDocument, product_name: str, company: str):
    s = doc.sections[0]
    s.page_width    = Cm(21)
    s.page_height   = Cm(29.7)
    s.left_margin   = Cm(2.5)
    s.right_margin  = Cm(2.5)
    s.top_margin    = Cm(2)
    s.bottom_margin = Cm(2)

    for _ in range(6):
        doc.add_paragraph()

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("HAZARD ANALYSIS AND RISK ASSESSMENT")
    r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = NAVY

    t2 = doc.add_paragraph()
    t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = t2.add_run("(HARA) REPORT")
    r2.font.size = Pt(22); r2.font.bold = True; r2.font.color.rgb = NAVY

    doc.add_paragraph()

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r3 = sub.add_run(product_name)
    r3.font.size = Pt(18); r3.font.bold = True; r3.font.color.rgb = BLUE

    doc.add_paragraph()

    for line in [
        f"Prepared by: {company}",
        "Applicable Standard: ISO 26262:2018 · ISO 21448:2022 (SOTIF)",
        f"Date: {datetime.today().strftime('%d %B %Y')}",
        "Version: 1.0 — DRAFT FOR REVIEW",
        "Classification: COMPANY CONFIDENTIAL",
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(line).font.size = Pt(11)

    doc.add_page_break()


def _toc_page(doc: DocxDocument):
    doc.add_heading("Table of Contents", level=1)
    note = doc.add_paragraph(
        "Right-click in Microsoft Word → Update Field to generate Table of Contents."
    )
    note.runs[0].font.italic = True
    note.runs[0].font.size   = Pt(9)

    p   = doc.add_paragraph()
    run = p.add_run()
    fc1 = OxmlElement("w:fldChar"); fc1.set(qn("w:fldCharType"), "begin")
    ins = OxmlElement("w:instrText")
    ins.set(qn("xml:space"), "preserve")
    ins.text = 'TOC \\o "1-3" \\h \\z \\u'
    fc2 = OxmlElement("w:fldChar"); fc2.set(qn("w:fldCharType"), "separate")
    fc3 = OxmlElement("w:fldChar"); fc3.set(qn("w:fldCharType"), "end")
    run._r.append(fc1); run._r.append(ins)
    run._r.append(fc2); run._r.append(fc3)
    doc.add_page_break()


def _render_pipe_table(doc: DocxDocument, raw: str, header_fill: str = DBLUE):
    lines  = [l.strip() for l in raw.strip().splitlines() if "|" in l]
    rows   = [l for l in lines if not re.match(r"^[\s|:-]+$", l)]
    if len(rows) < 2:
        doc.add_paragraph(raw)
        return

    parsed = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
    ncols  = max(len(r) for r in parsed)
    parsed = [r + [""] * (ncols - len(r)) for r in parsed]

    col_w_cm = 16.0 / ncols
    table    = doc.add_table(rows=len(parsed), cols=ncols)
    table.style     = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, row_data in enumerate(parsed):
        row = table.rows[i]
        for j, txt in enumerate(row_data):
            cell = row.cells[j]
            cell.width = Cm(col_w_cm)
            _cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

            # ASIL colour coding
            asil_color = None
            t_lower = txt.strip().lower()
            if t_lower == "asil d":
                asil_color = "FF0000"
            elif t_lower == "asil c":
                asil_color = "FF6600"
            elif t_lower == "asil b":
                asil_color = "FFCC00"
            elif t_lower == "asil a":
                asil_color = "92D050"
            elif t_lower == "qm":
                asil_color = "FFFFFF"

            if i == 0:
                _shd(cell, header_fill)
            elif i % 2 == 0:
                _shd(cell, LGREY)
            if asil_color:
                _shd(cell, asil_color)

            for para in cell.paragraphs:
                para.clear()
                run = para.add_run(txt)
                run.font.size = Pt(8.5)
                if i == 0:
                    run.font.bold      = True
                    run.font.color.rgb = WHITE

    doc.add_paragraph()


def _render_section(doc: DocxDocument, title: str, prose: str):
    doc.add_heading(title, level=1)

    blocks = re.split(r"\n{2,}", prose.strip())
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        if block.startswith("#### "):
            doc.add_heading(block[5:], level=4)
        elif block.startswith("### "):
            doc.add_heading(block[4:], level=3)
        elif block.startswith("## "):
            doc.add_heading(block[3:], level=2)
        elif "|" in block and block.count("|") >= 4:
            _render_pipe_table(doc, block)
        elif block.startswith("- ") or block.startswith("* "):
            for item in block.splitlines():
                clean = item.lstrip("-* ").strip()
                if clean:
                    p = doc.add_paragraph(style="List Bullet")
                    p.add_run(clean).font.size = Pt(10)
        else:
            lines = block.splitlines()
            first = lines[0].strip()
            if (len(first) < 90 and
                    re.match(r"^(\d+\.\d+|[A-Z]\.\d+)\s+\S", first)):
                doc.add_heading(first, level=2)
                rest = "\n".join(lines[1:]).strip()
                if rest:
                    p = doc.add_paragraph(rest)
                    p.paragraph_format.space_after = Pt(6)
            else:
                p = doc.add_paragraph(block)
                p.paragraph_format.space_after = Pt(6)

    doc.add_page_break()


def _build_docx(product_name: str, company: str,
                sections: dict[str, str]) -> bytes:
    doc = DocxDocument()
    _style_doc(doc)
    _cover_page(doc, product_name, company)
    _toc_page(doc)

    order = [
        ("item_definition",          "Section 1 — Item Definition (Clause 8.3)"),
        ("hazard_identification",    "Section 2 — Hazard Identification (Clause 8.4)"),
        ("operational_situations",   "Section 3 — Operational Situations (Clause 8.4)"),
        ("hazard_classification",    "Section 4 — Hazard Classification (Clause 8.5)"),
        ("asil_determination",       "Section 5 — ASIL Determination (Clause 8.5)"),
        ("safety_goals",             "Section 6 — Safety Goals (Clause 8.6)"),
        ("functional_safety_concept","Section 7 — Functional Safety Concept (Clause 8.7)"),
        ("safe_states_signoff",      "Appendix A — Safe States, FTTI and Sign-Off"),
    ]

    for key, title in order:
        if key in sections and sections[key]:
            _render_section(doc, title, sections[key])

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def run_hara(
    product_name: str,
    product_description: str,
    domain: str = "functional_safety",
    progress_callback: Optional[Callable[[int, str, int], None]] = None,
) -> bytes:
    """
    Run the full HARA pipeline and return a .docx as bytes.

    Pipeline (8 sections, ~16 LLM calls total):
      1. Item Definition (8.3)
      2. Hazard Identification (8.4)
      3. Operational Situations (8.4)
      4. Hazard Classification — S/E/C (8.5)
      5. ASIL Determination (8.5)
      6. Safety Goals (8.6)
      7. Functional Safety Concept (8.7)
      8. Safe States, FTTI + Sign-Off (Appendix A)
    """
    config  = _load_config()
    company = config.get("company", "Rane Steering Systems")
    total   = 8
    step    = 0
    sections: dict[str, str] = {}

    def _step(label: str):
        nonlocal step
        step += 1
        print(f"  [{step}/{total}] {label} ...")
        if progress_callback:
            progress_callback(step, label, total)

    print(f"\n🛡️  HARA pipeline starting: {product_name}")

    # 1 ── Item Definition
    _step("Item Definition (Clause 8.3)")
    prose, item_data = gen_item_definition(product_name, product_description, domain)
    sections["item_definition"] = prose

    # 2 ── Hazard Identification
    _step("Hazard Identification (Clause 8.4)")
    prose, hazards = gen_hazard_identification(product_name, product_description, domain, item_data)
    sections["hazard_identification"] = prose

    # 3 ── Operational Situations
    _step("Operational Situations (Clause 8.4)")
    prose, situations = gen_operational_situations(product_name, domain, hazards)
    sections["operational_situations"] = prose

    # 4 ── Hazard Classification
    _step("Hazard Classification — S/E/C (Clause 8.5)")
    prose, classification = gen_hazard_classification(product_name, domain, hazards, situations)
    sections["hazard_classification"] = prose

    # 5 ── ASIL Determination
    _step("ASIL Determination (Clause 8.5)")
    prose, asil_data = gen_asil_determination(product_name, domain, hazards, classification)
    sections["asil_determination"] = prose

    # 6 ── Safety Goals
    _step("Safety Goals (Clause 8.6)")
    prose, goals = gen_safety_goals(product_name, product_description, domain, asil_data, hazards)
    sections["safety_goals"] = prose

    # 7 ── Functional Safety Concept
    _step("Functional Safety Concept (Clause 8.7)")
    sections["functional_safety_concept"] = gen_functional_safety_concept(
        product_name, product_description, domain, goals, asil_data)

    # 8 ── Safe States + Sign-Off
    _step("Safe States, FTTI and Sign-Off")
    sections["safe_states_signoff"] = gen_safe_states_and_signoff(
        product_name, domain, goals, asil_data)

    print(f"\n✅ HARA complete. Building .docx ...")
    return _build_docx(product_name, company, sections)