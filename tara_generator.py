"""
tara_generator.py  —  Rane Assist TARA + Concept Phase Generator
=================================================================
Full ISO/SAE 21434 chained pipeline:

  9.3  Item Definition
    ↓
  15.3 Asset Identification          → asset_json
    ↓
  15.4 Threat Scenario Identification → threat_json  (uses asset_json)
    ↓
  15.5 Impact Rating                 → impact_json   (uses threat_json)
  15.6 Attack Path Analysis          → path_json     (uses threat_json)
    ↓
  15.7 Attack Feasibility Rating     → feasibility_json (uses path_json)
    ↓
  15.8 Risk Value Determination      → risk_json     (impact + feasibility)
    ↓
  15.9 Risk Treatment Decision       → treatment_json
    ↓
  9.4  Cybersecurity Goals           → goals_json    (from treatment)
    ↓
  9.5  Cybersecurity Concept         (from goals)
    ↓
  Appendix A – Residual Risk + Sign-off

Design principles:
  - Every section: one LLM call for prose/tables + one small extraction call for JSON
  - JSON is injected as structured context into every downstream section
  - All ISO 21434 metric rubrics (SFOP impact, feasibility scoring) are embedded in prompts
  - facts.json + RAG chunks always present as grounding context
  - python-docx renders the final multi-page Word document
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
from docx.shared import Cm, Pt, RGBColor, Inches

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
# ISO 21434 METRIC RUBRICS  (embedded verbatim in prompts so LLM uses
# the standard's own numbers, not guesses)
# ─────────────────────────────────────────────────────────────────────────────

SFOP_RUBRIC = """
IMPACT RATING — SFOP METHOD (ISO/SAE 21434 Clause 15.5)
--------------------------------------------------------
Rate each threat scenario across FOUR impact categories.
For each category use ONLY these values: Severe | Major | Moderate | Negligible

SAFETY impact definitions:
  Severe     – life-threatening injuries or fatalities possible
  Major      – serious injuries likely
  Moderate   – light injuries possible
  Negligible – no physical harm

FINANCIAL impact definitions:
  Severe     – >€10M loss or regulatory fines, OEM recall
  Major      – €1M–€10M, significant warranty cost
  Moderate   – €100K–€1M, localized repair costs
  Negligible – <€100K, negligible business impact

OPERATIONAL impact definitions:
  Severe     – complete loss of vehicle function / production line halt
  Major      – significant degradation of primary function
  Moderate   – degraded secondary function, workaround available
  Negligible – minor inconvenience, no functional loss

PRIVACY impact definitions:
  Severe     – mass personal data exposure, GDPR violation risk
  Major      – personal data of identifiable individuals exposed
  Moderate   – pseudonymous or indirect personal data exposed
  Negligible – no personal data involved

OVERALL IMPACT = highest rating across all four categories.
"""

FEASIBILITY_RUBRIC = """
ATTACK FEASIBILITY RATING (ISO/SAE 21434 Clause 15.7 / Common Criteria)
------------------------------------------------------------------------
Score each factor, sum the scores, map to feasibility rating.

Factor 1 – ELAPSED TIME (time needed to mount attack)
  > 6 months  = 0 pts
  ≤ 6 months  = 1 pt
  ≤ 1 month   = 2 pts
  ≤ 1 week    = 3 pts
  ≤ 1 day     = 4 pts

Factor 2 – SPECIALIST EXPERTISE
  Layman (no knowledge required)     = 0 pts
  Proficient (IT/automotive novice)  = 3 pts
  Expert (automotive cybersecurity)  = 6 pts
  Multiple domain experts required   = 9 pts

Factor 3 – KNOWLEDGE OF ITEM UNDER ATTACK
  Public (manuals, public databases) = 0 pts
  Restricted (supplier NDA level)    = 3 pts
  Confidential (internal design docs)= 7 pts
  Strictly confidential (source code)= 11 pts

Factor 4 – WINDOW OF OPPORTUNITY
  Unlimited / easy access            = 0 pts
  Easy (minimal user interaction)    = 1 pt
  Moderate (requires physical access)= 4 pts
  Difficult (narrow time window)     = 10 pts

Factor 5 – EQUIPMENT
  Standard (laptop, OBD dongle)      = 0 pts
  Specialised (protocol analysers)   = 4 pts
  Bespoke (custom hardware)          = 7 pts
  Multiple bespoke tools             = 9 pts

TOTAL SCORE → FEASIBILITY RATING:
  0  – 13 pts  = High      (attack is easy)
  14 – 19 pts  = Medium    (moderate effort)
  20 – 24 pts  = Low       (significant effort)
  25+ pts      = Very Low  (highly difficult)
"""

RISK_MATRIX_RUBRIC = """
RISK VALUE DETERMINATION (ISO/SAE 21434 Clause 15.8)
-----------------------------------------------------
Risk Level = f(Impact, Feasibility) using this matrix:

             | High Feas. | Medium Feas. | Low Feas. | Very Low Feas.
-------------|------------|--------------|-----------|---------------
Severe Impact|  Critical  |   Critical   |   High    |    Medium
Major Impact |  Critical  |    High      |   High    |    Low
Moderate Imp.|   High     |    Medium    |   Low     |    Low
Negligible   |   Medium   |    Low       |   Low     |    Low

Risk Levels: Critical > High > Medium > Low
"""

CAL_RUBRIC = """
CYBERSECURITY ASSURANCE LEVEL (CAL) — ISO/SAE 21434 Clause 15
--------------------------------------------------------------
CAL is assigned to each cybersecurity goal based on risk level:
  CAL 4 → Critical risk  (most rigorous assurance required)
  CAL 3 → High risk
  CAL 2 → Medium risk
  CAL 1 → Low risk       (lightest assurance)
CAL drives the rigor of cybersecurity activities in product development.
"""

# ─────────────────────────────────────────────────────────────────────────────
# RAG + FACTS HELPERS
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
        f"\n--- VERIFIED ISO/SAE 21434 CLAUSE FACTS ---\n"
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
    """Return RAG chunks + facts as a single context string."""
    vs   = _get_vs(domain)
    docs = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": 20}
    ).invoke(query)
    chunks  = "\n\n".join(d.page_content for d in docs)
    facts   = _load_facts(domain)
    if len(chunks.strip()) < 200:
        return facts
    return chunks + "\n" + facts


# ─────────────────────────────────────────────────────────────────────────────
# LLM HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _llm() -> OllamaLLM:
    return OllamaLLM(model="llama3.2:3b", temperature=0)


def _generate(prompt_template: str, variables: dict, min_length: int = 100) -> str:
    """
    Run one LLM call with a prompt template and variables.
    Retries once if the output is suspiciously short (empty section guard).
    """
    prompt = PromptTemplate.from_template(prompt_template)
    chain  = prompt | _llm() | StrOutputParser()
    result = chain.invoke(variables)
    # Retry once if output is too short — model may have stalled
    if len(result.strip()) < min_length:
        print("    ⚠️  Output too short, retrying...")
        result = chain.invoke(variables)
    return result


def _extract_json(raw_text: str, extraction_prompt: str) -> dict | list:
    """
    Ask the LLM to extract structured JSON from a previously generated section.
    Calls LLM directly (no PromptTemplate) to avoid { } being parsed as variables.
    Returns parsed JSON or empty dict/list on failure.
    """
    full_prompt = (
        "Extract structured data from the text below and return ONLY valid JSON.\n"
        "No explanation, no markdown fences, no preamble — raw JSON only.\n\n"
        + extraction_prompt
        + "\n\nTEXT TO EXTRACT FROM:\n"
        + raw_text[:4000]
        + "\n\nJSON:"
    )
    # Bypass PromptTemplate entirely — prevents { } in JSON schema being misread as variables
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
    """
    Ensure all items have properly formatted IDs like A-01, T-01, AP-01 etc.
    If the model returned bare integers (1, 2, 3) or missing IDs, rewrite them.
    Also normalises any cross-reference fields (asset_id, threat_id, ap_id).
    """
    # Build a mapping from old id → new id
    id_map = {}
    for i, item in enumerate(items):
        old_id = str(item.get(id_field, "")).strip()
        new_id = f"{prefix}-{str(i+1).zfill(2)}"
        # Only remap if old ID doesn't already look correct (e.g. "A-01")
        if not re.match(rf"^{re.escape(prefix)}-\d+$", old_id):
            id_map[old_id] = new_id
        item[id_field] = id_map.get(old_id, old_id) if old_id in id_map else (
            old_id if re.match(rf"^{re.escape(prefix)}-\d+$", old_id) else new_id
        )

    # Fix cross-reference fields using the same map
    cross_fields = ["asset_id", "threat_id", "ap_id"]
    for item in items:
        for field in cross_fields:
            if field in item:
                old = str(item[field]).strip()
                if old in id_map:
                    item[field] = id_map[old]
    return items


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE SECTION GENERATORS
# Each returns (prose: str, structured_data: dict|list)
# ─────────────────────────────────────────────────────────────────────────────

def gen_item_definition(product_name: str, product_description: str,
                        domain: str) -> tuple[str, dict]:
    ctx = _rag(domain, f"item definition scope boundary interfaces {product_name}", k=6)

    prose = _generate("""
You are a cybersecurity engineer writing a formal TARA per ISO/SAE 21434:2021.

PRODUCT: {product_name}
DESCRIPTION: {product_description}

Write SECTION 1 — ITEM DEFINITION (Clause 9.3) in professional technical report style.

Structure your response with these numbered sub-sections:

1.1 Purpose and Scope of this TARA
    - What this document covers and its objectives
    - Standards applied: ISO/SAE 21434:2021, UNECE R155:2021

1.2 Item Description
    - Primary functions of the item
    - Operating environment (vehicle type, speed range, use conditions)
    - Safety classification

1.3 System Boundary and Interfaces
    Write a full interface table with columns:
    | Interface ID | Interface Name | Protocol/Technology | Direction | Trust Level | External Party |
    List EVERY interface including: CAN, LIN, Ethernet, OTA, USB, Bluetooth, diagnostic port, V2X, cloud backend, etc.

1.4 Assets Overview (high-level, detailed asset register follows in Section 2)
    - Key data assets
    - Key functional assets
    - Key hardware assets

1.5 Assumptions and Exclusions
    - List all assumptions made
    - List what is explicitly out of scope

1.6 Related Documents
    - Reference standards (ISO 21434, UNECE R155, ENISA)

Citation rules:
- Cite Clause 9.3 for item definition [Source: ISO/SAE 21434:2021, Clause 9.3]
- Do NOT invent clause sub-numbers
- If context has relevant text, quote it briefly

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "context": ctx
    })

    data = _extract_json(prose, """
Extract a JSON object with:
{
  "interfaces": [
    {"id": "IF-01", "name": "...", "protocol": "...", "direction": "in/out/bidirectional", "trust_level": "trusted/untrusted/semi-trusted"}
  ],
  "functions": ["function1", "function2"],
  "environment": "brief description of operating environment",
  "assumptions": ["assumption1", "assumption2"]
}
""")
    return prose, data


def gen_asset_register(product_name: str, product_description: str,
                       domain: str, item_data: dict) -> tuple[str, list]:
    ctx = _rag(domain, f"asset identification cybersecurity properties confidentiality integrity availability {product_name}", k=8)
    interfaces_json = json.dumps(item_data.get("interfaces", []), indent=2)

    prose = _generate("""
You are a cybersecurity engineer writing Section 2 of a TARA per ISO/SAE 21434:2021 Clause 15.3.

PRODUCT: {product_name}
DESCRIPTION: {product_description}
KNOWN INTERFACES: {interfaces}

Write SECTION 2 — ASSET REGISTER (Clause 15.3) covering all assets of this item.

2.1 Asset Identification Methodology
    Explain the method used per Clause 15.3. Assets are identified from item functions,
    data flows, and interfaces. Cybersecurity properties assessed: C (Confidentiality),
    I (Integrity), A (Availability), Au (Authenticity).

2.2 Asset Register Table
    Produce a comprehensive table with these EXACT columns:
    | Asset ID | Asset Name | Asset Type | Description | C | I | A | Au | Damage Scenario if Compromised | Impact Area |

    Asset types: Data Asset | Functional Asset | Hardware Asset | Communication Channel

    Include ALL of the following categories:
    - CAN bus messages and signals
    - Firmware and software assets  
    - Cryptographic keys and certificates
    - Diagnostic data and interfaces
    - OTA update mechanism
    - Sensor data (torque, speed, angle)
    - ECU configuration parameters
    - Authentication credentials
    - Communication channels (each protocol separately)
    - User/operator data

    Mark each C/I/A/Au as: HIGH / MEDIUM / LOW / N/A

    Produce MINIMUM 18 assets.

2.3 Asset Priority Summary
    Identify the top 5 most critical assets and justify why.

Citation: [Source: ISO/SAE 21434:2021, Clause 15.3]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "interfaces": interfaces_json,
        "context": ctx
    })

    assets = _extract_json(prose, """
Extract a JSON array of assets:
[
  {
    "id": "A-01",
    "name": "Asset name",
    "type": "Data Asset|Functional Asset|Hardware Asset|Communication Channel",
    "C": "HIGH|MEDIUM|LOW|N/A",
    "I": "HIGH|MEDIUM|LOW|N/A",
    "A": "HIGH|MEDIUM|LOW|N/A",
    "Au": "HIGH|MEDIUM|LOW|N/A",
    "damage_scenario": "What happens if this asset is compromised"
  }
]
Extract ALL assets from the table. Return only the JSON array.
""")
    if not isinstance(assets, list):
        assets = []
    assets = _normalize_ids(assets, "A")
    return prose, assets


def gen_threat_catalog(product_name: str, product_description: str,
                       domain: str, assets: list) -> tuple[str, list]:
    ctx = _rag(domain, f"threat scenario STRIDE ENISA threat taxonomy attack vector {product_name}", k=8)
    assets_summary = json.dumps(
        [{"id": a.get("id"), "name": a.get("name"), "type": a.get("type"),
          "damage": a.get("damage_scenario")} for a in assets[:20]],
        indent=2
    )

    prose = _generate("""
You are a cybersecurity engineer writing Section 3 of a TARA per ISO/SAE 21434:2021 Clause 15.4.

PRODUCT: {product_name}
DESCRIPTION: {product_description}

ASSET REGISTER (from Section 2):
{assets}

Write SECTION 3 — THREAT CATALOG (Clause 15.4).

3.1 Threat Identification Methodology
    Explain STRIDE methodology combined with ENISA automotive threat taxonomy.
    STRIDE: Spoofing | Tampering | Repudiation | Information Disclosure | Denial of Service | Elevation of Privilege
    ENISA categories: Nefarious activity/abuse | Eavesdropping/Interception/Hijacking |
    Physical attacks | Identity fraud | Malicious code | Misuse of authorisation |
    Unintentional damage | Disasters/Outages

3.2 Threat Actor Profiles
    For each threat actor, describe motivation, capability, and access:
    | Actor ID | Actor Type | Motivation | Technical Capability | Physical Access |
    Include: Remote Attacker | Insider Threat | Supply Chain Attacker | Opportunistic Attacker

3.3 Threat Scenario Table
    For EVERY asset in the asset register, identify applicable threat scenarios.
    | Threat ID | Asset ID | Asset Name | Threat Scenario | STRIDE Category | ENISA Category | Attack Vector | Threat Actor | Prerequisite |

    Attack vectors: Remote (no physical access) | Local Network | Physical | Supply Chain

    Produce MINIMUM 20 threat scenarios. Cover ALL high-C, high-I, high-A assets.

3.4 Threat Prioritisation
    Identify the 5 most dangerous threat scenarios and explain why.

Citation: [Source: ISO/SAE 21434:2021, Clause 15.4]
ENISA reference: [Source: ENISA Good Practices for Security of Smart Cars, Section 3.2]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "assets": assets_summary,
        "context": ctx
    })

    threats = _extract_json(prose, """
Extract a JSON array of threat scenarios:
[
  {
    "id": "T-01",
    "asset_id": "A-01",
    "asset_name": "...",
    "scenario": "Brief threat scenario description",
    "stride": "Spoofing|Tampering|Repudiation|Information Disclosure|Denial of Service|Elevation of Privilege",
    "enisa": "ENISA category",
    "vector": "Remote|Local Network|Physical|Supply Chain",
    "actor": "Threat actor type"
  }
]
Return only the JSON array.
""")
    if not isinstance(threats, list):
        threats = []
    threats = _normalize_ids(threats, "T")
    return prose, threats


def gen_impact_rating(product_name: str, product_description: str,
                      domain: str, threats: list) -> tuple[str, list]:
    ctx = _rag(domain, f"impact rating safety financial operational privacy damage scenario {product_name}", k=6)
    threats_summary = json.dumps(
        [{"id": t.get("id"), "scenario": t.get("scenario"),
          "asset": t.get("asset_name"), "vector": t.get("vector")} for t in threats[:25]],
        indent=2
    )

    prose = _generate("""
You are a cybersecurity engineer writing Section 4 of a TARA per ISO/SAE 21434:2021 Clause 15.5.

PRODUCT: {product_name}

THREAT SCENARIOS (from Section 3):
{threats}

{sfop_rubric}

Write SECTION 4 — IMPACT RATING (Clause 15.5).

4.1 Impact Rating Methodology
    Explain the SFOP method. Each threat scenario is rated across Safety, Financial,
    Operational, and Privacy. Overall impact = highest rating across all four.

4.2 Impact Rating Table
    Rate EVERY threat scenario from Section 3.
    | Threat ID | Threat Scenario (brief) | Safety | Financial | Operational | Privacy | Overall Impact | Justification |

    Use ONLY: Severe | Major | Moderate | Negligible
    Justification must reference the specific damage scenario.

4.3 Impact Distribution Summary
    Count of: Severe / Major / Moderate / Negligible overall ratings.
    Identify which threat scenarios carry Severe safety impact (these drive safety goals in Clause 9.4).

Citation: [Source: ISO/SAE 21434:2021, Clause 15.5]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "threats": threats_summary,
        "sfop_rubric": SFOP_RUBRIC,
        "context": ctx
    })

    impact_data = _extract_json(prose, """
Extract a JSON array:
[
  {
    "threat_id": "T-01",
    "safety": "Severe|Major|Moderate|Negligible",
    "financial": "Severe|Major|Moderate|Negligible",
    "operational": "Severe|Major|Moderate|Negligible",
    "privacy": "Severe|Major|Moderate|Negligible",
    "overall": "Severe|Major|Moderate|Negligible"
  }
]
Return only the JSON array.
""")
    if not isinstance(impact_data, list):
        impact_data = []
    return prose, impact_data


def gen_attack_paths(product_name: str, product_description: str,
                     domain: str, threats: list, item_data: dict) -> tuple[str, list]:
    ctx = _rag(domain, f"attack path analysis attack tree entry point vulnerability {product_name}", k=8)
    # Focus on top threats by coverage
    threat_sample = json.dumps(
        [{"id": t.get("id"), "scenario": t.get("scenario"),
          "vector": t.get("vector"), "stride": t.get("stride")} for t in threats[:20]],
        indent=2
    )

    prose = _generate("""
You are a cybersecurity engineer writing Section 5 of a TARA per ISO/SAE 21434:2021 Clause 15.6.

PRODUCT: {product_name}
DESCRIPTION: {product_description}

THREAT SCENARIOS:
{threats}

Write SECTION 5 — ATTACK PATH ANALYSIS (Clause 15.6).

5.1 Attack Path Analysis Methodology
    Explain attack tree / attack path decomposition per Clause 15.6.
    An attack path is the sequence of steps an attacker must complete
    to realise a threat scenario.

5.2 Attack Path Table
    For each threat scenario, define the attack path.
    | AP ID | Threat ID | Entry Point | Step 1 | Step 2 | Step 3 | Step 4 | Attack Vector | Existing Controls |

    Entry points: OBD-II Port | CAN Bus | OTA Update Channel | Telematics Unit |
    Bluetooth Interface | USB Port | V2X Interface | Supply Chain | Physical ECU Access

    Define SPECIFIC step-by-step attack sequences. Be technical and precise.
    Example for remote OTA attack:
    Step 1: Intercept OTA communication channel
    Step 2: Bypass signature verification (if absent)
    Step 3: Inject malicious firmware package
    Step 4: Execute arbitrary code on ECU

5.3 Detailed Attack Tree Narratives
    For the TOP 5 highest-risk attack paths, write a full narrative:
    - Attacker goal, initial access, lateral movement, impact realisation
    - What existing controls (if any) are present
    - What vulnerabilities are exploited

5.4 Attack Surface Summary
    List all identified entry points and the number of attack paths through each.

Citation: [Source: ISO/SAE 21434:2021, Clause 15.6]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "threats": threat_sample,
        "context": ctx
    })

    paths = _extract_json(prose, """
Extract a JSON array of attack paths:
[
  {
    "id": "AP-01",
    "threat_id": "T-01",
    "entry_point": "...",
    "steps": ["Step 1: ...", "Step 2: ...", "Step 3: ..."],
    "vector": "Remote|Local Network|Physical|Supply Chain",
    "existing_controls": "None|Description of existing control"
  }
]
Return only the JSON array.
""")
    if not isinstance(paths, list):
        paths = []
    paths = _normalize_ids(paths, "AP")
    return prose, paths


def gen_feasibility(product_name: str, product_description: str,
                    domain: str, paths: list) -> tuple[str, list]:
    ctx = _rag(domain, f"attack feasibility elapsed time expertise knowledge equipment {product_name}", k=6)
    paths_summary = json.dumps(
        [{"id": p.get("id"), "threat_id": p.get("threat_id"),
          "entry_point": p.get("entry_point"), "vector": p.get("vector"),
          "steps": p.get("steps", [])[:3],
          "existing_controls": p.get("existing_controls")} for p in paths[:20]],
        indent=2
    )

    prose = _generate("""
You are a cybersecurity engineer writing Section 6 of a TARA per ISO/SAE 21434:2021 Clause 15.7.

PRODUCT: {product_name}

ATTACK PATHS (from Section 5):
{paths}

{feasibility_rubric}

Write SECTION 6 — ATTACK FEASIBILITY RATING (Clause 15.7).

6.1 Feasibility Rating Methodology
    Explain the five-factor scoring method. Reference Common Criteria (ISO 15408)
    as the basis for ISO 21434 feasibility assessment.

6.2 Factor Definitions and Scoring Scale
    Reproduce the scoring table from the rubric above clearly.

6.3 Feasibility Rating Table
    Score EVERY attack path across all five factors. Show the arithmetic.
    | AP ID | Threat ID | Elapsed Time (score) | Expertise (score) | Knowledge (score) | Opportunity (score) | Equipment (score) | TOTAL | Feasibility Rating |

    Show the actual numeric score in parentheses for each factor.
    Example: "≤ 1 week (3)" for Elapsed Time.

    Calculate the TOTAL as the sum of all five scores.
    Map total to: High (0-13) | Medium (14-19) | Low (20-24) | Very Low (25+)

6.4 Feasibility Distribution Summary
    Count of: High / Medium / Low / Very Low ratings.
    Note which attack paths are most feasible (highest risk to address).

Citation: [Source: ISO/SAE 21434:2021, Clause 15.7]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "paths": paths_summary,
        "feasibility_rubric": FEASIBILITY_RUBRIC,
        "context": ctx
    })

    feas_data = _extract_json(prose, """
Extract a JSON array:
[
  {
    "ap_id": "AP-01",
    "threat_id": "T-01",
    "elapsed_time_score": 3,
    "expertise_score": 6,
    "knowledge_score": 7,
    "opportunity_score": 4,
    "equipment_score": 4,
    "total_score": 24,
    "rating": "High|Medium|Low|Very Low"
  }
]
Return only the JSON array.
""")
    if not isinstance(feas_data, list):
        feas_data = []
    feas_data = _normalize_ids(feas_data, "AP", id_field="ap_id")
    return prose, feas_data


def gen_risk_matrix(product_name: str, domain: str,
                    threats: list, impact_data: list,
                    feas_data: list, paths: list) -> tuple[str, list]:
    ctx = _rag(domain, f"risk value determination risk level risk matrix {product_name}", k=6)

    # ── Build combined table with positional fallback for ID mismatches ──
    # If IDs don't match (model used different formats), fall back to position
    impact_map  = {d.get("threat_id"): d for d in impact_data}
    feas_map    = {f.get("ap_id"): f for f in feas_data}

    combined = []
    for i, path in enumerate(paths[:25]):
        ap_id     = path.get("id", f"AP-{str(i+1).zfill(2)}")
        threat_id = path.get("threat_id", f"T-{str(i+1).zfill(2)}")

        # Primary lookup by ID
        imp  = impact_map.get(threat_id, {})
        feas = feas_map.get(ap_id, {})

        # Positional fallback — if lookup missed, use same index position
        if not imp and i < len(impact_data):
            imp = impact_data[i]
        if not feas and i < len(feas_data):
            feas = feas_data[i]

        combined.append({
            "ap_id":       ap_id,
            "threat_id":   threat_id,
            "scenario":    next((t.get("scenario") for t in threats
                                 if t.get("id") == threat_id), f"Threat scenario {i+1}"),
            "impact":      imp.get("overall", "Major"),       # default Major not Unknown
            "feasibility": feas.get("rating", "Medium"),      # default Medium not Unknown
        })

    prose = _generate("""
You are a cybersecurity engineer writing Section 7 of a TARA per ISO/SAE 21434:2021 Clause 15.8.

PRODUCT: {product_name}

COMBINED IMPACT + FEASIBILITY DATA:
{combined}

{risk_matrix_rubric}

Write SECTION 7 — RISK VALUE DETERMINATION (Clause 15.8).

7.1 Risk Determination Methodology
    Explain how Risk Level = f(Impact, Feasibility) using the ISO 21434 matrix above.

7.2 Risk Matrix Table
    For EVERY attack path, determine the risk level using the matrix above.
    | Risk ID | AP ID | Threat ID | Threat Scenario (brief) | Overall Impact | Feasibility | Risk Level |

    Assign Risk ID as R-01, R-02, etc.
    Apply the matrix strictly — do not deviate from it.

7.3 Risk Heat Map Summary
    Present a 4×4 heat map in text form showing count of risks per cell:

              | High Feas | Medium Feas | Low Feas | Very Low Feas
    ----------|-----------|-------------|----------|---------------
    Severe    |    [n]    |     [n]     |   [n]    |      [n]
    Major     |    [n]    |     [n]     |   [n]    |      [n]
    Moderate  |    [n]    |     [n]     |   [n]    |      [n]
    Negligible|    [n]    |     [n]     |   [n]    |      [n]

7.4 Critical and High Risk Summary
    List all Critical and High risks with their threat scenarios.
    These drive the risk treatment decisions in Section 8.

Citation: [Source: ISO/SAE 21434:2021, Clause 15.8]

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "combined": json.dumps(combined, indent=2),
        "risk_matrix_rubric": RISK_MATRIX_RUBRIC,
        "context": ctx
    })

    risks = _extract_json(prose, """
Extract a JSON array:
[
  {
    "id": "R-01",
    "ap_id": "AP-01",
    "threat_id": "T-01",
    "scenario": "Brief scenario",
    "impact": "Severe|Major|Moderate|Negligible",
    "feasibility": "High|Medium|Low|Very Low",
    "risk_level": "Critical|High|Medium|Low"
  }
]
Return only the JSON array.
""")
    if not isinstance(risks, list):
        risks = []
    risks = _normalize_ids(risks, "R")
    return prose, risks


def gen_risk_treatment(product_name: str, domain: str, risks: list) -> tuple[str, list]:
    ctx = _rag(domain, f"risk treatment avoid reduce transfer accept cybersecurity requirements {product_name}", k=6)
    risks_summary = json.dumps(
        [{"id": r.get("id"), "scenario": r.get("scenario"),
          "risk_level": r.get("risk_level")} for r in risks],
        indent=2
    )

    prose = _generate("""
You are a cybersecurity engineer writing Section 8 of a TARA per ISO/SAE 21434:2021 Clause 15.9.

PRODUCT: {product_name}

RISK REGISTER (from Section 7):
{risks}

Write SECTION 8 — RISK TREATMENT DECISIONS (Clause 15.9).

8.1 Treatment Options per Clause 15.9
    Avoid   — eliminate the risk by removing the feature/interface
    Reduce  — implement cybersecurity controls to lower risk level
    Transfer— shift risk to another party (e.g. OEM, supplier, insurance)
    Accept  — document acceptance with rationale (only for Low risks)

    Rules:
    - Critical risks MUST be Avoid or Reduce
    - High risks MUST be Reduce or Transfer
    - Medium risks: Reduce or Accept with justification
    - Low risks: Accept with rationale

8.2 Risk Treatment Decision Table
    | Risk ID | Risk Level | Threat Scenario (brief) | Treatment Decision | Rationale | Responsible Party | Target Completion | Linked Cybersecurity Goal ID |

    Assign a Cybersecurity Goal ID (CSG-01, CSG-02...) to every Reduce/Avoid decision.
    Multiple risks can share a goal if addressed by the same control.
    Responsible parties: [Product_Name] Development Team | System Architect | Supplier | OEM

8.3 Cybersecurity Goal Preview
    List the unique Cybersecurity Goals identified (CSG-01...) with one-line descriptions.
    These are formally defined in Section 9 (Clause 9.4).

8.4 Accepted Risks Register
    List all accepted risks with formal acceptance rationale.

Citation: [Source: ISO/SAE 21434:2021, Clause 15.9]
Citation: [Source: UN Regulation No. 155, Clause 7.3.4] for proportionate mitigations.

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "risks": risks_summary,
        "context": ctx
    })

    treatment_data = _extract_json(prose, """
Extract a JSON array:
[
  {
    "risk_id": "R-01",
    "risk_level": "Critical|High|Medium|Low",
    "decision": "Avoid|Reduce|Transfer|Accept",
    "goal_id": "CSG-01 or null if Accept/Transfer",
    "rationale": "Brief rationale"
  }
]
Return only the JSON array.
""")
    if not isinstance(treatment_data, list):
        treatment_data = []
    return prose, treatment_data


def gen_security_controls(product_name: str, domain: str,
                          risks: list, treatment_data: list) -> tuple[str, list]:
    ctx = _rag(domain, f"cybersecurity controls requirements secure boot cryptography authentication {product_name}", k=8)

    # Build a view of reduce/avoid decisions only
    reduce_risks = [
        {"risk_id": t.get("risk_id"), "goal_id": t.get("goal_id"),
         "scenario": next((r.get("scenario") for r in risks if r.get("id") == t.get("risk_id")), "")}
        for t in treatment_data
        if t.get("decision") in ("Reduce", "Avoid")
    ]

    prose = _generate("""
You are a cybersecurity engineer writing Section 9 of a TARA per ISO/SAE 21434:2021 Clause 10.

PRODUCT: {product_name}

RISKS REQUIRING CONTROLS (Reduce/Avoid decisions):
{reduce_risks}

Write SECTION 9 — CYBERSECURITY CONTROLS AND REQUIREMENTS.

9.1 Control Selection Methodology
    Controls are derived from risk treatment decisions. Each control must:
    - Address at least one identified risk
    - Be traceable to a Cybersecurity Goal (CSG-xx)
    - Be stated as a verifiable requirement (SHALL statement)

9.2 Security Controls Table
    | Control ID | Goal ID | Risk ID(s) | Control Name | Control Type | Description | Standard Reference | Verification Method |

    Control Types: Preventive | Detective | Corrective | Deterrent
    Verification: Design Review | Testing | Code Review | Penetration Test | Audit

    Cover ALL these control categories:
    - Cryptographic controls (key management, encryption, signatures)
    - Secure boot and firmware integrity verification
    - Access control and authentication mechanisms
    - Network segmentation and firewall rules
    - Secure OTA update mechanism
    - Intrusion Detection System (IDS)
    - Logging, monitoring and audit trails
    - Secure diagnostic access control
    - Supply chain security requirements
    - Incident response capability

9.3 Cybersecurity Requirements (CSR) Derived from Controls
    For each control, state the formal cybersecurity requirement:
    | CSR ID | Control ID | Requirement Statement (SHALL...) | Rationale | Allocated To (HW/SW/System) |

    Example: "CSR-001: The ECU firmware update mechanism SHALL verify the
    cryptographic signature of each firmware image before installation."

Citation: [Source: ISO/SAE 21434:2021, Clause 10] — use ONCE for product development
Citation: [Source: UN Regulation No. 155, Annex 5] for control-threat mapping

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "reduce_risks": json.dumps(reduce_risks, indent=2),
        "context": ctx
    })

    controls = _extract_json(prose, """
Extract a JSON array of controls:
[
  {
    "id": "CTL-01",
    "goal_id": "CSG-01",
    "name": "Control name",
    "type": "Preventive|Detective|Corrective|Deterrent",
    "description": "Brief description"
  }
]
Return only the JSON array.
""")
    if not isinstance(controls, list):
        controls = []
    return prose, controls


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT PHASE — Clauses 9.4 and 9.5
# ─────────────────────────────────────────────────────────────────────────────

def gen_cybersecurity_goals(product_name: str, product_description: str,
                             domain: str, risks: list,
                             treatment_data: list) -> tuple[str, list]:
    ctx = _rag(domain, f"cybersecurity goals CAL assurance level concept phase {product_name}", k=6)

    # Build goal input: unique CSG IDs from treatment decisions
    goal_inputs = {}
    for t in treatment_data:
        gid = t.get("goal_id")
        if gid and t.get("decision") in ("Reduce", "Avoid"):
            if gid not in goal_inputs:
                risk = next((r for r in risks if r.get("id") == t.get("risk_id")), {})
                goal_inputs[gid] = {
                    "goal_id":    gid,
                    "risk_id":    t.get("risk_id"),
                    "risk_level": risk.get("risk_level", ""),
                    "scenario":   risk.get("scenario", ""),
                    "impact":     risk.get("impact", ""),
                }

    prose = _generate("""
You are a cybersecurity engineer writing the Concept Phase output per ISO/SAE 21434:2021 Clause 9.4.

PRODUCT: {product_name}
DESCRIPTION: {product_description}

RISK TREATMENT OUTPUTS (Cybersecurity Goals to be formally defined):
{goal_inputs}

{cal_rubric}

Write SECTION 10 — CYBERSECURITY GOALS (Clause 9.4).

10.1 Cybersecurity Goal Derivation Methodology
    Explain how goals are derived from TARA risk treatment decisions (Clause 15.9 → 9.4).
    Each goal addresses one or more Critical/High risks.

10.2 Cybersecurity Goals Table
    | Goal ID | Cybersecurity Goal Statement | Linked Risk IDs | Risk Level | CAL | Rationale | Verification Method |

    Goal statements MUST be:
    - Expressed at system level (not implementation level)
    - Negative goal form: "[Product] shall NOT allow unauthorized [action] of [asset]"
    - Or positive form: "[Product] shall ensure [property] of [asset] against [threat]"

    Assign CAL based on risk level:
    CAL 4 → Critical | CAL 3 → High | CAL 2 → Medium | CAL 1 → Low

    Define ONE goal per unique CSG ID. Be specific — reference the actual asset and threat.

10.3 Goal Coverage Matrix
    Show which risks are addressed by which goals:
    | Risk ID | Risk Level | Addressed by Goal ID |

10.4 Unaddressed Risks (Accepted)
    List risks with Accept decision and their formal acceptance rationale.

Citation: [Source: ISO/SAE 21434:2021, Clause 9.4] for cybersecurity goals
Citation: [Source: ISO/SAE 21434:2021, Clause 9.5] preview — concept follows in Section 11

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "goal_inputs": json.dumps(list(goal_inputs.values()), indent=2),
        "cal_rubric": CAL_RUBRIC,
        "context": ctx
    })

    goals = _extract_json(prose, """
Extract a JSON array of cybersecurity goals:
[
  {
    "id": "CSG-01",
    "statement": "Full goal statement",
    "risk_ids": ["R-01", "R-03"],
    "cal": "CAL 4|CAL 3|CAL 2|CAL 1",
    "risk_level": "Critical|High|Medium|Low"
  }
]
Return only the JSON array.
""")
    if not isinstance(goals, list):
        goals = []
    return prose, goals


def gen_cybersecurity_concept(product_name: str, product_description: str,
                               domain: str, goals: list,
                               controls: list) -> str:
    ctx = _rag(domain, f"cybersecurity concept functional requirements allocation architecture {product_name}", k=6)
    goals_summary   = json.dumps(
        [{"id": g.get("id"), "statement": g.get("statement"), "cal": g.get("cal")} for g in goals],
        indent=2
    )
    controls_summary = json.dumps(
        [{"id": c.get("id"), "goal_id": c.get("goal_id"),
          "name": c.get("name"), "type": c.get("type")} for c in controls[:15]],
        indent=2
    )

    return _generate("""
You are a cybersecurity engineer writing the Cybersecurity Concept per ISO/SAE 21434:2021 Clause 9.5.

PRODUCT: {product_name}
DESCRIPTION: {product_description}

CYBERSECURITY GOALS (from Section 10 / Clause 9.4):
{goals}

SECURITY CONTROLS (from Section 9):
{controls}

Write SECTION 11 — CYBERSECURITY CONCEPT (Clause 9.5).

11.1 Concept Derivation Methodology
    Explain how functional cybersecurity requirements (FCR) are derived
    from cybersecurity goals and allocated to system elements.

11.2 Functional Cybersecurity Requirements
    For each cybersecurity goal, derive functional requirements:
    | FCR ID | Goal ID | CAL | Functional Requirement (SHALL statement) | Allocated System Element | Rationale |

    System elements: ECU Hardware | ECU Firmware | Communication Stack |
    Telematics Module | OTA Client | Diagnostic Interface | Key Management Module

    Each FCR must be:
    - Measurable and testable
    - Allocated to a specific system element
    - Traceable to a cybersecurity goal

11.3 Cybersecurity Architecture Overview
    Describe the conceptual security architecture:
    - Trust zones and boundaries
    - Key security mechanisms at each zone boundary
    - Inter-ECU communication security model

11.4 Goal–Requirement–Control Traceability Matrix
    | Goal ID | CAL | FCR ID(s) | Control ID(s) | Verification Method |

11.5 Concept Phase Completion Checklist (per ISO 21434 Work Products)
    For each work product required by Clause 9, state: Complete / Partial / Pending
    | Work Product | Clause | Status | Location in this document |
    Include: WP-09-01 (item definition), WP-15-01 through WP-15-07 (TARA WPs), WP-09-02 (cybersecurity goals), WP-09-03 (cybersecurity concept)

Citation: [Source: ISO/SAE 21434:2021, Clause 9.5] for cybersecurity concept
Citation: [Source: UN Regulation No. 155, Clause 7.2.2.2] for CSMS compliance

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "product_description": product_description,
        "goals": goals_summary,
        "controls": controls_summary,
        "context": ctx
    })


def gen_residual_risk(product_name: str, domain: str,
                      risks: list, treatment_data: list,
                      controls: list, goals: list) -> str:
    ctx = _rag(domain, f"residual risk sign-off cybersecurity validation review {product_name}", k=4)

    risk_summary = json.dumps(
        [{"id": r.get("id"), "risk_level": r.get("risk_level"),
          "scenario": r.get("scenario")} for r in risks],
        indent=2
    )

    return _generate("""
You are a cybersecurity engineer writing the final section of a TARA report
per ISO/SAE 21434:2021.

PRODUCT: {product_name}

RISK REGISTER: {risks}
TOTAL CONTROLS DEFINED: {num_controls}
CYBERSECURITY GOALS DEFINED: {num_goals}

Write APPENDIX A — RESIDUAL RISK AND SIGN-OFF.

A.1 Residual Risk Register
    After applying all controls, assess residual risk for each original risk:
    | Risk ID | Original Risk Level | Controls Applied | Residual Risk Level | Accepted | Acceptance Rationale |

    Residual risk should be lower than original. If residual risk remains High or Critical,
    additional controls must be noted as required.

A.2 TARA Summary Statistics
    - Total assets identified: [count]
    - Total threat scenarios: [count]
    - Total attack paths: [count]
    - Risk distribution: Critical [n] | High [n] | Medium [n] | Low [n]
    - Cybersecurity goals defined: [count]
    - Controls specified: [count]
    - Accepted risks: [count]

A.3 Key Findings and Recommendations
    List top 5 findings from this TARA. For each: finding, implication, recommendation.

A.4 Next Steps
    - Actions required before product development phase (Clause 10)
    - Documents to be produced next (Cybersecurity Plan, Security Testing Plan)
    - TARA review schedule

A.5 Document Control
    | Version | Date | Author | Reviewer | Change Description |
    Use placeholder values.

A.6 Sign-Off
    | Role | Name | Signature | Date |
    Roles: TARA Author | Cybersecurity Manager | System Architect | Project Manager | OEM Representative

A.7 References
    List all standards and documents referenced in this TARA.

Citation: [Source: ISO/SAE 21434:2021, Clause 11] for cybersecurity validation
Citation: [Source: UN Regulation No. 155, Clause 7.2.2.2] for CSMS demonstration

STANDARDS CONTEXT:
{context}
""", {
        "product_name": product_name,
        "risks": risk_summary,
        "num_controls": len(controls),
        "num_goals": len(goals),
        "context": ctx
    })


# ─────────────────────────────────────────────────────────────────────────────
# DOCX RENDERER
# ─────────────────────────────────────────────────────────────────────────────

# Colour palette
NAVY   = RGBColor(0x1F, 0x4E, 0x79)
BLUE   = RGBColor(0x2E, 0x75, 0xB6)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
LGREY  = "F2F2F2"
DBLUE  = "1F4E79"
MBLUE  = "2E75B6"
LBLUE  = "D6E4F0"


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
    """Apply global font and heading styles."""
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    for lvl, sz in [(1, 14), (2, 12), (3, 11)]:
        s = doc.styles[f"Heading {lvl}"]
        s.font.name       = "Calibri"
        s.font.size       = Pt(sz)
        s.font.bold       = True
        s.font.color.rgb  = NAVY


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
    r = t.add_run("THREAT ANALYSIS AND RISK ASSESSMENT")
    r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = NAVY

    t2 = doc.add_paragraph()
    t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = t2.add_run("(TARA) REPORT")
    r2.font.size = Pt(22); r2.font.bold = True; r2.font.color.rgb = NAVY

    doc.add_paragraph()

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r3 = sub.add_run(product_name)
    r3.font.size = Pt(18); r3.font.bold = True; r3.font.color.rgb = BLUE

    doc.add_paragraph()

    for line in [
        f"Prepared by: {company}",
        "Applicable Standard: ISO/SAE 21434:2021 · UNECE R155:2021",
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
        "Right-click this area in Microsoft Word → Update Field to generate the Table of Contents."
    )
    note.runs[0].font.italic = True
    note.runs[0].font.size   = Pt(9)

    # TOC field
    p    = doc.add_paragraph()
    run  = p.add_run()
    fc1  = OxmlElement("w:fldChar"); fc1.set(qn("w:fldCharType"), "begin")
    ins  = OxmlElement("w:instrText")
    ins.set(qn("xml:space"), "preserve")
    ins.text = 'TOC \\o "1-3" \\h \\z \\u'
    fc2  = OxmlElement("w:fldChar"); fc2.set(qn("w:fldCharType"), "separate")
    fc3  = OxmlElement("w:fldChar"); fc3.set(qn("w:fldCharType"), "end")
    run._r.append(fc1); run._r.append(ins)
    run._r.append(fc2); run._r.append(fc3)
    doc.add_page_break()


def _render_pipe_table(doc: DocxDocument, raw: str,
                        header_fill: str = DBLUE, stripe_fill: str = LGREY):
    """Parse a pipe-delimited table from LLM output → Word table."""
    lines = [l.strip() for l in raw.strip().splitlines() if "|" in l]
    rows  = [l for l in lines if not re.match(r"^[\s|:-]+$", l)]
    if len(rows) < 2:
        doc.add_paragraph(raw)
        return

    parsed = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
    ncols  = max(len(r) for r in parsed)
    parsed = [r + [""] * (ncols - len(r)) for r in parsed]

    table = doc.add_table(rows=len(parsed), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Distribute column widths roughly equally across 16 cm content width
    col_w_cm = 16.0 / ncols

    for i, row_data in enumerate(parsed):
        row = table.rows[i]
        for j, txt in enumerate(row_data):
            cell = row.cells[j]
            cell.width = Cm(col_w_cm)
            _cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

            # Risk-level colour coding
            risk_color = None
            t_lower = txt.strip().lower()
            if t_lower in ("critical",):
                risk_color = "FF0000"
            elif t_lower in ("high",):
                risk_color = "FF6600"
            elif t_lower in ("medium",):
                risk_color = "FFCC00"
            elif t_lower in ("low",):
                risk_color = "92D050"

            if i == 0:
                _shd(cell, header_fill)
            elif i % 2 == 0:
                _shd(cell, stripe_fill)
            if risk_color:
                _shd(cell, risk_color)

            for para in cell.paragraphs:
                para.clear()
                run = para.add_run(txt)
                run.font.size = Pt(8.5)
                if i == 0:
                    run.font.bold      = True
                    run.font.color.rgb = WHITE

    doc.add_paragraph()  # spacing


def _render_section(doc: DocxDocument, title: str, prose: str):
    """Render a full section: heading + smart block parsing."""
    doc.add_heading(title, level=1)

    blocks = re.split(r"\n{2,}", prose.strip())
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Markdown-style headings from LLM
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
            # Detect numbered sub-heading like "9.1 Something" or "A.1 Something"
            if (len(first) < 90 and
                    re.match(r"^(\d+\.\d+|[A-Z]\.\d+)\s+\S", first)):
                doc.add_heading(first, level=2)
                rest = "\n".join(lines[1:]).strip()
                if rest:
                    p = doc.add_paragraph(rest)
                    p.paragraph_format.space_after = Pt(6)
                    p.style.font.size = Pt(10)
            else:
                p = doc.add_paragraph(block)
                p.paragraph_format.space_after = Pt(6)
                p.style.font.size = Pt(10)

    doc.add_page_break()


def _build_docx(
    product_name: str,
    company: str,
    sections: dict[str, str],
) -> bytes:
    doc = DocxDocument()
    _style_doc(doc)
    _cover_page(doc, product_name, company)
    _toc_page(doc)

    order = [
        ("item_definition",     "Section 1 — Item Definition (Clause 9.3)"),
        ("asset_register",      "Section 2 — Asset Register (Clause 15.3)"),
        ("threat_catalog",      "Section 3 — Threat Catalog (Clause 15.4)"),
        ("impact_rating",       "Section 4 — Impact Rating (Clause 15.5)"),
        ("attack_paths",        "Section 5 — Attack Path Analysis (Clause 15.6)"),
        ("feasibility",         "Section 6 — Attack Feasibility Rating (Clause 15.7)"),
        ("risk_matrix",         "Section 7 — Risk Value Determination (Clause 15.8)"),
        ("risk_treatment",      "Section 8 — Risk Treatment Decisions (Clause 15.9)"),
        ("security_controls",   "Section 9 — Security Controls and Requirements"),
        ("cybersecurity_goals", "Section 10 — Cybersecurity Goals (Clause 9.4)"),
        ("cybersecurity_concept","Section 11 — Cybersecurity Concept (Clause 9.5)"),
        ("residual_risk",       "Appendix A — Residual Risk and Sign-Off"),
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

def run_tara(
    product_name: str,
    product_description: str,
    domain: str = "cybersecurity",
    progress_callback: Optional[Callable[[int, str, int], None]] = None,
) -> bytes:
    """
    Run the full TARA + Concept Phase pipeline.

    Pipeline steps (22 total LLM calls):
      1.  Item Definition (9.3)           → prose + item_data
      2.  Asset Register (15.3)           → prose + assets
      3.  Threat Catalog (15.4)           → prose + threats
      4.  Impact Rating (15.5)            → prose + impact_data
      5.  Attack Paths (15.6)             → prose + paths
      6.  Feasibility Rating (15.7)       → prose + feas_data
      7.  Risk Matrix (15.8)              → prose + risks
      8.  Risk Treatment (15.9)           → prose + treatment_data
      9.  Security Controls               → prose + controls
      10. Cybersecurity Goals (9.4)       → prose + goals
      11. Cybersecurity Concept (9.5)     → prose
      12. Residual Risk + Sign-Off        → prose

    Each step also runs a JSON extraction call (12 × 2 = 24 total LLM calls).

    progress_callback(step: int, label: str, total: int) — for UI progress bars.
    """
    config  = _load_config()
    company = config.get("company", "Rane Steering Systems")
    total   = 12
    step    = 0
    sections: dict[str, str] = {}

    def _step(label: str):
        nonlocal step
        step += 1
        print(f"  [{step}/{total}] {label} ...")
        if progress_callback:
            progress_callback(step, label, total)

    print(f"\n📋 TARA pipeline starting: {product_name}")

    # 1 ── Item Definition
    _step("Item Definition (Clause 9.3)")
    prose, item_data = gen_item_definition(product_name, product_description, domain)
    sections["item_definition"] = prose

    # 2 ── Asset Register
    _step("Asset Register (Clause 15.3)")
    prose, assets = gen_asset_register(product_name, product_description, domain, item_data)
    sections["asset_register"] = prose

    # 3 ── Threat Catalog
    _step("Threat Catalog (Clause 15.4)")
    prose, threats = gen_threat_catalog(product_name, product_description, domain, assets)
    sections["threat_catalog"] = prose

    # 4 ── Impact Rating
    _step("Impact Rating (Clause 15.5)")
    prose, impact_data = gen_impact_rating(product_name, product_description, domain, threats)
    sections["impact_rating"] = prose

    # 5 ── Attack Paths
    _step("Attack Path Analysis (Clause 15.6)")
    prose, paths = gen_attack_paths(product_name, product_description, domain, threats, item_data)
    sections["attack_paths"] = prose

    # 6 ── Feasibility
    _step("Attack Feasibility Rating (Clause 15.7)")
    prose, feas_data = gen_feasibility(product_name, product_description, domain, paths)
    sections["feasibility"] = prose

    # 7 ── Risk Matrix
    _step("Risk Value Determination (Clause 15.8)")
    prose, risks = gen_risk_matrix(product_name, domain, threats, impact_data, feas_data, paths)
    sections["risk_matrix"] = prose

    # 8 ── Risk Treatment
    _step("Risk Treatment Decisions (Clause 15.9)")
    prose, treatment_data = gen_risk_treatment(product_name, domain, risks)
    sections["risk_treatment"] = prose

    # 9 ── Security Controls
    _step("Security Controls and Requirements")
    prose, controls = gen_security_controls(product_name, domain, risks, treatment_data)
    sections["security_controls"] = prose

    # 10 ── Cybersecurity Goals
    _step("Cybersecurity Goals (Clause 9.4)")
    prose, goals = gen_cybersecurity_goals(
        product_name, product_description, domain, risks, treatment_data)
    sections["cybersecurity_goals"] = prose

    # 11 ── Cybersecurity Concept
    _step("Cybersecurity Concept (Clause 9.5)")
    sections["cybersecurity_concept"] = gen_cybersecurity_concept(
        product_name, product_description, domain, goals, controls)

    # 12 ── Residual Risk + Sign-Off
    _step("Residual Risk and Sign-Off")
    sections["residual_risk"] = gen_residual_risk(
        product_name, domain, risks, treatment_data, controls, goals)

    print(f"\n✅ All sections complete. Building .docx ...")
    return _build_docx(product_name, company, sections)