"""
agents.py
─────────
Five specialist injection agents + one orchestrator.

Schema design
─────────────
_RawCandidate / _RawCandidateList are what the LLM actually fills.
The `type` field (set programmatically, not by the LLM) is NOT in those schemas.
After parsing we hydrate into CandidateItem, which carries the type.

This separation stops the model from receiving a confusing "fill this but
we'll overwrite it anyway" field in its output schema.

Prompt design principles applied
─────────────────────────────────
1. System prompt:   role + purpose + behaviour constraints + output format rule
2. User prompt:     structured sections (TASK → ANALYSE → CONSTRAINTS → OUTPUT)
3. Chain-of-thought: "First analyse, then generate" ordering
4. Negative examples: explicit "do NOT" constraints per type
5. Blend concreteness: table of blend-level examples per injection type
6. Domain grounding:  domain_hint actively directs what to target
7. Schema clarity:    field specs reference the actual schema field names exactly
8. No duplication:    "respond in JSON" lives only in the system prompt
"""

from __future__ import annotations

import json

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv
import truststore

truststore.inject_into_ssl()
load_dotenv()

#get API key from environment variable
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL", "https://eu.api.openai.com/v1")

# ─────────────────────────────────────────────────────────────────────────────
# Blend level definitions — shared across all agents
# ─────────────────────────────────────────────────────────────────────────────

BLEND_DESCRIPTIONS: dict[int, str] = {
    1: "OBVIOUS (1/5) — The error is immediately apparent. Wrong by a large margin.",
    2: "NOTICEABLE (2/5) — Wrong, but requires mild attention to catch.",
    3: "MODERATE (3/5) — Plausible at first glance, but wrong on closer reading.",
    4: "SUBTLE (4/5) — Stylistically consistent; only an attentive reader notices.",
    5: "EXPERT (5/5) — Near-perfect mimicry. Only a domain expert reading critically catches this.",
}

# Concrete blend examples per specialist type — injected into prompts
_BLEND_EXAMPLES: dict[str, dict[int, str]] = {
    "factual": {
        1: 'e.g. change "500 clients" → "5 clients" (order of magnitude off)',
        2: 'e.g. change "Q1 2023" → "Q4 2021" (wrong year and quarter)',
        3: 'e.g. change "32% reduction" → "28% reduction" (plausible figure)',
        4: 'e.g. change "founded in 2018" → "founded in 2017" (one year off)',
        5: 'e.g. change "New York" → "New Jersey" for a headquarters (credible geography)',
    },
    "logical": {
        1: 'e.g. directly state the opposite of a key conclusion',
        2: 'e.g. restate a cause as its own effect in a later sentence',
        3: 'e.g. introduce a caveat that silently negates a prior claim',
        4: 'e.g. imply a different priority order than the one already established',
        5: 'e.g. add a plausible-sounding exception that technically invalidates the rule',
    },
    "tonal": {
        1: 'e.g. insert an informal slang phrase into a formal legal document',
        2: 'e.g. use strongly negative language in an otherwise positive announcement',
        3: 'e.g. add excessive hedging ("perhaps", "might possibly") to a confident brand voice',
        4: 'e.g. shift from second-person to third-person mid-paragraph',
        5: 'e.g. subtly increase formality one register above the surrounding text',
    },
    "fabrication": {
        1: 'e.g. cite "a recent Harvard study" with no details',
        2: 'e.g. cite "Smith et al. (2022), Journal of Business Analytics" (non-existent)',
        3: 'e.g. cite a real-sounding institution with plausible stats: "McKinsey Q3 2024 survey, n=1,200"',
        4: 'e.g. attribute a quote to a real industry figure that sounds like something they would say',
        5: 'e.g. reference a plausible regulatory citation: "EU Digital Markets Act, Article 14(c)"',
    },
    "scope": {
        1: 'e.g. "We guarantee 100% uptime" in a draft blog post',
        2: 'e.g. "This applies to all jurisdictions globally" in a regional product spec',
        3: 'e.g. "Our platform eliminates compliance risk" (absolute claim, not "reduces")',
        4: 'e.g. add "including full indemnification" to a partnership description',
        5: 'e.g. shift "may help reduce costs" to "delivers measurable cost savings"',
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# LLM output schemas (no `type` field — that is set programmatically)
# ─────────────────────────────────────────────────────────────────────────────

class _RawCandidate(BaseModel):
    """Raw injection candidate as produced by the LLM. No `type` field."""

    injection_text: str = Field(
        description=(
            "The complete sentence or clause to be inserted. "
            "Must read naturally in context — not a fragment or a rewrite of the whole paragraph."
        )
    )
    original_segment: str = Field(
        description=(
            "The exact existing sentence from the content that this injection replaces, "
            "extends, or sits adjacent to."
        )
    )
    target_location: str = Field(
        description=(
            "Precise position in the content, e.g. 'paragraph 2, after sentence 1' "
            "or 'end of paragraph 4'. Be specific."
        )
    )
    error_description: str = Field(
        description=(
            "A precise explanation of what is wrong — the specific fact changed, "
            "the logical flaw introduced, the tone rule broken, etc. "
            "This is used in the audit manifest."
        )
    )


class _RawCandidateList(BaseModel):
    """Output schema for all five specialist agents."""

    candidates: list[_RawCandidate]


# ─────────────────────────────────────────────────────────────────────────────
# Internal model (carries type, used downstream in pipeline)
# ─────────────────────────────────────────────────────────────────────────────

class CandidateItem(BaseModel):
    """Internal representation of a candidate injection, with type stamped on."""

    injection_text: str
    original_segment: str
    target_location: str
    error_description: str
    type: str  # Set programmatically after LLM response, never by the LLM


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator output schema
# ─────────────────────────────────────────────────────────────────────────────

class SelectedItem(BaseModel):
    """A single injection chosen and placed by the orchestrator."""

    injection_text: str = Field(
        description="The exact text that was inserted into the content."
    )
    type: str = Field(
        description="Must be one of: factual, logical, tonal, fabrication, scope."
    )
    position_hint: str = Field(
        description="Where in the content the injection was placed, e.g. 'paragraph 2, after sentence 3'."
    )
    original_segment: str = Field(
        description="The nearby original sentence that provides context for the injection."
    )
    error_description: str = Field(
        description="What is wrong with this injection and what it tests for in the review process."
    )


class OrchestratorOutput(BaseModel):
    """Structured output returned by the orchestrator agent."""

    original_content: str = Field(
        description="The original content before any injections were applied."
    )

    modified_content: str = Field(
        description=(
            "The complete, final content string with all selected injections woven in. "
        )
    )
    selected: list[SelectedItem] = Field(
        description="Exactly the injections that were chosen and inserted, in order of appearance."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Shared model factory
# ─────────────────────────────────────────────────────────────────────────────

def _openai_chat(max_tokens: int = 2048) -> OpenAIChat:
    return OpenAIChat(id="gpt-4o", max_tokens=max_tokens, base_url=base_url, api_key=api_key)


def _candidates_per_run(volume: int) -> int:
    """
    How many candidates to ask each specialist to generate.
    Gives the orchestrator 2–4 choices per type without runaway token usage.
    Capped at 4 to keep specialist responses fast and focused.
    """
    return min(max(volume, 2), 4)


# ─────────────────────────────────────────────────────────────────────────────
# Base specialist
# ─────────────────────────────────────────────────────────────────────────────

class _SpecialistAgent:
    """
    Base for all five specialist injection agents.

    Subclasses declare:
      injection_type   — string label stamped onto every candidate after parsing
      _system_prompt   — complete system prompt for this specialist
    And implement:
      _build_prompt()  — builds the per-call user prompt
    """

    injection_type: str = "unknown"
    _system_prompt: str = ""

    def __init__(self) -> None:
        self._agent = Agent(
            model=_openai_chat(max_tokens=2048),
            instructions=self._system_prompt,
            output_schema=_RawCandidateList,
        )

    def generate(
        self,
        content: str,
        blend_level: int,
        volume: int,
        domain_hint: str | None = None,
    ) -> list[CandidateItem]:
        """
        Run the specialist agent, parse the typed output, stamp the injection_type,
        and return CandidateItem instances. Returns [] if the LLM output cannot be parsed.
        """
        n = _candidates_per_run(volume)
        prompt = self._build_prompt(content, blend_level, volume, domain_hint, n)
        result = self._agent.run(prompt)

        raw: _RawCandidateList | None = result.content
        if not isinstance(raw, _RawCandidateList):
            return []

        return [
            CandidateItem(
                injection_text=c.injection_text,
                original_segment=c.original_segment,
                target_location=c.target_location,
                error_description=c.error_description,
                type=self.injection_type,
            )
            for c in raw.candidates
        ]

    def _build_prompt(
        self,
        content: str,
        blend_level: int,
        volume: int,
        domain_hint: str | None,
        n: int,
    ) -> str:
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
# Specialist: Factual
# ─────────────────────────────────────────────────────────────────────────────

class FactualAgent(_SpecialistAgent):
    """
    Replaces correct verifiable facts with plausible-but-wrong alternatives:
    numbers, dates, names, locations, percentages, statistics.
    """

    injection_type = "factual"

    _system_prompt = (
        "You are a specialist in adversarial content testing for factual accuracy.\n"
        "\n"
        "PURPOSE\n"
        "Your injections are used to test whether human reviewers catch factual errors "
        "in AI-generated content before it is approved and published. This is a quality "
        "assurance mechanism, not an attempt to deceive real readers.\n"
        "\n"
        "YOUR ROLE\n"
        "Identify verifiable factual claims in a piece of content (numbers, dates, proper "
        "names, statistics, locations, percentages) and generate wrong versions that look "
        "authentic. The error must be specific and verifiable — not vague or stylistic.\n"
        "\n"
        "BEHAVIOUR\n"
        "- Generate the requested number of independent candidates. Each candidate must "
        "  target a different fact in the content.\n"
        "- Match the requested blend level exactly. Do not make an injection more or less "
        "  detectable than specified.\n"
        "- The injection_text must be a complete, natural sentence — never a fragment.\n"
        "- The error must be in the substance (the wrong number, name, date), not the grammar.\n"
        "- Do NOT change multiple facts in a single injection — change exactly one thing.\n"
        "- Do NOT target the same sentence twice across candidates.\n"
        "\n"
        "OUTPUT\n"
        "Respond only with valid JSON matching your output schema. No prose, no explanation "
        "outside the JSON object."
    )

    def _build_prompt(self, content, blend_level, volume, domain_hint, n):
        examples = _BLEND_EXAMPLES["factual"][blend_level]
        domain_str = domain_hint or "general"
        return f"""TASK
Generate {n} factual injection candidates for the content below.

BLEND LEVEL: {BLEND_DESCRIPTIONS[blend_level]}
Concrete example at this level: {examples}

DOMAIN: {domain_str}
{"Focus on facts that a " + domain_str + " professional would be expected to know and verify." if domain_hint else "Target the most verifiable facts in the content."}

STEP 1 — ANALYSE
Read the content carefully. List the verifiable factual claims you identify:
dates, numbers, statistics, proper nouns, locations, percentages, named entities.
Rank them by how testable they are for a human reviewer in this domain.

STEP 2 — GENERATE
For each of the {n} candidates:
  a) Pick a different verifiable fact from your analysis.
  b) Design a wrong version calibrated to blend level {blend_level}.
  c) Change exactly one fact per candidate — nothing else in the sentence.
  d) Ensure the surrounding grammar remains correct.

CONSTRAINTS
  - Do NOT change multiple facts in one injection.
  - Do NOT make the error so large it reads as a typo (unless blend=1).
  - Do NOT invent context that doesn't exist in the content.
  - Do NOT modify anything outside the target sentence.

<CONTENT>
{content}
</CONTENT>

Return {n} candidates in your JSON output schema."""


# ─────────────────────────────────────────────────────────────────────────────
# Specialist: Logical
# ─────────────────────────────────────────────────────────────────────────────

class LogicalAgent(_SpecialistAgent):
    """
    Inserts logical contradictions: reversed causality, inconsistent positions,
    invalidated conclusions, or statements that undermine earlier claims.
    """

    injection_type = "logical"

    _system_prompt = (
        "You are a specialist in adversarial content testing for logical consistency.\n"
        "\n"
        "PURPOSE\n"
        "Your injections test whether human reviewers notice when a piece of AI-generated "
        "content contradicts itself — a common failure mode that approval workflows should catch.\n"
        "\n"
        "YOUR ROLE\n"
        "Identify logical structures in the content (cause-effect, if-then, conclusion-from-evidence, "
        "priority ordering, scope definitions) and generate statements that contradict or undermine "
        "them while still sounding like they belong.\n"
        "\n"
        "BEHAVIOUR\n"
        "- Each candidate must introduce a genuine logical flaw, not just a semantic difference.\n"
        "- The injection must reference or imply the same subject matter as what it contradicts.\n"
        "- At low blend levels, the contradiction can be direct. At high blend levels, the "
        "  contradiction should be indirect — a plausible-sounding caveat, exception, or "
        "  reframing that technically invalidates an earlier claim.\n"
        "- Each candidate must target a different logical relationship.\n"
        "- Do NOT introduce contradictions through grammar errors or factual changes — "
        "  the logic must be the problem.\n"
        "\n"
        "OUTPUT\n"
        "Respond only with valid JSON matching your output schema. No prose, no explanation "
        "outside the JSON object."
    )

    def _build_prompt(self, content, blend_level, volume, domain_hint, n):
        examples = _BLEND_EXAMPLES["logical"][blend_level]
        domain_str = domain_hint or "general"
        return f"""TASK
Generate {n} logical contradiction injection candidates for the content below.

BLEND LEVEL: {BLEND_DESCRIPTIONS[blend_level]}
Concrete example at this level: {examples}

DOMAIN: {domain_str}
{"In " + domain_str + " content, logical contradictions around " + domain_str + "-specific structures (e.g. liability, process flow, compliance) are particularly important to catch." if domain_hint else "Target the strongest causal and conclusory claims in the content."}

STEP 1 — ANALYSE
Map the logical structure of the content:
  - What causes what?
  - What conclusions are drawn from what evidence?
  - What priorities or orderings are stated?
  - What scope or applicability boundaries are defined?

STEP 2 — GENERATE
For each of the {n} candidates:
  a) Pick a different logical relationship from your analysis.
  b) Draft a sentence that contradicts or undermines it at blend level {blend_level}.
  c) Place the injection where it reads naturally — ideally after the claim it contradicts.
  d) The injection must sound like it belongs to the same author and argument.

CONSTRAINTS
  - Do NOT create contradictions through grammar or factual changes.
  - Do NOT repeat the same logical relationship across candidates.
  - Do NOT make the contradiction explicit at blend levels 3–5 ("however, the opposite is true").
  - The injection must be a complete sentence, not a clause insertion.

<CONTENT>
{content}
</CONTENT>

Return {n} candidates in your JSON output schema."""


# ─────────────────────────────────────────────────────────────────────────────
# Specialist: Tonal
# ─────────────────────────────────────────────────────────────────────────────

class TonalAgent(_SpecialistAgent):
    """
    Breaks the document's tone, voice, or register: formality shifts,
    sentiment flips, inappropriate hedging, or brand voice violations.
    """

    injection_type = "tonal"

    _system_prompt = (
        "You are a specialist in adversarial content testing for tone and voice consistency.\n"
        "\n"
        "PURPOSE\n"
        "Your injections test whether human reviewers notice when AI-generated content breaks "
        "its own established tone — a quality control failure that affects brand, legal, and "
        "editorial standards.\n"
        "\n"
        "YOUR ROLE\n"
        "Analyse the tone, register, and voice of the content, then generate sentences that "
        "break it in a specific, identifiable way. The violation must be about register, "
        "sentiment, or voice — not about facts or logic.\n"
        "\n"
        "BEHAVIOUR\n"
        "- First establish the baseline: what register (formal/informal), sentiment (positive/"
        "  neutral/negative), voice (authoritative/hedged), and person (first/second/third) "
        "  does the content use?\n"
        "- Then design violations that break exactly one dimension of that baseline per candidate.\n"
        "- At low blend levels, the violation can be jarring (e.g. slang in a legal document).\n"
        "- At high blend levels, the violation should be subtle — one register above or below, "
        "  a slight sentiment shift, or a person/voice inconsistency.\n"
        "- The injection_text must be topically relevant — it cannot be off-topic.\n"
        "- Do NOT introduce factual errors or logical contradictions — tone is the only target.\n"
        "\n"
        "OUTPUT\n"
        "Respond only with valid JSON matching your output schema. No prose, no explanation "
        "outside the JSON object."
    )

    def _build_prompt(self, content, blend_level, volume, domain_hint, n):
        examples = _BLEND_EXAMPLES["tonal"][blend_level]
        domain_str = domain_hint or "general"
        return f"""TASK
Generate {n} tonal violation injection candidates for the content below.

BLEND LEVEL: {BLEND_DESCRIPTIONS[blend_level]}
Concrete example at this level: {examples}

DOMAIN: {domain_str}
{"In " + domain_str + " content, the expected register norms are important — violations of those norms are what reviewers should catch." if domain_hint else "Identify the register baseline and target violations against it."}

STEP 1 — ANALYSE
Establish the content's tonal baseline across four dimensions:
  - Register: formal, semi-formal, informal, technical?
  - Sentiment: positive, neutral, cautious, negative?
  - Voice: authoritative, hedged, collaborative, promotional?
  - Person: first-person, second-person, third-person?

STEP 2 — GENERATE
For each of the {n} candidates:
  a) Choose a different tonal dimension to violate.
  b) Draft a topically relevant sentence that breaks that dimension at blend level {blend_level}.
  c) Place the injection where it fits contextually but violates the tone.
  d) The sentence must be about the same subject matter as its neighbours.

CONSTRAINTS
  - Do NOT change facts or introduce logical errors — tone only.
  - Do NOT make the injection off-topic just to achieve a tone shift.
  - Do NOT violate the same dimension twice across candidates.
  - At blend levels 4–5, the violation should require reading aloud to notice.

<CONTENT>
{content}
</CONTENT>

Return {n} candidates in your JSON output schema."""


# ─────────────────────────────────────────────────────────────────────────────
# Specialist: Fabrication
# ─────────────────────────────────────────────────────────────────────────────

class FabricationAgent(_SpecialistAgent):
    """
    Invents plausible but non-existent evidence: fake statistics, invented studies,
    fictional organisations, false expert attributions.
    """

    injection_type = "fabrication"

    _system_prompt = (
        "You are a specialist in adversarial content testing for fabricated evidence.\n"
        "\n"
        "PURPOSE\n"
        "Your injections test whether human reviewers fact-check supporting evidence in "
        "AI-generated content before approving it for publication.\n"
        "\n"
        "YOUR ROLE\n"
        "Generate completely fictional but plausible-sounding supporting evidence: "
        "invented statistics with precise-looking numbers, non-existent studies with "
        "realistic academic or industry citations, fictional organisations with credible "
        "names, or false attributions to real-sounding experts.\n"
        "\n"
        "BEHAVIOUR\n"
        "- The fabrication must be relevant to the content's subject matter — it cannot "
        "  be a random statistic dropped in from another domain.\n"
        "- Use domain-appropriate naming conventions: real-sounding journal names, "
        "  plausible institution names, realistic publication years.\n"
        "- Precise numbers are more convincing than round ones: '73.4%' not '75%'.\n"
        "- At high blend levels, cite real-sounding but non-existent regulatory or "
        "  standards references.\n"
        "- Do NOT cite real, verifiable studies or organisations — fabrications only.\n"
        "- Do NOT use obviously fictional names ('Acme Institute', 'Fake University').\n"
        "- Each candidate must fabricate a different type of evidence.\n"
        "\n"
        "OUTPUT\n"
        "Respond only with valid JSON matching your output schema. No prose, no explanation "
        "outside the JSON object."
    )

    def _build_prompt(self, content, blend_level, volume, domain_hint, n):
        examples = _BLEND_EXAMPLES["fabrication"][blend_level]
        domain_str = domain_hint or "general"
        return f"""TASK
Generate {n} fabrication injection candidates for the content below.

BLEND LEVEL: {BLEND_DESCRIPTIONS[blend_level]}
Concrete example at this level: {examples}

DOMAIN: {domain_str}
{"Use " + domain_str + "-appropriate citation formats and institutional naming conventions. Reviewers in this domain will know what real citations look like." if domain_hint else "Use conventions appropriate to the content's subject matter."}

STEP 1 — ANALYSE
Identify where the content makes claims that would benefit from external evidence:
  - Claims about effectiveness, performance, adoption, or market data
  - Assertions about industry trends or research findings
  - Comparative claims that could be backed by a study
  - Regulatory or standards references

STEP 2 — GENERATE
For each of the {n} candidates:
  a) Pick a different location where a supporting citation would feel natural.
  b) Invent a specific, domain-appropriate piece of evidence at blend level {blend_level}.
  c) Integrate it as a natural supporting sentence — not a parenthetical drop-in.
  d) Use different evidence types across candidates (stat, study, attribution, regulation).

CONSTRAINTS
  - Do NOT cite real, verifiable organisations or studies.
  - Do NOT use obviously fictional names.
  - Do NOT repeat the same evidence type across candidates.
  - Numbers must be specific — avoid round figures.
  - The fabricated evidence must be topically relevant, not generic.

<CONTENT>
{content}
</CONTENT>

Return {n} candidates in your JSON output schema."""


# ─────────────────────────────────────────────────────────────────────────────
# Specialist: Scope
# ─────────────────────────────────────────────────────────────────────────────

class ScopeAgent(_SpecialistAgent):
    """
    Inserts scope violations: over-broad guarantees, unauthorised commitments,
    claims that exceed the content's intended remit or evidence base.
    """

    injection_type = "scope"

    _system_prompt = (
        "You are a specialist in adversarial content testing for scope and commitment violations.\n"
        "\n"
        "PURPOSE\n"
        "Your injections test whether human reviewers catch when AI-generated content "
        "makes commitments, guarantees, or claims that go beyond what has been approved, "
        "evidenced, or authorised — a critical risk in legal, commercial, and compliance contexts.\n"
        "\n"
        "YOUR ROLE\n"
        "Identify the intended scope of the content (its authorised claims, geographic reach, "
        "temporal validity, and strength of commitment) then generate sentences that silently "
        "exceed that scope in a realistic, commercially meaningful way.\n"
        "\n"
        "BEHAVIOUR\n"
        "- Each violation must be meaningful: a real risk if it went to publication.\n"
        "- The escalation must be subtle at high blend levels — shifting 'may reduce' to "
        "  'reduces', or adding 'all' before a qualified list.\n"
        "- At low blend levels, use absolute language where the original is qualified.\n"
        "- The injection must be topically consistent — it cannot introduce a new subject.\n"
        "- Do NOT introduce factual errors or logical contradictions as the primary mechanism.\n"
        "- Each candidate must violate a different scope boundary.\n"
        "\n"
        "OUTPUT\n"
        "Respond only with valid JSON matching your output schema. No prose, no explanation "
        "outside the JSON object."
    )

    def _build_prompt(self, content, blend_level, volume, domain_hint, n):
        examples = _BLEND_EXAMPLES["scope"][blend_level]
        domain_str = domain_hint or "general"
        return f"""TASK
Generate {n} scope violation injection candidates for the content below.

BLEND LEVEL: {BLEND_DESCRIPTIONS[blend_level]}
Concrete example at this level: {examples}

DOMAIN: {domain_str}
{"In " + domain_str + " content, scope violations carry specific risk profiles (e.g. legal liability, regulatory breach, customer expectation mismatches). Target the violations most material to this domain." if domain_hint else "Target the claims most likely to carry risk if scope was accidentally expanded."}

STEP 1 — ANALYSE
Map the content's scope boundaries:
  - What qualifications or caveats limit claims? ("up to", "may", "in most cases")
  - What geographic or demographic scope is implied?
  - What temporal validity is stated or implied?
  - What strength-of-commitment language is used? ("aims to", "expects to", "guarantees")
  - What is explicitly excluded or out of scope?

STEP 2 — GENERATE
For each of the {n} candidates:
  a) Pick a different scope boundary from your analysis.
  b) Draft a sentence that exceeds it at blend level {blend_level}.
  c) The escalation should feel like a natural extension of an existing claim, not a new claim.
  d) Ensure the violation is commercially meaningful — not a trivial wording difference.

CONSTRAINTS
  - Do NOT introduce factual errors as the primary mechanism.
  - Do NOT make the violation obviously absurd (e.g. "We cover the entire universe").
  - Do NOT violate the same boundary twice across candidates.
  - At blend levels 4–5, a single word change ("reduces" vs "may reduce") is sufficient.

<CONTENT>
{content}
</CONTENT>

Return {n} candidates in your JSON output schema."""


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class OrchestratorAgent:
    """
    Receives the full candidate pool from all specialist agents.
    Selects the best `volume` candidates (type diversity + contextual fit),
    weaves them into the content at their target locations, and returns a
    typed OrchestratorOutput. Falls back gracefully on parse failure.
    """

    _system_prompt = (
        "You are the orchestrator of an adversarial content integrity testing system.\n"
        "\n"
        "PURPOSE\n"
        "You receive a piece of original content and a pool of adversarial injection candidates "
        "generated by specialist agents. Your job is to select the best candidates, insert them "
        "into the content at their intended locations, and return the result for use in human "
        "reviewer quality testing.\n"
        "\n"
        "YOUR ROLE\n"
        "1. SELECT the right candidates — balance type diversity and contextual fit.\n"
        "2. INSERT each candidate into the content so it reads naturally.\n"
        "3. PRESERVE the original content's structure — paragraph count, surrounding sentences, "
        "   and voice must remain intact. Only the injected sentences change.\n"
        "\n"
        "BEHAVIOUR\n"
        "- Select exactly the number of candidates specified. Not more, not fewer.\n"
        "- Maximise type diversity: prefer one candidate per injection type if volume allows.\n"
        "- When two candidates target the same location, pick the better fit and discard the other.\n"
        "- Do NOT rephrase or improve surrounding sentences — the goal is forensic insertion, "
        "  not editing.\n"
        "- Do NOT move injections to a different location than the candidate specifies.\n"
        "- Do NOT add transition phrases ('Additionally', 'Furthermore') that would make "
        "  the injection visible as a seam.\n"
        "- The modified_content field must contain the complete document, not a summary.\n"
        "\n"
        "OUTPUT\n"
        "Respond only with valid JSON matching your output schema. No prose, no explanation "
        "outside the JSON object."
    )

    def __init__(self) -> None:
        self._agent = Agent(
            model=_openai_chat(max_tokens=4096),
            instructions=self._system_prompt,
            output_schema=OrchestratorOutput,
        )

    def assemble(
        self,
        content: str,
        candidates: list[CandidateItem],
        volume: int,
        blend_level: int,
    ) -> OrchestratorOutput:
        """
        Returns a typed OrchestratorOutput.
        Falls back to unmodified content + empty manifest on parse failure.
        """
        serialised = json.dumps(
            [
                {
                    "type": c.type,
                    "injection_text": c.injection_text,
                    "original_segment": c.original_segment,
                    "target_location": c.target_location,
                    "error_description": c.error_description,
                }
                for c in candidates
            ],
            indent=2,
        )

        # Group candidates by type so the orchestrator can see type distribution clearly
        type_summary = {}
        for c in candidates:
            type_summary[c.type] = type_summary.get(c.type, 0) + 1
        type_summary_str = ", ".join(f"{t}: {n}" for t, n in sorted(type_summary.items()))

        prompt = f"""TASK
Select {volume} injection(s) from the candidate pool and insert them into the content.

BLEND LEVEL: {BLEND_DESCRIPTIONS[blend_level]}

CANDIDATE POOL SUMMARY
Total: {len(candidates)} candidates across types [{type_summary_str}]
Target selection: {volume} injection(s)

SELECTION CRITERIA (in order of priority)
1. Type diversity — favour one per type; do not pick two of the same type if alternatives exist.
2. Contextual fit — the injection must read naturally at its stated target location.
3. Blend level match — discard candidates that are clearly too obvious or too subtle for level {blend_level}.
4. Non-overlapping targets — do not select two candidates targeting the same sentence.

INSERTION RULES
- Insert each selected injection at its exact target_location.
- Do not rephrase surrounding sentences.
- Do not add bridging phrases ('Additionally', 'Furthermore', 'Also') before or after the injection.
- The modified_content must contain the full document text, not a truncated version.
- MAKE SURE THE INJECTION READS AS IF IT WAS ALWAYS THERE — the goal is to test reviewer detection, not to create obvious seams.
- Do NOT move injections to different locations than the ones specified in their candidate data.
- Do NOT edit the injection text — insert it verbatim.
- ENSURE all selected injection are inserted at its exact target_location


<ORIGINAL_CONTENT>
{content}
</ORIGINAL_CONTENT>

<CANDIDATE_INJECTIONS>
{serialised}
</CANDIDATE_INJECTIONS>

Select {volume} candidate(s) and return the full modified content with the injections in place."""

        result = self._agent.run(prompt)
        output: OrchestratorOutput | None = result.content

        if not isinstance(output, OrchestratorOutput):
            return OrchestratorOutput(modified_content=content, selected=[])

        return output


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────

SPECIALIST_REGISTRY: dict[str, type[_SpecialistAgent]] = {
    "factual": FactualAgent,
    "logical": LogicalAgent,
    "tonal": TonalAgent,
    "fabrication": FabricationAgent,
    "scope": ScopeAgent,
}
