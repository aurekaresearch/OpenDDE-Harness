"""Modified from EverAlgo case_compress / skill_success / skill_failure.

Protein evidence is not a chat trajectory. Citation-bearing domain schemas replace
upstream free-form Case/Skill output. No quality score is treated as biological proof.
"""

CASE_PRINCIPLES = """Distill the specific problem and concrete problem-solving process.
Preserve key decisions, attempted actions, observed results, failures and strategy shifts.
An experience is a reference case; multiple experiences may later support a generalized skill.
Do not manufacture a successful outcome or a pivotal insight when the evidence does not establish one.
"""

SKILL_PRINCIPLES = '**What makes a GOOD skill:**\n- Reasoning principles WITH concrete patterns: teaches HOW to think, not just what to do\n- Decision branches that cover the different problem variants seen across cases\n- A FEW well-chosen examples that illustrate distinct branches — not an exhaustive catalog\n\n**What makes a BAD skill:**\n- Too abstract: "Analyze constraints" without showing what analysis looks like in practice\n- Too narrow: A single solution template that only works for one exact case\n- **Bloated**: Listing dozens of case-specific details (names, dates, institutions, compounds, etc.) inside parentheses or comma-separated lists. Each How/Decision/e.g. field should contain 1-2 illustrative examples, NOT an inventory of every case seen\n\n\nCompare new evidence with existing skills before proposing a change. Revise the same\nproblem pattern under its stable identity; add a distinct strategy only for a different pattern.\nPreserve supported content, replace weaker examples rather than append a catalog, and\nkeep contradictions and actual failures visible. Empty output is valid when no grounded lesson exists.\nSuccess and failure are determined by recorded outcomes, never by exploration effort.\nAll protein strategies remain hypotheses until separately tested; repetition or model confidence\ncannot promote a hypothesis to validated biological benefit.\n'

PROTEIN_SKILL_CONSTRAINTS = """\
[Protein-Design Domain Constraints]
- Ground every claim in the supplied `protein_evidence` (candidates, target, evaluation protocol, conditions, and recorded outcomes). Never invent measurements or include raw amino-acid sequences.
- Treat `quality_score`, `confidence`, and static interface geometry counts as advisory/diagnostic signals only — never as validated binding affinity or biological success.
- Do not generalize across targets, protocols, or structural classes from cluster membership alone; note scope limits concisely in `## Pitfalls` or step checks.
- All protein-design strategies remain hypotheses until experimentally tested; repetition or higher confidence reflects advisory maintenance, not proven biological benefit.
- Keep step headings, `How`, and `Decision` rules target-agnostic; place target-specific residue numbers and exact, unabbreviated `candidate_id`s only inside `e.g.` lines.
- Follow the length, step, example, pitfall, confidence-only update, and `none` rules above strictly — replace weaker examples rather than appending per-cycle logs.
"""
