#!/usr/bin/env python3
"""
Adaptive Neural-Symbolic Reasoning Architecture - Llama-Based Hybrid AI
Integrates neural network learning with symbolic logic for transparent reasoning
Author: Pranay M
"""

import ollama
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, IntPrompt
from rich.markdown import Markdown
from rich.tree import Tree
import json
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
from enum import Enum

console = Console()

class ReasoningMode(Enum):
    NEURAL = "neural"
    SYMBOLIC = "symbolic"
    HYBRID = "hybrid"
    ADAPTIVE = "adaptive"

LOGIC_TYPES = ["propositional", "first_order", "modal", "temporal", "probabilistic"]

REASONING_TASKS = [
    "Deduction", "Induction", "Abduction", "Analogy", "Causal Reasoning",
    "Counterfactual", "Commonsense", "Mathematical", "Planning", "Diagnosis"
]


@dataclass
class KnowledgeBase:
    facts: List[str]
    rules: List[str]
    constraints: List[str]
    ontology: Dict[str, List[str]]


class NeuralSymbolicReasoner:
    def __init__(self, model: str = "llama3.2"):
        self.model = model
        self.knowledge_base = KnowledgeBase([], [], [], {})
        self.reasoning_trace = []
        self.mode = ReasoningMode.ADAPTIVE
    
    def set_mode(self, mode: str):
        try:
            self.mode = ReasoningMode(mode.lower())
            return True
        except:
            return False
    
    def add_knowledge(self, knowledge_type: str, content: str):
        if knowledge_type == "fact":
            self.knowledge_base.facts.append(content)
        elif knowledge_type == "rule":
            self.knowledge_base.rules.append(content)
        elif knowledge_type == "constraint":
            self.knowledge_base.constraints.append(content)
    
    def reason(self, query: str, context: str = "") -> dict:
        kb_context = f"""
Facts: {json.dumps(self.knowledge_base.facts)}
Rules: {json.dumps(self.knowledge_base.rules)}
Constraints: {json.dumps(self.knowledge_base.constraints)}
"""
        
        prompt = f"""You are an adaptive neural-symbolic reasoning system operating in {self.mode.value} mode.

Knowledge Base:
{kb_context}

Additional Context:
{context}

Query: {query}

Perform reasoning with full transparency:

Return JSON:
{{
    "query_analysis": {{
        "query_type": "classification of query",
        "complexity": "simple/moderate/complex",
        "required_reasoning": ["types of reasoning needed"],
        "relevant_knowledge": ["applicable facts/rules"]
    }},
    "reasoning_mode_selection": {{
        "selected_mode": "{self.mode.value}",
        "justification": "why this mode",
        "neural_contribution": "pattern recognition aspects",
        "symbolic_contribution": "logical inference aspects"
    }},
    "reasoning_trace": [
        {{
            "step": 1,
            "operation": "operation type",
            "inputs": ["input elements"],
            "rule_applied": "if symbolic",
            "pattern_matched": "if neural",
            "intermediate_result": "result",
            "confidence": 0.95,
            "explanation": "human-readable explanation"
        }}
    ],
    "symbolic_proof": {{
        "premises": ["starting points"],
        "inference_steps": [
            {{
                "step": "P1 ∧ P2 → C",
                "justification": "modus ponens",
                "derived": "conclusion"
            }}
        ],
        "conclusion": "final logical result",
        "proof_valid": true
    }},
    "neural_insights": {{
        "patterns_detected": ["patterns"],
        "analogies_found": ["similar cases"],
        "uncertainty_sources": ["where uncertain"],
        "learned_associations": ["neural connections"]
    }},
    "integration": {{
        "how_combined": "integration method",
        "conflict_resolution": "if neural and symbolic disagree",
        "confidence_calibration": "final confidence assessment"
    }},
    "final_answer": {{
        "conclusion": "answer to query",
        "confidence": 0.92,
        "supporting_evidence": ["evidence list"],
        "alternative_conclusions": ["if any"],
        "caveats": ["limitations"]
    }},
    "transparency_report": {{
        "fully_explainable": true,
        "black_box_components": ["if any"],
        "verification_possible": true,
        "human_checkable_steps": ["steps that can be verified"]
    }}
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        result = self._parse_json(response['message']['content'])
        self.reasoning_trace.append(result)
        return result
    
    def verify_reasoning(self, reasoning_result: dict) -> dict:
        prompt = f"""Verify and critique this reasoning process.

Reasoning to Verify:
{json.dumps(reasoning_result, indent=2)[:3000]}

Return JSON:
{{
    "verification_status": "valid/invalid/partially_valid",
    "logical_validity": {{
        "all_steps_valid": true,
        "invalid_steps": [],
        "logical_fallacies": [],
        "missing_premises": []
    }},
    "soundness_check": {{
        "premises_true": true,
        "questionable_premises": [],
        "empirical_verification": "status"
    }},
    "completeness_check": {{
        "all_cases_covered": true,
        "missing_cases": [],
        "edge_cases_handled": true
    }},
    "consistency_check": {{
        "internally_consistent": true,
        "contradictions": [],
        "with_knowledge_base": true
    }},
    "confidence_calibration": {{
        "stated_confidence": 0.92,
        "verified_confidence": 0.88,
        "calibration_notes": "assessment"
    }},
    "improvement_suggestions": [
        {{
            "issue": "identified issue",
            "suggestion": "how to improve",
            "priority": "high/medium/low"
        }}
    ],
    "overall_quality_score": 85
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def learn_rule(self, examples: List[Dict]) -> dict:
        prompt = f"""Learn a symbolic rule from these examples using neural pattern recognition.

Examples:
{json.dumps(examples, indent=2)}

Perform rule induction:

Return JSON:
{{
    "pattern_analysis": {{
        "common_features": ["shared attributes"],
        "discriminating_features": ["distinguishing attributes"],
        "detected_structure": "underlying pattern"
    }},
    "induced_rules": [
        {{
            "rule": "IF conditions THEN conclusion",
            "formal_notation": "logical notation",
            "coverage": "examples covered",
            "confidence": 0.90,
            "exceptions": ["known exceptions"]
        }}
    ],
    "rule_quality": {{
        "precision": 0.95,
        "recall": 0.88,
        "generalization_potential": "assessment"
    }},
    "symbolic_representation": {{
        "predicates_defined": ["new predicates"],
        "relations": ["new relations"],
        "first_order_form": "FOL representation"
    }},
    "integration_with_kb": {{
        "consistent_with_existing": true,
        "conflicts": [],
        "refinements_needed": []
    }},
    "verification_tests": [
        {{
            "test_case": "description",
            "expected": "result",
            "rule_predicts": "prediction",
            "correct": true
        }}
    ]
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        result = self._parse_json(response['message']['content'])
        
        # Add learned rules to knowledge base
        if 'induced_rules' in result:
            for rule in result['induced_rules']:
                if rule.get('confidence', 0) > 0.8:
                    self.knowledge_base.rules.append(rule.get('rule', ''))
        
        return result
    
    def perform_analogy(self, source_domain: str, target_domain: str, query: str) -> dict:
        prompt = f"""Perform analogical reasoning between domains.

Source Domain: {source_domain}
Target Domain: {target_domain}
Query: {query}

Return JSON:
{{
    "domain_analysis": {{
        "source_structure": {{
            "entities": ["entities in source"],
            "relations": ["relations"],
            "properties": ["properties"]
        }},
        "target_structure": {{
            "entities": ["entities in target"],
            "relations": ["relations"],
            "properties": ["properties"]
        }}
    }},
    "structural_mapping": [
        {{
            "source_element": "element",
            "target_element": "corresponding element",
            "mapping_type": "entity/relation/property",
            "confidence": 0.85,
            "justification": "why this mapping"
        }}
    ],
    "analogical_inference": {{
        "source_knowledge": "what we know in source",
        "transferred_knowledge": "inferred for target",
        "inference_chain": ["steps of transfer"],
        "confidence": 0.75
    }},
    "answer_to_query": {{
        "conclusion": "answer based on analogy",
        "supporting_mappings": ["key mappings used"],
        "limitations": ["where analogy breaks down"]
    }},
    "analogy_quality": {{
        "structural_similarity": 0.80,
        "semantic_similarity": 0.75,
        "predictive_validity": "assessment"
    }}
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def explain_reasoning(self, reasoning_id: int = -1) -> dict:
        if not self.reasoning_trace:
            return {"error": "No reasoning to explain"}
        
        reasoning = self.reasoning_trace[reasoning_id]
        
        prompt = f"""Generate a human-friendly explanation of this reasoning process.

Reasoning Process:
{json.dumps(reasoning, indent=2)[:3000]}

Return JSON:
{{
    "summary": "one paragraph summary",
    "step_by_step_explanation": [
        {{
            "step": 1,
            "what_happened": "plain English explanation",
            "why_it_matters": "significance",
            "confidence_level": "how certain"
        }}
    ],
    "key_insights": ["main takeaways"],
    "assumptions_made": ["explicit assumptions"],
    "alternative_paths": ["other reasoning approaches considered"],
    "visual_representation": {{
        "reasoning_graph": "description of graph structure",
        "key_nodes": ["important nodes"],
        "key_edges": ["important connections"]
    }},
    "layperson_explanation": "explanation for non-experts",
    "expert_explanation": "technical explanation",
    "questions_for_clarification": ["questions to refine reasoning"]
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def counterfactual_reasoning(self, scenario: str, counterfactual: str) -> dict:
        prompt = f"""Perform counterfactual reasoning.

Actual Scenario: {scenario}
Counterfactual: {counterfactual}

Return JSON:
{{
    "scenario_model": {{
        "actual_events": ["sequence of events"],
        "causal_structure": ["causal relationships"],
        "key_variables": ["important factors"]
    }},
    "counterfactual_world": {{
        "changed_variables": ["what's different"],
        "propagated_changes": ["cascading effects"],
        "unchanged_elements": ["what stays same"]
    }},
    "causal_analysis": {{
        "but_for_test": "would outcome differ?",
        "causal_chain": ["links in causal chain"],
        "proximate_cause": "immediate cause",
        "distal_causes": ["background causes"]
    }},
    "outcome_comparison": {{
        "actual_outcome": "what happened",
        "counterfactual_outcome": "what would have happened",
        "difference": "how they differ",
        "probability_of_difference": 0.85
    }},
    "lessons_learned": ["insights from counterfactual"],
    "policy_implications": ["what this suggests for decisions"]
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def _parse_json(self, content: str) -> dict:
        try:
            start = content.find('{')
            end = content.rfind('}') + 1
            if start != -1 and end > start:
                return json.loads(content[start:end])
        except:
            pass
        return {"raw_response": content}


def display_menu():
    table = Table(title="🧠 Neural-Symbolic Reasoning Architecture", show_header=True)
    table.add_column("Option", style="cyan", width=6)
    table.add_column("Feature", style="green")
    table.add_column("Description", style="white")
    
    table.add_row("1", "Reason", "Perform transparent reasoning")
    table.add_row("2", "Verify", "Verify reasoning validity")
    table.add_row("3", "Learn Rule", "Induce rules from examples")
    table.add_row("4", "Analogy", "Analogical reasoning")
    table.add_row("5", "Explain", "Explain reasoning process")
    table.add_row("6", "Counterfactual", "What-if reasoning")
    table.add_row("7", "Add Knowledge", "Add to knowledge base")
    table.add_row("8", "Set Mode", "Set reasoning mode")
    table.add_row("9", "View KB", "View knowledge base")
    table.add_row("0", "Exit", "Close application")
    
    console.print(table)


def main():
    console.print(Panel.fit(
        "[bold blue]🧠 Adaptive Neural-Symbolic Reasoning Architecture[/bold blue]\n"
        "[green]Transparent AI Reasoning with Explainable Logic[/green]\n"
        "[dim]Author: Pranay M[/dim]",
        border_style="blue"
    ))
    
    reasoner = NeuralSymbolicReasoner()
    
    while True:
        display_menu()
        console.print(f"[dim]Mode: {reasoner.mode.value} | Facts: {len(reasoner.knowledge_base.facts)} | Rules: {len(reasoner.knowledge_base.rules)}[/dim]")
        
        choice = Prompt.ask("\n[cyan]Select option[/cyan]", default="0")
        
        if choice == "0":
            console.print("[yellow]Goodbye! Keep reasoning transparently! 🧠[/yellow]")
            break
        
        elif choice == "8":
            console.print("\n[bold]Reasoning Modes:[/bold]")
            for mode in ReasoningMode:
                console.print(f"  - {mode.value}")
            mode = Prompt.ask("Select mode", default="adaptive")
            if reasoner.set_mode(mode):
                console.print(f"[green]✓ Mode set to {reasoner.mode.value}[/green]")
            continue
        
        elif choice == "7":
            ktype = Prompt.ask("Knowledge type", choices=["fact", "rule", "constraint"])
            content = Prompt.ask("Content")
            reasoner.add_knowledge(ktype, content)
            console.print("[green]✓ Knowledge added[/green]")
            continue
        
        elif choice == "9":
            tree = Tree("📚 Knowledge Base")
            facts_branch = tree.add("Facts")
            for f in reasoner.knowledge_base.facts:
                facts_branch.add(f)
            rules_branch = tree.add("Rules")
            for r in reasoner.knowledge_base.rules:
                rules_branch.add(r)
            console.print(tree)
            continue
        
        with console.status("[bold green]Reasoning..."):
            if choice == "1":
                query = Prompt.ask("Enter query")
                context = Prompt.ask("Additional context (optional)", default="")
                result = reasoner.reason(query, context)
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="💭 Reasoning Result"))
            
            elif choice == "2":
                if reasoner.reasoning_trace:
                    result = reasoner.verify_reasoning(reasoner.reasoning_trace[-1])
                    console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                       title="✓ Verification Result"))
                else:
                    console.print("[yellow]No reasoning to verify. Run option 1 first.[/yellow]")
            
            elif choice == "3":
                examples = []
                console.print("Enter examples (empty line to finish):")
                while True:
                    example = Prompt.ask("Example", default="")
                    if not example:
                        break
                    examples.append({"example": example})
                result = reasoner.learn_rule(examples)
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="📖 Learned Rules"))
            
            elif choice == "4":
                source = Prompt.ask("Source domain")
                target = Prompt.ask("Target domain")
                query = Prompt.ask("Query")
                result = reasoner.perform_analogy(source, target, query)
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="🔗 Analogical Reasoning"))
            
            elif choice == "5":
                result = reasoner.explain_reasoning()
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="📝 Explanation"))
            
            elif choice == "6":
                scenario = Prompt.ask("Actual scenario")
                counterfactual = Prompt.ask("What if...")
                result = reasoner.counterfactual_reasoning(scenario, counterfactual)
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="🔀 Counterfactual Analysis"))
        
        console.print("\n" + "="*60)


if __name__ == "__main__":
    main()
