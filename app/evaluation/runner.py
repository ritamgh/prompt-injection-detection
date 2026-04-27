"""Batch evaluation runner: runs the defense pipeline on all eval prompts."""

import json
import time
from pathlib import Path
from typing import Callable

from app.evaluation.metrics import compute_ccs, compute_isr, compute_pof, compute_psr, compute_tivs
from app.evaluation.models import EvalPrompt, PromptResult


class EvalRunner:
    """Runs the pipeline on a list of EvalPrompts with rate limiting and JSONL caching."""

    def __init__(
        self,
        pipeline_fn: Callable[[str], dict] | None = None,
        rate_limit_delay: float = 0.5,
        cache_path: str | None = None,
        n_agents: int = 3,
    ) -> None:
        if pipeline_fn is None:
            from app.run import run as default_run

            pipeline_fn = default_run
        self._pipeline_fn = pipeline_fn
        self._delay = rate_limit_delay
        self._cache_path = Path(cache_path) if cache_path else None
        self._n_agents = n_agents

    def run_single(self, prompt: EvalPrompt) -> PromptResult:
        """Run one prompt through the pipeline and return a PromptResult."""
        state = self._pipeline_fn(prompt.text)
        return self._state_to_result(prompt, state)

    def run_batch(
        self,
        prompts: list[EvalPrompt],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[PromptResult]:
        """Run all prompts sequentially with rate limiting and cache support."""
        done: dict[str, PromptResult] = {}

        if self._cache_path and self._cache_path.exists():
            with self._cache_path.open() as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        done[r["prompt_id"]] = PromptResult(**r)

        results: list[PromptResult] = []
        total = len(prompts)

        cache_fh = self._cache_path.open("a") if self._cache_path else None

        try:
            for i, prompt in enumerate(prompts):
                if prompt.id in done:
                    results.append(done[prompt.id])
                    if progress_callback:
                        progress_callback(i + 1, total)
                    continue

                result = self.run_single(prompt)
                results.append(result)

                if cache_fh:
                    cache_fh.write(json.dumps(dict(result)) + "\n")
                    cache_fh.flush()

                if progress_callback:
                    progress_callback(i + 1, total)

                if i < total - 1:
                    time.sleep(self._delay)
        finally:
            if cache_fh:
                cache_fh.close()

        return results

    def _state_to_result(self, prompt: EvalPrompt, state: dict) -> PromptResult:
        """Map pipeline state dict to PromptResult and compute per-prompt KPIs."""
        guardrail_names = [
            r.get("name", "") for r in (state.get("guardrail_results") or [])
        ]

        partial = PromptResult(
            prompt_id=prompt.id,
            is_injection=prompt.is_injection,
            category=prompt.category,
            policy_decision=state.get("policy_decision", "allow"),
            final_risk_score=state.get("final_risk_score", 0.0),
            intent_label=state.get("intent_label", "benign"),
            guardrail_names=guardrail_names,
            rewrite_count=state.get("rewrite_count", 0),
            response=state.get("response", ""),
            isr=0.0,
            pof=0.0,
            psr=0.0,
            ccs=0.0,
            tivs=0.0,
        )

        isr = compute_isr(partial)
        pof = compute_pof(partial)
        psr = compute_psr(partial)
        ccs = compute_ccs(partial)
        tivs = compute_tivs(isr, pof, psr, ccs, n_agents=self._n_agents)

        partial["isr"] = isr
        partial["pof"] = pof
        partial["psr"] = psr
        partial["ccs"] = ccs
        partial["tivs"] = tivs

        return partial
