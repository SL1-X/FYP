import re
from difflib import SequenceMatcher
from typing import Dict, List


class AnswerEvaluatorService:
    def __init__(self):
        self.high_confidence_score_threshold = 80.0
        self.qualified_groundedness_threshold = 65.0
        self.qualified_correctness_threshold = 60.0
        self.qualified_answerability_threshold = 50.0
        self.high_confidence_unsupported_claim_rate_threshold = 20.0
        self.strict_accurate_profile = {
            "qualified_groundedness_threshold": 72.0,
            "qualified_correctness_threshold": 68.0,
            "qualified_answerability_threshold": 60.0,
            "high_confidence_score_threshold": 85.0,
            "high_confidence_unsupported_claim_rate_threshold": 12.0,
        }
        self.claim_support_threshold = 0.12
        self.claim_lexical_weight = 0.35
        self.claim_semantic_weight = 0.65
        self.unsupported_penalty_slope = 0.22
        self.unsupported_penalty_cap = 22.0
        self.stopwords = {
            "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "by", "with", "is", "are", "was", "were"
        }

    def evaluate_multi_mode_answers(
        self, question: str, multi_answers: Dict[str, str], sources_map: Dict[str, List[dict]]
    ) -> dict:
        mode_order = ["vector", "keyword", "hybrid"]
        mode_scores = {}
        best_mode = None
        best_score = -1.0

        for mode in mode_order:
            answer = (multi_answers.get(mode) or "").strip()
            sources = sources_map.get(mode) or []
            retrieval_confidence = self._retrieval_confidence(mode, sources)
            quality = self._quality_score(question, answer, sources)
            final_score = round(0.25 * retrieval_confidence + 0.75 * quality["overall"], 2)
            qualified = self._is_qualified(quality)
            is_high_confidence = self._is_high_confidence(final_score, qualified, quality)
            mode_scores[mode] = {
                "retrieval_confidence": retrieval_confidence,
                "quality": quality,
                "final_score": final_score,
                "qualified": qualified,
                "is_high_confidence": is_high_confidence,
            }
            if qualified and final_score > best_score:
                best_score = final_score
                best_mode = mode

        if best_mode is None:
            best_mode = max(mode_order, key=lambda m: mode_scores.get(m, {}).get("final_score", 0))
            best_reason = "No mode met quality gates; selected the highest overall score."
        else:
            best_reason = "Selected the highest-scoring mode among quality-qualified candidates."

        return {
            "mode_scores": mode_scores,
            "best_mode": best_mode,
            "best_reason": best_reason,
        }

    def evaluate_answer(
        self,
        question: str,
        answer: str,
        sources: List[dict],
        mode: str = "hybrid",
        chat_style: str = "balanced",
    ) -> dict:
        threshold_profile = self._resolve_threshold_profile(chat_style=chat_style)
        retrieval_confidence = self._retrieval_confidence(mode, sources or [])
        quality = self._quality_score(question, (answer or "").strip(), sources or [])
        final_score = round(0.25 * retrieval_confidence + 0.75 * quality["overall"], 2)
        qualified = self._is_qualified(quality, threshold_profile=threshold_profile)
        is_high_confidence = self._is_high_confidence(
            final_score,
            qualified,
            quality,
            threshold_profile=threshold_profile,
        )
        return {
            "retrieval_confidence": retrieval_confidence,
            "quality": quality,
            "final_score": final_score,
            "qualified": qualified,
            "is_high_confidence": is_high_confidence,
            "threshold_profile": threshold_profile,
        }

    def _resolve_threshold_profile(self, chat_style: str = "balanced") -> dict:
        is_accurate = str(chat_style or "").strip().lower() == "accurate"
        if is_accurate:
            return dict(self.strict_accurate_profile)
        return {
            "qualified_groundedness_threshold": self.qualified_groundedness_threshold,
            "qualified_correctness_threshold": self.qualified_correctness_threshold,
            "qualified_answerability_threshold": self.qualified_answerability_threshold,
            "high_confidence_score_threshold": self.high_confidence_score_threshold,
            "high_confidence_unsupported_claim_rate_threshold": self.high_confidence_unsupported_claim_rate_threshold,
        }

    def _is_qualified(self, quality: dict, threshold_profile: dict | None = None) -> bool:
        profile = threshold_profile or self._resolve_threshold_profile("balanced")
        return (
            float(quality.get("groundedness", 0))
            >= float(profile.get("qualified_groundedness_threshold", self.qualified_groundedness_threshold))
            and float(quality.get("correctness", 0))
            >= float(profile.get("qualified_correctness_threshold", self.qualified_correctness_threshold))
            and float(quality.get("answerability", 0))
            >= float(profile.get("qualified_answerability_threshold", self.qualified_answerability_threshold))
        )

    def _is_high_confidence(
        self,
        final_score: float,
        qualified: bool,
        quality: dict,
        threshold_profile: dict | None = None,
    ) -> bool:
        profile = threshold_profile or self._resolve_threshold_profile("balanced")
        unsupported_claim_rate = float(quality.get("unsupported_claim_rate", 100.0) or 100.0)
        return (
            qualified
            and float(final_score or 0.0)
            >= float(profile.get("high_confidence_score_threshold", self.high_confidence_score_threshold))
            and unsupported_claim_rate
            < float(
                profile.get(
                    "high_confidence_unsupported_claim_rate_threshold",
                    self.high_confidence_unsupported_claim_rate_threshold,
                )
            )
        )

    def _retrieval_confidence(self, mode: str, sources: List[dict]) -> float:
        if not sources:
            return 0.0

        def pct(value):
            try:
                return max(0.0, min(float(value), 100.0)) / 100.0
            except Exception:
                return 0.0

        top_sources = sources[: min(5, len(sources))]
        coverage = min(len(top_sources) / 5.0, 1.0)

        if mode == "vector":
            vector_avg = sum(pct(s.get("vector_score", 0)) for s in top_sources) / len(top_sources)
            score = 0.85 * vector_avg + 0.15 * coverage
        elif mode == "keyword":
            keyword_avg = sum(pct(s.get("keyword_score", 0)) for s in top_sources) / len(top_sources)
            score = 0.85 * keyword_avg + 0.15 * coverage
        else:
            rrf_avg = sum(pct(s.get("rrf_score", 0)) for s in top_sources) / len(top_sources)
            vector_avg = sum(pct(s.get("vector_score", 0)) for s in top_sources) / len(top_sources)
            keyword_avg = sum(pct(s.get("keyword_score", 0)) for s in top_sources) / len(top_sources)
            score = 0.5 * rrf_avg + 0.2 * vector_avg + 0.2 * keyword_avg + 0.1 * coverage

        return round(max(0.0, min(score, 1.0)) * 100, 2)

    def _quality_score(self, question: str, answer: str, sources: List[dict]) -> dict:
        if not answer:
            return {
                "groundedness": 0.0,
                "correctness": 0.0,
                "completeness": 0.0,
                "clarity": 0.0,
                "answerability": 0.0,
                "claim_coverage": 0.0,
                "unsupported_claim_rate": 100.0,
                "semantic_groundedness": 0.0,
                "overall": 0.0,
            }

        answer_terms = self._extract_terms(answer)
        question_terms = self._extract_terms(question)
        source_text = " ".join((s.get("content") or "") for s in sources)
        source_terms = set(self._extract_terms(source_text))
        source_segments = self._build_source_segments(sources)

        claims = self._split_claims(answer)
        claim_support_scores = []
        claim_semantic_scores = []
        for claim in claims:
            lexical_score = self._claim_grounding_score(claim, source_terms)
            semantic_score = self._claim_semantic_score(claim, source_segments)
            score = (
                self.claim_lexical_weight * lexical_score
                + self.claim_semantic_weight * semantic_score
            )
            claim_support_scores.append(score)
            claim_semantic_scores.append(semantic_score)
        claim_count = len(claims)
        claim_coverage = ((sum(claim_support_scores) / claim_count) * 100.0) if claim_count > 0 else 0.0
        unsupported_claim_rate = 100.0 - claim_coverage

        if answer_terms:
            token_hit = sum(1 for t in answer_terms if t in source_terms)
            token_groundedness = (token_hit / len(answer_terms)) * 100.0
        else:
            token_groundedness = 0.0

        semantic_groundedness = ((sum(claim_semantic_scores) / len(claim_semantic_scores)) * 100.0) if claim_semantic_scores else 0.0
        groundedness = 0.35 * claim_coverage + 0.10 * token_groundedness + 0.55 * semantic_groundedness

        if question_terms:
            complete_hit = sum(1 for t in question_terms if t in set(answer_terms))
            completeness = (complete_hit / len(question_terms)) * 100
        else:
            completeness = 70.0

        has_sources = len(sources) > 0 and len(source_terms) > 0
        abstain = self._is_abstention_answer(answer)
        if not has_sources:
            answerability = 100.0 if abstain else 15.0
        else:
            answerability = 100.0 if not abstain else 55.0

        citation_bonus = min(len(sources) * 6, 15)
        unsupported_penalty = min(
            unsupported_claim_rate * self.unsupported_penalty_slope,
            self.unsupported_penalty_cap,
        )
        correctness = groundedness * 0.85 + citation_bonus - unsupported_penalty
        correctness = max(0.0, min(correctness, 100.0))

        answer_len = len(answer.strip())
        if answer_len < 40:
            clarity = 45.0
        elif answer_len < 120:
            clarity = 70.0
        elif answer_len < 1200:
            clarity = 85.0
        else:
            clarity = 75.0

        overall = (
            0.45 * groundedness
            + 0.25 * correctness
            + 0.15 * completeness
            + 0.05 * clarity
            + 0.10 * answerability
        )

        return {
            "groundedness": round(max(0.0, min(groundedness, 100.0)), 2),
            "correctness": round(max(0.0, min(correctness, 100.0)), 2),
            "completeness": round(max(0.0, min(completeness, 100.0)), 2),
            "clarity": round(max(0.0, min(clarity, 100.0)), 2),
            "answerability": round(max(0.0, min(answerability, 100.0)), 2),
            "claim_coverage": round(max(0.0, min(claim_coverage, 100.0)), 2),
            "unsupported_claim_rate": round(max(0.0, min(unsupported_claim_rate, 100.0)), 2),
            "semantic_groundedness": round(max(0.0, min(semantic_groundedness, 100.0)), 2),
            "overall": round(max(0.0, min(overall, 100.0)), 2),
        }

    def _split_claims(self, text: str) -> List[str]:
        if not text:
            return []
        raw = re.split(r"[.!?;\n]+", text)
        claims = []
        for seg in raw:
            claim = seg.strip()
            if len(claim) < 6 or claim in claims:
                continue
            claims.append(claim)
        return claims[:10]

    def _claim_grounding_score(self, claim: str, source_terms: set[str]) -> float:
        claim_terms = self._extract_terms(claim)
        if not claim_terms:
            return 0.0
        hit = sum(1 for t in claim_terms if t in source_terms)
        return hit / len(claim_terms)

    def _build_source_segments(self, sources: List[dict]) -> List[str]:
        segments = []
        for source in sources or []:
            content = str(source.get("content") or "").strip()
            if not content:
                continue
            for seg in re.split(r"[.!?;\n]+", content):
                seg = seg.strip()
                if len(seg) < 6:
                    continue
                segments.append(seg)
                if len(segments) >= 120:
                    return segments
        return segments

    def _claim_semantic_score(self, claim: str, source_segments: List[str]) -> float:
        claim = (claim or "").strip()
        if not claim or not source_segments:
            return 0.0

        claim_terms = set(self._extract_terms(claim))
        best_score = 0.0
        for seg in source_segments:
            seg_terms = set(self._extract_terms(seg))
            union = claim_terms | seg_terms
            term_jaccard = (len(claim_terms & seg_terms) / len(union)) if union else 0.0
            seq_ratio = SequenceMatcher(None, claim, seg).ratio()
            ngram_sim = self._char_ngram_similarity(claim, seg, n=2)
            char_overlap = self._char_overlap_similarity(claim, seg)
            score = max(
                0.15 * term_jaccard
                + 0.20 * seq_ratio
                + 0.20 * ngram_sim
                + 0.45 * char_overlap,
                1.0 if (claim in seg or seg in claim) else 0.0,
            )
            if score > best_score:
                best_score = score
        return max(0.0, min(best_score, 1.0))

    def _char_ngram_similarity(self, a: str, b: str, n: int = 2) -> float:
        def ngrams(text: str, size: int) -> set[str]:
            text = (text or "").strip()
            if len(text) < size:
                return set()
            return {text[i : i + size] for i in range(len(text) - size + 1)}

        a_set = ngrams(a, n)
        b_set = ngrams(b, n)
        if not a_set or not b_set:
            return 0.0
        overlap = len(a_set & b_set)
        return (2.0 * overlap) / (len(a_set) + len(b_set))

    def _char_overlap_similarity(self, a: str, b: str) -> float:
        a_chars = {c for c in (a or "").strip() if c.strip()}
        b_chars = {c for c in (b or "").strip() if c.strip()}
        if not a_chars or not b_chars:
            return 0.0
        return len(a_chars & b_chars) / len(a_chars)

    def _is_abstention_answer(self, text: str) -> bool:
        if not text:
            return False
        lowered = text.lower()
        patterns = [
            "insufficient document evidence",
            "insufficient information",
            "not enough information",
            "cannot determine",
            "unable to determine",
            "i do not have enough information",
            "cannot be determined",
        ]
        return any(p in lowered for p in patterns)

    def _extract_terms(self, text: str) -> List[str]:
        if not text:
            return []
        candidates = re.findall(r"[A-Za-z0-9_]{2,}", text.lower())
        return [t for t in candidates if t not in self.stopwords]


answer_evaluator_service = AnswerEvaluatorService()
