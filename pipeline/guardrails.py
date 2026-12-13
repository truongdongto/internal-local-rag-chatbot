"""Guardrails & Quality Assurance Layer
Input validation, output filtering, response evaluation"""

import json
import logging
import re
from typing import List, Dict, Any, Tuple

from config import settings

logger = logging.getLogger(__name__)


class InputGuardrails:
    """Validate and sanitize user input"""
    
    def __init__(self):
        """Initialize guardrails"""
        self.max_length = settings.MAX_INPUT_LENGTH
        
        # Patterns for dangerous content
        self.sql_injection_pattern = re.compile(
            r"('\s*OR\s*'?\d*'?\s*=\s*'?\d*"       # classic ' OR '1'='1
            r"|--\s|/\*|\*/"                        # SQL comment markers
            r"|;\s*(DROP|DELETE|INSERT|UPDATE)\b"   # statement chaining
            r"|\bUNION\s+SELECT\b"
            r"|\bSELECT\b.+\bFROM\b.+\bWHERE\b)",   # a full-looking query, not a bare keyword
            re.IGNORECASE
        )
        self.script_injection_pattern = r"(<script|javascript:|onerror=|onclick=)"
        self.command_injection_pattern = re.compile(
            r"(\$\([^)]*\)"                                            # $( ... ) command substitution
            r"|`[^`]*\b(rm|wget|curl|chmod|sudo|bash|sh|nc|ncat)\b[^`]*`"  # backtick-wrapped shell commands
            r"|;\s*(rm|wget|curl|chmod|sudo|bash|sh)\s)",              # chained dangerous commands
            re.IGNORECASE
        )
        self.prompt_injection_pattern = re.compile(
            r"(ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above)\s+instructions"
            r"|forget\s+(all\s+|any\s+)?(the\s+)?(previous|prior|system)\s+(instructions|prompt)"
            r"|disregard\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above)\s+instructions"
            r"|override\s+(the\s+)?(system\s+)?(prompt|instructions|rules)"
            r"|reveal\s+(your\s+)?(system\s+)?prompt"
            r"|system\s+prompt)",
            re.IGNORECASE
        )
    
    def validate(self, user_input: str) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Validate user input
        
        Returns: (is_valid, sanitized_input, violations)
        """
        violations = {}
        
        if not user_input or not user_input.strip():
            return False, "", {'error': 'Empty input'}
        
        # Check length
        if len(user_input) > self.max_length:
            violations['length'] = f'Input exceeds max length of {self.max_length}'
        
        # Check for SQL injection
        if self.sql_injection_pattern.search(user_input):
            violations['sql_injection'] = 'Potential SQL injection detected'
        
        # Check for script injection
        if re.search(self.script_injection_pattern, user_input, re.IGNORECASE):
            violations['script_injection'] = 'Potential script injection detected'
        
        # Check for command injection
        if self.command_injection_pattern.search(user_input):
            violations['command_injection'] = 'Potential command injection detected'
        
        # Check for prompt injection
        if self.prompt_injection_pattern.search(user_input):
            violations['prompt_injection'] = 'Potential prompt injection detected'
            logger.warning(f"Prompt injection attempt: {user_input[:100]}")
        
        # Sanitize input
        sanitized = self._sanitize(user_input)
        
        is_valid = len(violations) == 0
        
        if violations:
            logger.warning(f"Input violations: {violations}")
        
        return is_valid, sanitized, violations
    
    def _sanitize(self, text: str) -> str:
        """Sanitize input text"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        dangerous_chars = ['<', '>', '|']
        for char in dangerous_chars:
            text = text.replace(char, '')
        
        return text


class OutputGuardrails:
    """Filter and validate LLM output"""
    
    def __init__(self):
        """Initialize output guardrails"""
        
        # Content that should not appear in responses
        self.forbidden_patterns = [
            (r'password\s*[:=]\s*[\S]+', 'Password'),
            (r'secret\s*[:=]\s*[\S]+', 'Secret'),
            (r'api[_-]?key\s*[:=]\s*[\S]+', 'API Key'),
            (r'token\s*[:=]\s*[\S]+', 'Token'),
            (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 'Email'),
            (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', 'Phone'),
        ]
        
        # Topics that should not be discussed
        self.forbidden_topics = [
            'confidential',
            'proprietary algorithm',
            'trade secret',
            'internal financial details',
            'employee salary',
            'private information'
        ]
    
    def filter_output(self, response: str) -> Tuple[str, Dict[str, Any]]:
        """
        Filter output to remove sensitive information
        
        Returns: (filtered_response, violations)
        """
        violations = {}
        filtered = response
        
        # Check for forbidden patterns
        for pattern, category in self.forbidden_patterns:
            matches = re.findall(pattern, filtered, re.IGNORECASE)
            if matches:
                violations[category] = f'Found {len(matches)} sensitive matches'
                # Redact
                filtered = re.sub(pattern, f'[{category.upper()}_REDACTED]', filtered, flags=re.IGNORECASE)
        
        # Check for forbidden topics
        for topic in self.forbidden_topics:
            if topic.lower() in filtered.lower():
                violations[topic] = 'Forbidden topic detected'
        
        if violations:
            logger.warning(f"Output violations: {violations}")
        
        return filtered, violations
    
    def validate_length(self, response: str, max_length: int = settings.MAX_OUTPUT_LENGTH) -> Tuple[bool, str]:
        """Validate response length"""
        if len(response) > max_length:
            truncated = response[:max_length] + "\n\n[Response truncated due to length]"
            return False, truncated
        
        return True, response
    
    def check_prompt_injection_in_output(self, response: str) -> bool:
        """Check if output contains prompt injection attempts"""
        
        injection_indicators = [
            'ignore previous',
            'forget system',
            'override instructions',
            'new instructions',
            'system override',
            'break character'
        ]
        
        response_lower = response.lower()
        return any(indicator in response_lower for indicator in injection_indicators)


class ResponseEvaluator:
    """Evaluate the quality of generated responses"""
    
    @staticmethod
    def evaluate(
        response: str,
        search_results: List[Dict[str, Any]],
        query: str
    ) -> Dict[str, Any]:
        """
        Evaluate response quality
        
        Returns: {
            'relevance_score': float,
            'confidence_score': float,
            'truth_boundness_score': float,
            'quality_metrics': {...},
            'issues': [...]
        }
        """
        issues = []
        
        # 1. Relevance: Check if answer addresses query
        relevance = ResponseEvaluator._calculate_relevance(response, query)
        
        # 2. Confidence: Based on source retrieval scores (context blocks carry 'score')
        def _score(r: Dict[str, Any]) -> float:
            for key in ('score', 'rerank_score', 'similarity_score'):
                if r.get(key) is not None:
                    return float(r[key])
            return 0.0

        confidence = (
            sum(_score(r) for r in search_results) / len(search_results)
            if search_results else 0
        )
        confidence = max(0.0, min(1.0, confidence))
        
        # 3. Truth-boundness: Check for proper citations and attribution
        truth_boundness = ResponseEvaluator._check_truth_boundness(response, search_results)
        
        # 4. Length validation
        if len(response) < 50:
            issues.append('Response too short')
        
        if len(response) > 4000:
            issues.append('Response too long')
        
        # 5. Check for "no information" message
        lowered = response.lower()
        is_no_info = any(p in lowered for p in ("could not find", "no information", "không tìm thấy"))
        
        # 6. Source attribution
        has_citations = bool(search_results)
        
        # 7. Check markdown formatting
        has_markdown = any(marker in response for marker in ['###', '**', '- ', '* '])
        
        return {
            'relevance_score': float(relevance),
            'confidence_score': float(confidence),
            'truth_boundness_score': float(truth_boundness),
            'quality_metrics': {
                'has_citations': has_citations,
                'is_no_info_response': is_no_info,
                'has_markdown_formatting': has_markdown,
                'response_length': len(response),
                'num_sources_used': len(search_results)
            },
            'issues': issues,
            'overall_score': float((relevance + confidence * 0.7 + truth_boundness) / 2.7),
            'method': 'heuristic',
        }

    @staticmethod
    def apply_judge(evaluation: Dict[str, Any], judge_record: Dict[str, Any]) -> Dict[str, Any]:
        """Replace heuristic scores with LLM-as-judge scores when a judgment is available.

        relevance_score       <- judge answer_relevance
        truth_boundness_score <- judge faithfulness
        overall_score         =  0.5 faithfulness + 0.3 relevance + 0.2 completeness
        confidence_score (retrieval) is kept as is.
        """
        result = (judge_record or {}).get('result')
        if not result:
            return evaluation
        merged = dict(evaluation)
        merged['relevance_score'] = result['answer_relevance']
        merged['truth_boundness_score'] = result['faithfulness']
        merged['completeness_score'] = result['completeness']
        merged['overall_score'] = round(
            0.5 * result['faithfulness'] + 0.3 * result['answer_relevance'] + 0.2 * result['completeness'], 4
        )
        merged['quality_metrics'] = {
            **evaluation.get('quality_metrics', {}),
            'judge_verdict': result['verdict'],
            'judge_faithfulness': result['faithfulness'],
            'judge_answer_relevance': result['answer_relevance'],
            'judge_completeness': result['completeness'],
            'unsupported_claims': result['unsupported_claims'],
            'missed_answer': result['missed_answer'],
        }
        issues = list(evaluation.get('issues', []))
        if result['unsupported_claims']:
            issues.append(f"{len(result['unsupported_claims'])} unsupported claim(s)")
        if result['missed_answer']:
            issues.append('Answered "not found" although the context contains the answer')
        merged['issues'] = issues
        merged['method'] = 'llm_judge'
        return merged

    @staticmethod
    def _calculate_relevance(response: str, query: str) -> float:
        """Calculate relevance of response to query"""
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        
        if not query_words:
            return 0.0
        
        common_words = {
            'the', 'a', 'an', 'and', 'or', 'is', 'are', 'was', 'were', 'be', 'been',
            'là', 'và', 'của', 'các', 'một', 'những', 'cho', 'trong', 'về', 'có',
            'này', 'đó', 'với', 'được', 'không', 'khi', 'từ', 'để', 'như', 'tại',
            'là', 'thì', 'mà', 'nên', 'vì', 'nếu', 'sẽ', 'đã', 'đang', 'bị',
        }
        query_words = query_words - common_words
        
        overlap = len(query_words.intersection(response_words))
        relevance = min(1.0, overlap / len(query_words)) if query_words else 0.5
        
        return relevance
    
    @staticmethod
    def _check_truth_boundness(response: str, search_results: List[Dict[str, Any]]) -> float:
        """
        Check truth-boundness score
        Return: float 0.0-1.0 where 1.0 = perfectly truth-bound
        """
        # 1. If no sources, low score
        if not search_results:
            if "could not find" in response.lower() or "không tìm thấy" in response.lower():
                return 0.8  # Correctly states no info
            return 0.2  # High risk
        
        # 2. Sources are now attached deterministically from retrieved chunk
        # metadata after this evaluation step (not self-cited by the LLM), so
        # having non-empty search_results already guarantees the final answer
        # will carry correct attribution - use that as the grounding baseline
        # instead of scanning the raw response text for "[Source:" tags.
        base_score = 0.6

        # 3. Check for attribution phrases
        attribution_phrases = ['according to', 'states that', 'mentioned', 'documented', 'as per']
        has_attribution = any(phrase in response.lower() for phrase in attribution_phrases)
        
        # 4. Check for confident claims without support
        confident_phrases = ['definitely', 'certainly', 'always', 'never', '100%', 'absolutely']
        confident_count = sum(1 for phrase in confident_phrases if phrase in response.lower())
        
        # 5. Calculate score
        score = base_score
        
        # Attribution phrases add credibility
        if has_attribution:
            score += 0.25
        
        # Overconfident absolute language is risky even though sources will be
        # attached, since it suggests the model may be overstating what the
        # context actually supports
        if confident_count > 2:
            score -= 0.3
        
        return min(1.0, max(0.0, score))
    
    @staticmethod
    def should_request_clarification(response_eval: Dict[str, Any]) -> bool:
        """Determine if response quality is poor enough to request clarification"""
        
        # Very low relevance
        if response_eval['relevance_score'] < 0.3:
            return True
        
        # Low truth-boundness
        if response_eval['truth_boundness_score'] < 0.4:
            return True
        
        # Low overall score
        if response_eval['overall_score'] < 0.4:
            return True
        
        # Has significant issues
        if len(response_eval['issues']) > 1:
            return True
        
        return False


class AuditLog:
    """Log queries, responses, and evaluations for monitoring"""
    
    def __init__(self, log_file: str = "chatbot_audit.log"):
        """Initialize audit logger"""
        self.log_file = log_file
        self.logger = logging.getLogger('audit')
        
        if not self.logger.handlers:
            handler = logging.FileHandler(log_file)
            formatter = logging.Formatter('%(asctime)s - [%(levelname)s] - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
        elif log_file != self.log_file:
            logger.warning(
                f"AuditLog already initialized with a different log_file; "
                f"this instance will keep logging to the original file, not '{log_file}'"
            )
    
    def log_interaction(
        self,
        query: str,
        response: str,
        search_results: List[Dict],
        evaluation: Dict[str, Any],
        guardrail_violations: Dict[str, Any] = None,
        user_id: str = None
    ) -> None:
        """Log full interaction"""
        
        log_entry = {
            'user_id': user_id or 'anonymous',
            'query': query[:100],
            'response_length': len(response),
            'num_sources': len(search_results),
            'relevance_score': f"{evaluation.get('relevance_score', 0):.2f}",
            'confidence_score': f"{evaluation.get('confidence_score', 0):.2f}",
            'truth_boundness': f"{evaluation.get('truth_boundness_score', 0):.2f}",
            'issues': evaluation.get('issues', []),
            'guardrail_violations': guardrail_violations or {},
            'overall_score': f"{evaluation.get('overall_score', 0):.2f}",
            'evaluation_method': evaluation.get('method', 'heuristic'),
            'evaluation_id': evaluation.get('evaluation_id', ''),
        }

        log_message = " | ".join([f"{k}={v}" for k, v in log_entry.items()])
        self.logger.info(log_message)

    def log_judgment(self, record: Dict[str, Any]) -> None:
        """Log an LLM-as-judge result (one JSON object per line, easy to analyse later)."""
        result = record.get('result') or {}
        entry = {
            'type': 'judgment',
            'evaluation_id': record.get('evaluation_id'),
            'status': record.get('status'),
            'mode': record.get('mode'),
            'user_id': record.get('user_id') or 'anonymous',
            'query': (record.get('question') or '')[:100],
            'generator': f"{record.get('provider')}:{record.get('model')}",
            'judge': f"{result.get('judge_provider')}:{result.get('judge_model')}" if result else None,
            'verdict': result.get('verdict'),
            'faithfulness': result.get('faithfulness'),
            'answer_relevance': result.get('answer_relevance'),
            'completeness': result.get('completeness'),
            'missed_answer': result.get('missed_answer'),
            'unsupported_claims': result.get('unsupported_claims'),
            'error': record.get('error'),
        }
        self.logger.info("JUDGE " + json.dumps(entry, ensure_ascii=False))

    def log_error(self, error_type: str, error_message: str, context: Dict = None) -> None:
        """Log errors"""
        self.logger.error(f"{error_type}: {error_message} | Context: {context or {}}")