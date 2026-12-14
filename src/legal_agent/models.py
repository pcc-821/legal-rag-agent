import json
import logging
import math
import re
import time
from collections import OrderedDict
from email.utils import parsedate_to_datetime
from threading import BoundedSemaphore, Lock
from types import UnionType
from typing import TypeVar, Union, get_args, get_origin

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from .config import Settings
from .domain import Encoder
from .performance import count, measure

T = TypeVar('T', bound=BaseModel)
logger = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    pass


class InvalidModelOutput(ModelUnavailable):
    pass


def _clean_task_rows(rows: list, *, scoped: bool) -> list:
    valid_kinds = {'statute', 'case', 'contract'}
    cleaned = []
    for idx, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            cleaned.append(row)
            continue
        item = dict(row)
        raw_id = item.get('issue_id')
        if not isinstance(raw_id, str) or not re.fullmatch(r'I[1-9][0-9]?', raw_id.strip()):
            id_keys = [k for k in list(item) if isinstance(k, str) and re.fullmatch(r'I[1-9][0-9]?', k)]
            if id_keys:
                key_id = id_keys[0]
                val = item.pop(key_id)
                item['issue_id'] = key_id
                if not item.get('issue') and isinstance(val, str) and val.strip():
                    item['issue'] = val.strip()
            else:
                item['issue_id'] = f'I{idx}'
        if isinstance(item.get('keywords'), list):
            item['keywords'] = ' '.join(str(x).strip() for x in item['keywords'] if str(x).strip())
        if not isinstance(item.get('issue'), str) or not item['issue'].strip():
            fallback_issue = item.get('request_span') or item.get('semantic') or item.get('keywords') or '法律争议焦点'
            item['issue'] = str(fallback_issue).strip()
        item['issue'] = item['issue'].strip()[:250]
        if not isinstance(item.get('semantic'), str) or not item['semantic'].strip():
            item['semantic'] = item['issue']
        item['semantic'] = item['semantic'].strip()[:450]
        if not isinstance(item.get('keywords'), str) or not item['keywords'].strip():
            item['keywords'] = item['issue']
        item['keywords'] = item['keywords'].strip()[:300]
        if isinstance(item.get('exact_ref'), str):
            item['exact_ref'] = item['exact_ref'].strip()[:160] or None
        raw_kinds = item.get('kinds') if isinstance(item.get('kinds'), list) else []
        raw_req = item.get('required_kinds') if isinstance(item.get('required_kinds'), list) else []
        kinds = [k for k in raw_kinds if k in valid_kinds]
        req = [k for k in raw_req if k in valid_kinds]
        for k in req:
            if k not in kinds:
                kinds.append(k)
        item['kinds'] = list(dict.fromkeys(kinds))[:3] or ['statute']
        item['required_kinds'] = list(dict.fromkeys(req))[:3]
        raw_refs = item.get('law_refs') if isinstance(item.get('law_refs'), list) else []
        cleaned_refs = []
        for ref in raw_refs:
            if isinstance(ref, (list, tuple)) and len(ref) >= 2 and all(isinstance(x, str) and x.strip() for x in ref[:2]):
                cleaned_refs.append((ref[0].strip(), ref[1].strip()))
        item['law_refs'] = cleaned_refs[:6]
        if item.get('rule_only') is None or (
            item.get('rule_only') and (item['kinds'] != ['statute'] or not item['law_refs'])
        ):
            item['rule_only'] = False
        if scoped:
            if item.get('request_span') is None:
                item['request_span'] = ''
            else:
                item['request_span'] = str(item['request_span']).strip()[:250]
            if item.get('scope') not in {'requested', 'duplicate', 'extension'}:
                item['scope'] = 'requested'
            if item.get('duplicate_of') == '':
                item['duplicate_of'] = None
        cleaned.append(item)
    return cleaned


def _coerce_parsed(payload, schema: type[BaseModel]):
    """Normalize harmless LLM enum synonyms and explicit nulls for defaulted fields before Pydantic validation."""
    if not isinstance(payload, dict):
        return payload
    name = schema.__name__
    data = dict(payload)
    if name == 'Judgment':
        decision_alias = {'supported': 'pass', 'approve': 'pass', 'approved': 'pass', 'conditional': 'pass'}
        if data.get('decision') in decision_alias:
            data['decision'] = decision_alias[data['decision']]
        for list_field in ('gaps', 'conflicts', 'patches', 'questions'):
            if data.get(list_field) is None:
                data[list_field] = []
        if isinstance(data.get('issues'), list):
            cleaned_issues = []
            for row in data['issues']:
                if not isinstance(row, dict):
                    cleaned_issues.append(row)
                    continue
                item = dict(row)
                for str_field in ('missing_fact', 'missing_authority'):
                    if item.get(str_field) is None:
                        item[str_field] = ''
                for list_field in ('evidence_ids', 'assumptions', 'answer_points'):
                    if item.get(list_field) is None:
                        item[list_field] = []
                if isinstance(item.get('answer_points'), list):
                    item['answer_points'] = [
                        pt for pt in item['answer_points']
                        if isinstance(pt, dict) and isinstance(pt.get('excerpt'), str) and len(pt['excerpt'].strip()) >= 12
                    ]
                cleaned_issues.append(item)
            data['issues'] = cleaned_issues
    elif name in {'Intent', 'TriagePlan'}:
        has_signal = bool(data.get('action') or data.get('goal') or data.get('tasks') or data.get('questions'))
        if has_signal:
            action_alias = {'search': 'plan', 'retrieve': 'plan', 'answer': 'plan', 'ask': 'clarify'}
            if data.get('action') in action_alias:
                data['action'] = action_alias[data['action']]
            elif not data.get('action') and name == 'TriagePlan' and data.get('tasks'):
                data['action'] = 'plan'
            jur = data.get('jurisdiction')
            if name == 'TriagePlan' and (
                not jur or str(jur).upper() in {'CN', 'PRC', 'CHINA', 'MAINLAND', '中国', '中国大陆'}
            ):
                data['jurisdiction'] = 'CN_MAINLAND'
        for list_field in ('facts', 'assumptions', 'questions'):
            if data.get(list_field) is None:
                data[list_field] = []
        if name == 'TriagePlan':
            if data.get('tasks') is None:
                data['tasks'] = []
            elif isinstance(data.get('tasks'), list):
                data['tasks'] = _clean_task_rows(data['tasks'], scoped=True)
            if has_signal:
                if not isinstance(data.get('goal'), str) or not data['goal'].strip():
                    followup_focus = data['followup'].get('focus') if isinstance(data.get('followup'), dict) else ''
                    first_task = data['tasks'][0] if data['tasks'] else {}
                    first_issue = (first_task.get('issue') or first_task.get('semantic')) if isinstance(first_task, dict) else ''
                    data['goal'] = str(followup_focus or first_issue or '中国大陆法律咨询').strip()[:1500]
                else:
                    data['goal'] = data['goal'].strip()[:1500]
    elif name == 'DocQueries':
        raw_queries = data.get('queries')
        if raw_queries is None:
            data['queries'] = []
        elif isinstance(raw_queries, list):
            data['queries'] = [str(item).strip()[:100] for item in raw_queries if isinstance(item, str) and item.strip()][:6]
    elif name == 'HydeExpansion':
        if data.get('laws') is None:
            data['laws'] = []
        elif isinstance(data.get('laws'), list):
            data['laws'] = [str(item).strip() for item in data['laws'] if item][:4]
        for str_field, limit in (('concepts', 300), ('hyde_article', 600)):
            val = data.get(str_field)
            if val is None:
                data[str_field] = ''
            elif isinstance(val, list):
                data[str_field] = ' '.join(str(x) for x in val if x)[:limit]
            elif isinstance(val, str) and len(val) > limit:
                data[str_field] = val[:limit]
    elif name in {'Plan', 'ConsultationPlan'} and isinstance(data.get('tasks'), list):
        data['tasks'] = _clean_task_rows(data['tasks'], scoped=name == 'ConsultationPlan')
    elif name in {'Draft', 'RuleDraft', 'RuleSetDraft'} and isinstance(data.get('claims'), list):
        cleaned_claims = []
        for row in data['claims']:
            if not isinstance(row, dict):
                cleaned_claims.append(row)
                continue
            item = dict(row)
            for list_field in ('fact_keys', 'assumptions'):
                if item.get(list_field) is None:
                    item[list_field] = []
            cleaned_claims.append(item)
        data['claims'] = cleaned_claims
    elif name in {'Audit', 'ConsultationAudit', 'RepairAudit'}:
        if isinstance(data.get('items'), list):
            data['items'] = [
                {**row, 'reason': '' if row.get('reason') is None else row['reason'],
                 **({'covered_point_ids': [] if row.get('covered_point_ids') is None else row['covered_point_ids']}
                    if name == 'RepairAudit' and 'covered_point_ids' in row else {})}
                if isinstance(row, dict) else row
                for row in data['items']
            ]
        if name in {'ConsultationAudit', 'RepairAudit'}:
            if data.get('coverage') is None:
                data['coverage'] = []
            elif isinstance(data.get('coverage'), list):
                data['coverage'] = [
                    {**row, 'missing_authority': '' if row.get('missing_authority') is None else row['missing_authority'],
                     'points': [] if row.get('points') is None else row['points']}
                    if isinstance(row, dict) else row
                    for row in data['coverage']
                ]
    return data


def _strip_extra_fields(payload, annotation):
    """Recursively drop undeclared LLM keys to prevent extra_forbidden rejects on strict Record models."""
    origin = get_origin(annotation)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        if not isinstance(payload, dict):
            return payload
        fields = annotation.model_fields
        return {key: _strip_extra_fields(value, fields[key].annotation) for key, value in payload.items() if key in fields}
    if origin in (list, tuple, set):
        args = get_args(annotation)
        if isinstance(payload, list) and args:
            return [_strip_extra_fields(item, args[0]) for item in payload]
        return payload
    if origin is dict:
        args = get_args(annotation)
        if isinstance(payload, dict) and len(args) == 2:
            return {key: _strip_extra_fields(value, args[1]) for key, value in payload.items()}
        return payload
    if origin in (Union, UnionType):
        if isinstance(payload, dict):
            for option in get_args(annotation):
                if isinstance(option, type) and issubclass(option, BaseModel):
                    return _strip_extra_fields(payload, option)
        elif isinstance(payload, list):
            for option in get_args(annotation):
                if get_origin(option) in (list, tuple, set):
                    return _strip_extra_fields(payload, option)
    return payload


def _is_instruction_embed_model(model_name: str) -> bool:
    return 'qwen3-embedding' in model_name.casefold()


def _format_embed_query(text: str, model_name: str, instruction: str) -> str:
    clean_inst = instruction.strip()
    if not clean_inst and _is_instruction_embed_model(model_name):
        clean_inst = '根据中国大陆法律咨询问题，检索直接适用的法律条文'
    if clean_inst and not text.startswith('Instruct:'):
        return f'Instruct: {clean_inst}\nQuery: {text}'
    return text


def _normalize_vector(vector: list[float], target_dim: int) -> list[float] | None:
    if not isinstance(vector, list) or len(vector) < target_dim:
        return None
    sliced = vector[:target_dim]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in sliced) or not any(sliced):
        return None
    if len(vector) > target_dim:
        norm = math.sqrt(sum(float(v) * float(v) for v in sliced))
        if norm <= 0:
            return None
        return [float(v) / norm for v in sliced]
    return [float(v) for v in sliced]


def _compact_schema(node):
    """Strip redundant Pydantic schema metadata (titles) to reduce prompt tokens."""
    if isinstance(node, dict):
        return {key: _compact_schema(value) for key, value in node.items() if key != 'title'}
    if isinstance(node, list):
        return [_compact_schema(item) for item in node]
    return node


def _dynamic_num_ctx(messages: list[dict], max_ctx: int, num_predict: int) -> int:
    input_chars = sum(len(message.get('content', '')) for message in messages)
    estimated_tokens = int(input_chars * 1.4) + num_predict + 1024
    rounded = ((estimated_tokens + 1023) // 1024) * 1024
    return min(max_ctx, max(4096, rounded))


class Models:
    def __init__(self, settings: Settings, http: httpx.Client, local_http: httpx.Client | None = None):
        self.settings = settings
        self.http = http
        self.local_http = local_http or http
        self._ollama_slots = BoundedSemaphore(settings.ollama_max_concurrency)
        self._retry_after: dict[tuple[str, str], float] = {}
        self._cooldown_lock = Lock()
        self._embed_cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._embed_cache_lock = Lock()
        self._rerank_cache: OrderedDict[tuple[str, str, tuple[str, ...]], list[tuple[int, float]]] = OrderedDict()
        self._rerank_cache_lock = Lock()

    @staticmethod
    def _is_temporary(error: ModelUnavailable) -> bool:
        cause = error.__cause__
        if isinstance(cause, (httpx.TimeoutException, httpx.NetworkError)):
            return True
        if not isinstance(cause, httpx.HTTPStatusError):
            return False
        response = cause.response
        if response.status_code in {502, 503, 504}:
            return True
        if response.status_code != 429:
            return False
        try:
            code = response.json().get('error', {}).get('code')
        except (ValueError, AttributeError):
            code = None
        return code is None or str(code) in {'1302', '1305', 'rate_limit_exceeded'}

    @staticmethod
    def _retry_delay(response: httpx.Response, default: float) -> float:
        value = response.headers.get('Retry-After')
        if value is None:
            return default
        try:
            delay = float(value)
        except ValueError:
            try:
                delay = parsedate_to_datetime(value).timestamp() - time.time()
            except (ValueError, OverflowError, OSError):
                return default
        return max(0, delay) if math.isfinite(delay) else default

    def _post(self, base, path, body, token: SecretStr | None = None, *, timeout=None, retry_capacity=False):
        headers = {}
        local = token is None
        if local:
            with measure('model.queue.local'):
                acquired = self._ollama_slots.acquire(timeout=self.settings.ollama_queue_timeout)
            if not acquired:
                count('model_error.LocalQueueTimeout')
                raise ModelUnavailable('本地模型繁忙，等待可用推理位置超时')
        else:
            secret = token.get_secret_value()
            if not secret:
                raise ModelUnavailable('模型 API 密钥未配置')
            headers['Authorization'] = 'Bearer ' + secret
        try:
            client = self.local_http if local else self.http
            url = base.rstrip('/') + path
            request_timeout = timeout or self.settings.model_timeout
            count('model_http.local' if local else 'model_http.cloud')
            try:
                response = client.post(url, json=body, headers=headers, timeout=request_timeout)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError):
                if not retry_capacity:
                    raise
                time.sleep(0.5)
                count('model_http.retry')
                response = client.post(url, json=body, headers=headers, timeout=request_timeout)
            if retry_capacity and response.status_code == 429:
                delay = self._retry_delay(response, 1)
                if 0 <= delay <= 2:
                    time.sleep(delay)
                    count('model_http.retry')
                    response = client.post(url, json=body, headers=headers, timeout=request_timeout)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
            count(f'model_error.{status or type(error).__name__}')
            raise ModelUnavailable(f'模型端点不可用（{path}, {status or type(error).__name__}）') from error
        finally:
            if local:
                self._ollama_slots.release()

    def _local_content(self, model: str, messages: list[dict], schema: dict, timeout: float, *,
                       context: int, num_predict: int = 3000) -> str:
        effective_ctx = _dynamic_num_ctx(messages, context, num_predict)
        body = {
            'model': model, 'messages': messages, 'stream': False, 'think': False, 'format': schema,
            'options': {'temperature': 0, 'num_ctx': effective_ctx, 'num_predict': num_predict},
        }
        if self.settings.ollama_keep_alive:
            body['keep_alive'] = self.settings.ollama_keep_alive
        result = self._post(self.settings.ollama_url, '/api/chat', body, timeout=timeout)
        try:
            if result.get('done_reason') not in (None, 'stop'):
                raise InvalidModelOutput('本地模型未完成结构化输出')
            return result['message']['content']
        except (KeyError, TypeError, AttributeError) as error:
            raise InvalidModelOutput('本地模型响应缺少结构化输出') from error

    @staticmethod
    def _parse(role: str, content, schema: type[T]) -> T:
        if not isinstance(content, str):
            raise InvalidModelOutput(f'{role} 模型缺少最终输出')
        content = re.sub(r'^\s*<think>.*?</think>', '', content, flags=re.S).strip()
        content = re.sub(r'^\x60{3}(?:json)?\s*(.*?)\s*\x60{3}$', r'\1', content, flags=re.S | re.I)
        try:
            return schema.model_validate_json(content)
        except ValidationError as error:
            candidate = content
            start, end = content.find('{'), content.rfind('}')
            if start != -1 and end > start:
                candidate = content[start:end + 1]
            try:
                parsed = json.loads(candidate)
                coerced = _coerce_parsed(parsed, schema)
                if isinstance(coerced, dict):
                    coerced = _strip_extra_fields(coerced, schema)
                return schema.model_validate(coerced)
            except (ValueError, ValidationError):
                pass
            logger.info('%s 的结构校验错误类型：%s', role,
                        ', '.join(sorted({item['type'] for item in error.errors(include_input=False)})))
            raise InvalidModelOutput(f'{role} 模型输出未通过结构校验') from error

    def _cooling(self, key: tuple[str, str]) -> bool:
        with self._cooldown_lock:
            return self._retry_after.get(key, 0) > time.monotonic()

    def _set_cooldown(self, key: tuple[str, str], error: ModelUnavailable) -> None:
        seconds = self.settings.zhipu_cooldown_seconds
        cause = error.__cause__
        if isinstance(cause, httpx.HTTPStatusError):
            seconds = max(seconds, self._retry_delay(cause.response, 0))
        with self._cooldown_lock:
            self._retry_after[key] = max(self._retry_after.get(key, 0), time.monotonic() + seconds)

    def _cloud_complete(self, role: str, system: str, user_content: str, shape: dict, schema: type[T]) -> T:
        cfg = self.settings
        reasoning = role in {'judge', 'audit', 'coverage'}
        is_audit = role in {'audit', 'coverage'}
        if is_audit:
            provider = cfg.audit_provider or cfg.judge_provider
            model = cfg.audit_model or cfg.judge_model
            thinking_budget = cfg.audit_thinking_budget if cfg.audit_thinking_budget is not None else cfg.judge_thinking_budget
        elif role == 'judge':
            provider = cfg.judge_provider
            model = cfg.judge_model
            thinking_budget = cfg.judge_thinking_budget
        elif role == 'answer':
            provider = cfg.answer_provider or cfg.light_provider
            model = cfg.answer_model
            thinking_budget = None
        elif role == 'hyde':
            provider = cfg.hyde_provider or cfg.answer_provider or cfg.light_provider
            model = cfg.hyde_model or cfg.answer_model or cfg.light_model
            thinking_budget = None
        else:
            provider = cfg.light_provider
            model = cfg.light_model
            thinking_budget = None
        silicon = provider == 'siliconflow'
        deepseek = provider == 'deepseek'
        deepseek_reasoner = deepseek and 'reasoner' in model
        fallback = (cfg.ollama_review_model or cfg.ollama_fallback_model) if reasoning else cfg.ollama_fallback_model
        can_fallback = bool(fallback) and (reasoning or role in {'query', 'triage', 'plan', 'route', 'rewrite', 'cypher', 'answer'})
        context = 24576 if reasoning else 16384 if role == 'answer' else 8192
        if role in {'hyde', 'doc2query'}:
            max_tokens = 384 if role == 'hyde' else 512
        elif role in {'query', 'route', 'cypher'}:
            max_tokens = 1024
        elif role in {'plan', 'triage', 'rewrite'}:
            max_tokens = 2048
        elif is_audit:
            max_tokens = min(4096, max(2048, (thinking_budget or 1024) + 1536))
        elif role == 'judge':
            max_tokens = min(6000, max(2560, (thinking_budget or 1024) + 2048))
        else:
            max_tokens = 3000
        if deepseek_reasoner:
            max_tokens = max(4096, max_tokens)

        use_strict_schema = silicon and cfg.siliconflow_strict_schema
        schema_hint = ('\n仅输出符合给定 JSON Schema 的一个 JSON 对象，不附带额外文字。'
                       if use_strict_schema else '\n严格按此 JSON Schema 输出一个对象：'
                       + json.dumps(_compact_schema(shape), ensure_ascii=False, separators=(',', ':')))
        cloud_messages = [
            {'role': 'system', 'content': system + schema_hint},
            {'role': 'user', 'content': user_content},
        ]
        local_messages = [
            {'role': 'system', 'content': system + '\n仅输出符合约束的一个 JSON 对象，不附带额外文字。'},
            {'role': 'user', 'content': user_content},
        ]
        count('model_input_chars.' + role, sum(len(message['content']) for message in cloud_messages))
        request = {
            'model': model, 'messages': cloud_messages,
            'max_tokens': max_tokens,
        }
        if not deepseek_reasoner:
            request['temperature'] = cfg.judge_temperature if reasoning else 0.1
        if not silicon:
            request['response_format'] = {'type': 'json_object'}
            if provider == 'zhipu' and model == 'glm-4.7-flash':
                enable_thinking = reasoning or (role == 'answer' and cfg.answer_thinking)
                request['thinking'] = {'type': 'enabled' if enable_thinking else 'disabled'}
        else:
            if use_strict_schema:
                request['response_format'] = {'type': 'json_schema', 'json_schema': {
                    'name': schema.__name__, 'schema': shape, 'strict': True,
                }}
            else:
                request['response_format'] = {'type': 'json_object'}
            is_thinking_model = any(tag in model for tag in ('DeepSeek-R1', 'QwQ', 'Thinking', 'GLM-Z1'))
            is_qwen3 = 'Qwen3' in model and not is_thinking_model
            if is_qwen3 and thinking_budget is None and not (role == 'answer' and cfg.answer_thinking):
                request['enable_thinking'] = False
            elif thinking_budget is not None and (is_thinking_model or is_qwen3):
                request['thinking_budget'] = thinking_budget
        base = cfg.siliconflow_base_url if silicon else (cfg.deepseek_base_url if deepseek else cfg.zhipu_base_url)
        token = cfg.siliconflow_api_key if silicon else (cfg.deepseek_api_key if deepseek else cfg.zhipu_api_key)
        cooldown_key = (base, model)
        timeout = cfg.judge_timeout if reasoning else (cfg.hyde_timeout if role == 'hyde' else cfg.model_timeout)
        if role in {'route', 'cypher'}:
            timeout = min(8, timeout)

        def cloud_request(*, retry_capacity=False):
            result = self._post(base, '/chat/completions', request, token, timeout=timeout,
                                retry_capacity=retry_capacity)
            try:
                choice = result['choices'][0]
                if choice.get('finish_reason') not in (None, 'stop'):
                    raise InvalidModelOutput(f'{role} 模型未完成结构化输出')
                content = choice['message']['content']
            except (KeyError, IndexError, TypeError, AttributeError) as error:
                raise InvalidModelOutput(f'{role} 模型响应缺少结构化输出') from error
            return self._parse(role, content, schema)

        try_cloud_after_fallback = can_fallback and self._cooling(cooldown_key)
        if try_cloud_after_fallback:
            reason = 'cooldown'
        else:
            try:
                return cloud_request(
                    retry_capacity=(not can_fallback and role in {'query', 'triage', 'plan', 'rewrite', 'answer'})
                    or provider == 'deepseek'
                )
            except ModelUnavailable as error:
                temporary = self._is_temporary(error)
                invalid = isinstance(error, InvalidModelOutput)
                if not can_fallback or not (reasoning or temporary or invalid):
                    raise
                if temporary or (reasoning and not invalid):
                    self._set_cooldown(cooldown_key, error)
                try_cloud_after_fallback = temporary
                reason = 'invalid_output' if invalid else 'temporary' if temporary else 'provider_unavailable'
                logger.info('%s 使用本地兜底：%s', role, error)
        count(f'model_fallback.{role}.{reason}')
        try:
            content = self._local_content(fallback, local_messages, shape,
                                          cfg.ollama_fallback_timeout, context=context,
                                          num_predict=min(3000, max_tokens))
            return self._parse(role, content, schema)
        except ModelUnavailable:
            if not try_cloud_after_fallback or self._cooling(cooldown_key):
                raise
            count(f'model_cloud_recovery.{role}')
            try:
                return cloud_request()
            except ModelUnavailable as error:
                if self._is_temporary(error):
                    self._set_cooldown(cooldown_key, error)
                raise

    def complete(self, role: str, system: str, data, schema: type[T]) -> T:
        cfg = self.settings
        shape = schema.model_json_schema()
        user_content = json.dumps(data, ensure_ascii=False, separators=(',', ':'), default=str)
        try:
            with measure('model.' + role):
                if role in {'extract', 'doc2query_local'}:
                    model_name = cfg.ollama_extract_model
                    context = 8192 if role == 'extract' else 4096
                    timeout = 180 if role == 'extract' else 60
                    num_predict = 3000 if role == 'extract' else 512
                    messages = [
                        {'role': 'system', 'content': system + '\n仅输出符合约束的一个 JSON 对象，不附带额外文字。'},
                        {'role': 'user', 'content': user_content},
                    ]
                    count('model_input_chars.' + role, sum(len(message['content']) for message in messages))
                    content = self._local_content(model_name, messages, shape, timeout,
                                                  context=context, num_predict=num_predict)
                    return self._parse(role, content, schema)
                return self._cloud_complete(role, system, user_content, shape, schema)
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ModelUnavailable(f'{role} 模型输出未通过结构校验') from error

    def complete_text(
        self,
        role: str,
        system: str,
        data,
        *,
        on_delta=None,
        max_tokens: int = 3072,
    ) -> str:
        """Complete a free-form Markdown/text response for a reasoning/advisory role without JSON schema forcing."""
        cfg = self.settings
        user_content = json.dumps(data, ensure_ascii=False, separators=(',', ':'), default=str)
        if role == 'advisory':
            provider = cfg.advisory_provider or cfg.answer_provider or cfg.light_provider
            model = cfg.advisory_model or cfg.answer_model
            timeout = cfg.advisory_timeout
        else:
            provider = cfg.answer_provider or cfg.light_provider
            model = cfg.answer_model
            timeout = cfg.model_timeout
        silicon = provider == 'siliconflow'
        deepseek = provider == 'deepseek'
        deepseek_reasoner = deepseek and 'reasoner' in model
        messages = [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user_content},
        ]
        request = {
            'model': model,
            'messages': messages,
            'max_tokens': max_tokens,
        }
        if not deepseek_reasoner:
            request['temperature'] = 0.2
        if provider == 'zhipu' and model == 'glm-4.7-flash':
            request['thinking'] = {'type': 'disabled'}
        elif silicon:
            is_thinking_model = any(tag in model for tag in ('DeepSeek-R1', 'QwQ', 'Thinking', 'GLM-Z1'))
            is_qwen3 = 'Qwen3' in model and not is_thinking_model
            if is_qwen3:
                request['enable_thinking'] = False
        base = cfg.siliconflow_base_url if silicon else (cfg.deepseek_base_url if deepseek else cfg.zhipu_base_url)
        token = cfg.siliconflow_api_key if silicon else (cfg.deepseek_api_key if deepseek else cfg.zhipu_api_key)
        cooldown_key = (base, model)
        fallback = cfg.ollama_fallback_model
        can_fallback = bool(fallback)

        def strip_think(text: str) -> str:
            return re.sub(r'^\s*<think>.*?</think>', '', text, flags=re.S).strip()

        def cloud_text() -> str:
            secret = token.get_secret_value()
            if not secret:
                raise ModelUnavailable('模型 API 密钥未配置')
            headers = {'Authorization': 'Bearer ' + secret}
            url = base.rstrip('/') + '/chat/completions'
            stream_req = {**request, 'stream': True}
            stream_timeout = httpx.Timeout(connect=10.0, read=timeout, write=15.0, pool=10.0)

            def attempt(*, retry_429: bool = True) -> str:
                count('model_http.cloud')
                try:
                    with self.http.stream('POST', url, json=stream_req, headers=headers, timeout=stream_timeout) as response:
                        if retry_429 and response.status_code == 429:
                            delay = self._retry_delay(response, 1)
                            if 0 <= delay <= 2:
                                time.sleep(delay)
                                count('model_http.retry')
                                return attempt(retry_429=False)
                        response.raise_for_status()
                        ctype = response.headers.get('content-type', '')
                        if 'text/event-stream' in ctype:
                            chunks: list[str] = []
                            head_buf = ''
                            in_head = on_delta is not None
                            in_think = False

                            def _emit(piece: str) -> None:
                                if not piece or on_delta is None:
                                    return
                                try:
                                    on_delta(piece)
                                except Exception:
                                    pass

                            for line in response.iter_lines():
                                if not line.startswith('data:'):
                                    continue
                                data_str = line[5:].strip()
                                if not data_str or data_str == '[DONE]':
                                    continue
                                chunk = json.loads(data_str)
                                choices = chunk.get('choices') or []
                                if choices:
                                    delta = choices[0].get('delta', {}).get('content')
                                    if isinstance(delta, str) and delta:
                                        chunks.append(delta)
                                        if not in_head:
                                            _emit(delta)
                                        else:
                                            head_buf += delta
                                            stripped = head_buf.lstrip()
                                            if in_think:
                                                end_idx = stripped.find('</think>')
                                                if end_idx != -1:
                                                    tail = stripped[end_idx + 8:].lstrip()
                                                    in_head = False
                                                    in_think = False
                                                    _emit(tail)
                                            elif stripped.startswith('<think>'):
                                                in_think = True
                                                end_idx = stripped.find('</think>')
                                                if end_idx != -1:
                                                    tail = stripped[end_idx + 8:].lstrip()
                                                    in_head = False
                                                    in_think = False
                                                    _emit(tail)
                                            elif not '<think>'.startswith(stripped):
                                                in_head = False
                                                _emit(head_buf)
                            if in_head and not in_think and head_buf:
                                _emit(head_buf)
                            content = ''.join(chunks)
                        else:
                            payload = json.loads(response.read().decode('utf-8'))
                            content = payload['choices'][0]['message']['content']
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as error:
                    if retry_429 and not locals().get('chunks'):
                        time.sleep(0.5)
                        count('model_http.retry')
                        return attempt(retry_429=False)
                    status = None
                    count(f'model_error.{type(error).__name__}')
                    raise ModelUnavailable(f'模型端点不可用（/chat/completions, {type(error).__name__}）') from error
                except (httpx.HTTPError, ValueError) as error:
                    status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                    count(f'model_error.{status or type(error).__name__}')
                    raise ModelUnavailable(f'模型端点不可用（/chat/completions, {status or type(error).__name__}）') from error
                except (KeyError, IndexError, TypeError, AttributeError) as error:
                    raise InvalidModelOutput(f'{role} 模型缺少文本输出') from error
                if not isinstance(content, str) or not content.strip():
                    raise InvalidModelOutput(f'{role} 模型输出为空')
                return strip_think(content)

            return attempt()

        with measure('model.' + role):
            count('model_input_chars.' + role, sum(len(message['content']) for message in messages))
            if not (can_fallback and self._cooling(cooldown_key)):
                try:
                    return cloud_text()
                except ModelUnavailable as error:
                    if not can_fallback or not (self._is_temporary(error) or isinstance(error, InvalidModelOutput)):
                        raise
                    if isinstance(error.__cause__, httpx.HTTPStatusError) and self._is_temporary(error):
                        self._set_cooldown(cooldown_key, error)
                    count(f'model_fallback.{role}.temporary')
                    logger.info('%s 文本生成使用本地兜底：%s', role, error)
            body = {
                'model': fallback,
                'messages': messages,
                'stream': False,
                'think': False,
                'options': {'temperature': 0.2, 'num_ctx': _dynamic_num_ctx(messages, 16384, 3072), 'num_predict': 3072},
            }
            if cfg.ollama_keep_alive:
                body['keep_alive'] = cfg.ollama_keep_alive
            result = self._post(cfg.ollama_url, '/api/chat', body, timeout=cfg.ollama_fallback_timeout)
            try:
                content = result['message']['content']
            except (KeyError, TypeError, AttributeError) as error:
                raise InvalidModelOutput(f'{role} 本地模型缺少文本输出') from error
            if not isinstance(content, str) or not content.strip():
                raise InvalidModelOutput(f'{role} 本地模型输出为空')
            return strip_think(content)

    def encoder_key(self, encoder: Encoder) -> str:
        cfg = self.settings
        model = cfg.ollama_embed_model if encoder == 'local' else cfg.siliconflow_embed_model
        return f'{encoder}:{model}'

    def embed_queries(self, texts: list[str], encoder: Encoder) -> list[list[float]]:
        return self.embed(texts, encoder, is_query=True)

    def rerank(self, query: str, documents: list[str], *, top_n: int | None = None) -> list[tuple[int, float]]:
        """Score candidate passages with the configured SiliconFlow cross-encoder reranker."""
        if not documents or not query.strip():
            return []
        cfg = self.settings
        n = min(len(documents), top_n or cfg.reranker_top_k or len(documents))
        cache_key = (cfg.reranker_model, query, tuple(documents))
        if cfg.reranker_cache_size > 0:
            with self._rerank_cache_lock:
                cached = self._rerank_cache.get(cache_key)
                if cached is not None:
                    self._rerank_cache.move_to_end(cache_key)
                    count('retrieval.rerank.cache_hit')
                    return cached[:n]
        try:
            with measure('retrieval.rerank'):
                result = self._post(
                    cfg.siliconflow_base_url,
                    '/rerank',
                    {'model': cfg.reranker_model, 'query': query, 'documents': documents, 'top_n': len(documents)},
                    cfg.siliconflow_api_key,
                    timeout=cfg.reranker_timeout,
                    retry_capacity=True,
                )
            raw_results = result['results']
            ranked = sorted(
                ((int(item['index']), float(item['relevance_score']))
                 for item in raw_results if 0 <= int(item['index']) < len(documents)),
                key=lambda pair: (-pair[1], pair[0]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ModelUnavailable('重排响应格式无效') from error
        if cfg.reranker_cache_size > 0 and ranked:
            with self._rerank_cache_lock:
                self._rerank_cache[cache_key] = ranked
                self._rerank_cache.move_to_end(cache_key)
                while len(self._rerank_cache) > cfg.reranker_cache_size:
                    self._rerank_cache.popitem(last=False)
        return ranked[:n]

    def embed(self, texts: list[str], encoder: Encoder, *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        cfg = self.settings
        model_name = cfg.ollama_embed_model if encoder == 'local' else cfg.siliconflow_embed_model
        key_prefix = ('q:' if is_query else 'd:') + self.encoder_key(encoder)
        use_cache = cfg.embed_cache_size > 0
        cached: dict[str, list[float]] = {}
        missing: list[str] = []
        if use_cache:
            with self._embed_cache_lock:
                for text in texts:
                    cache_key = (key_prefix, text)
                    if cache_key in self._embed_cache:
                        self._embed_cache.move_to_end(cache_key)
                        cached[text] = self._embed_cache[cache_key]
                    elif text not in cached and text not in missing:
                        missing.append(text)
            if cached:
                count('embedding.cache_hit', sum(1 for text in texts if text in cached))
        else:
            missing = list(dict.fromkeys(texts))
        if not missing:
            return [cached[text] for text in texts]
        payload_inputs = [
            _format_embed_query(text, model_name, cfg.embed_query_instruction)
            for text in missing
        ] if is_query else missing
        try:
            if encoder == 'local':
                body = {'model': cfg.ollama_embed_model, 'input': payload_inputs, 'truncate': False}
                if cfg.ollama_keep_alive:
                    body['keep_alive'] = cfg.ollama_keep_alive
                result = self._post(cfg.ollama_url, '/api/embed', body, timeout=cfg.ollama_embed_timeout)
                raw_vectors = result['embeddings']
            else:
                if not (cfg.enable_silicon_embed_fallback or cfg.primary_embed_provider == 'siliconflow'):
                    raise ModelUnavailable('硅基嵌入已关闭')
                body = {
                    'model': cfg.siliconflow_embed_model,
                    'input': payload_inputs,
                    'encoding_format': 'float',
                }
                if _is_instruction_embed_model(cfg.siliconflow_embed_model):
                    body['dimensions'] = cfg.embed_dimensions
                result = self._post(cfg.siliconflow_base_url, '/embeddings', body, cfg.siliconflow_api_key, timeout=12)
                indexed = sorted(result['data'], key=lambda item: item['index'])
                if [item['index'] for item in indexed] != list(range(len(missing))):
                    raise ModelUnavailable('硅基嵌入向量顺序无效')
                raw_vectors = [item['embedding'] for item in indexed]
            if len(raw_vectors) != len(missing):
                raise ModelUnavailable('嵌入数量无效')
            vectors: list[list[float]] = []
            for vec in raw_vectors:
                norm_vec = _normalize_vector(vec, cfg.embed_dimensions)
                if norm_vec is None:
                    raise ModelUnavailable('嵌入维度或数值无效')
                vectors.append(norm_vec)
            fresh = dict(zip(missing, vectors, strict=True))
            if use_cache:
                with self._embed_cache_lock:
                    for text, vec in fresh.items():
                        cache_key = (key_prefix, text)
                        self._embed_cache[cache_key] = vec
                        self._embed_cache.move_to_end(cache_key)
                    while len(self._embed_cache) > cfg.embed_cache_size:
                        self._embed_cache.popitem(last=False)
            return [cached[text] if text in cached else fresh[text] for text in texts]
        except (KeyError, TypeError, ValueError) as error:
            raise ModelUnavailable('嵌入响应格式无效') from error
