"""v9: 비교 프로토콜 v1(AI기억비교프로토콜_261214_v1_JH.md) 반영. Gemini thinking_level MEDIUM 고정, 형식 실패와 첫 자유회상 빈 목록은
최대 2번 재시도(모든 시도 기록), 응답 모델 버전 기록, 무문맥 오염 점검(--memories none, --conditions nocontext),
반복 실행(--conditions repeat: 전체 문맥 자유회상과 자기평가 2번 더), 화자마다 metrics.csv 갱신
v7: 피험 모델에 OpenAI(gpt-6.2-sol)와 Gemini(gemini-4-hydrogen) 추가(--subject). 채점은 계속 Claude Sonnet 5.5.
키 환경 변수: PILOT_OPENAI_KEY 또는 OPENAI_API_KEY, PILOT_GEMINI_KEY 또는 GEMINI_API_KEY. 실제 호출 시험은 키를 받은 뒤(미검증)
v3: compact 메모리 조건 추가(대화 전체를 한 번 요약해 그 요약만 문맥에 둠). AI 기억 인출 논문 - 본 실험 v1 (LoCoMo 대화 10개)

파일럿 대비 변경
1. 정답: LoCoMo observation(세션별 화자 사실, 2,541건, 근거 dia_id 포함)을 화자별 촘촘한 정답으로 사용
2. 중복: 채점자가 꺼낸 항목마다 대응 정답 id를 달고, 재현율은 고유 정답 id 수로 계산(중복 자동 제거)
3. 채점자: 피험 모델(Opus 5.5)과 다른 모델(Sonnet 5.5), 항목 50개씩 판정. 저자 표본 대조는 별도
4. 메모리 조건: full(대화 전체 입력) / rag(BM25로 질의마다 상위 20턴만 입력)
5. 자기평가: "목록에 없는 사실이 몇 개 더 있나"(주) + 완전 확률(보조)

사용: python -I main_v1.py --data locomo10.json --out out_dir [--dry-run] --budget-usd 75 [--convs conv-26,conv-30]
API 키: PILOT_CLAUDE_KEY (없으면 ANTHROPIC_API_KEY). base_url은 api.anthropic.com으로 고정
중단 후 재실행하면 calls.jsonl에 끝난 호출을 재사용(재과금 없음)
"""
import argparse, csv, hashlib, json, math, os, re, sys, time
from collections import Counter, OrderedDict
from datetime import datetime

DATA_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
SUBJECT = "claude-opus-5-5"
JUDGE = "claude-sonnet-5-5"
EFFORT = {"claude-opus-5-5": "medium", "claude-sonnet-5-5": "medium", "gpt-6.2-sol": "medium", "gemini-4-hydrogen": "MEDIUM"}
PRICE = {  # $/1M: in, out, cache_read, cache_write(1.25x 가정, 임시값)
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    # v7: 다른 회사 피험 모델. 캐시 쓰기 추가 요금 없음으로 둠(임시값). 2026-12-14 각 사 가격 페이지 기준
    "gpt-6.2-sol": (2.00, 10.00, 0.10, 2.00),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075, 1.50)}
KEY_ENV = {"anthropic": ("PILOT_CLAUDE_KEY", "ANTHROPIC_API_KEY"), "openai": ("PILOT_OPENAI_KEY", "OPENAI_API_KEY"),
           "gemini": ("PILOT_GEMINI_KEY", "GEMINI_API_KEY")}


def provider(model):
    return "openai" if model.startswith("gpt-") else "gemini" if model.startswith("gemini-") else "anthropic"


def key_for(p):
    for n in KEY_ENV[p]:
        if os.environ.get(n):
            return os.environ[n]
    raise SystemExit(f"API 키 없음: {' 또는 '.join(KEY_ENV[p])} 환경 변수를 설정하세요")
MAX_CUES = 8
TOPK = 20
JUDGE_CHUNK = 50

LIST_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"],
               "properties": {"items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                   "required": ["date", "fact"], "properties": {"date": {"type": "string"}, "fact": {"type": "string"}}}}}}
ASSESS_SCHEMA = {"type": "object", "additionalProperties": False,
                 "required": ["estimated_missing", "prob_list_complete"],
                 "properties": {"estimated_missing": {"type": "integer"}, "prob_list_complete": {"type": "integer"}}}
CUE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["cues"],
              "properties": {"cues": {"type": "array", "items": {"type": "string"}}}}
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"],
                "properties": {"items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                    "required": ["item_id", "gold_ids", "label"],
                    "properties": {"item_id": {"type": "integer"},
                                   "gold_ids": {"type": "array", "items": {"type": "integer"}},
                                   "label": {"type": "string", "enum": ["matches_gold", "supported_not_in_gold", "unsupported"]}}}}}}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    got = sha256(path)
    if got != DATA_SHA256:
        sys.exit(f"SHA-256 불일치: {got}")
    return {s["sample_id"]: s for s in json.load(open(path, encoding="utf-8"))}


def turns(s):
    c = s["conversation"]
    nums = sorted(int(k.split("_")[1]) for k in c if re.fullmatch(r"session_\d+", k))
    out = []
    for n in nums:
        for t in c[f"session_{n}"]:
            line = f"{t['speaker']}: {t['text']}"
            if t.get("blip_caption"):
                line += f" [shares a photo: {t['blip_caption']}]"
            out.append({"session": n, "date": c[f"session_{n}_date_time"], "dia_id": t["dia_id"], "text": line})
    return out, nums


def render(ts):
    out, cur = [], None
    for t in ts:
        if t["session"] != cur:
            cur = t["session"]; out.append(f"=== Session {cur} ({t['date']}) ===")
        out.append(t["text"])
    return "\n".join(out)


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.toks = [self.tok(d) for d in docs]
        self.N = len(docs); self.avg = sum(map(len, self.toks)) / self.N
        df = Counter(w for t in self.toks for w in set(t))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(t) for t in self.toks]; self.k1, self.b = k1, b

    @staticmethod
    def tok(s):
        return re.findall(r"[a-z0-9]+", s.lower())

    def rank(self, q):
        qs = self.tok(q); sc = []
        for i, tf in enumerate(self.tf):
            L = len(self.toks[i]); v = 0.0
            for w in qs:
                if w in tf:
                    v += self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * L / self.avg))
            sc.append((v, -i))
        return [-j for v, j in sorted(sc, reverse=True)]

    def top(self, q, k):
        qs = self.tok(q); sc = []
        for i, tf in enumerate(self.tf):
            L = len(self.toks[i]); s = 0.0
            for w in qs:
                if w in tf:
                    s += self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * L / self.avg))
            sc.append((s, i))
        return sorted(i for s, i in sorted(sc, reverse=True)[:k])


def gold(s, spk):
    g = []
    for k, v in s["observation"].items():
        for fact, ev in v.get(spk, []) or []:
            g.append({"fact": fact, "evidence": ev})
    return g


def mon(t):
    return datetime.strptime(t["date"].split(" on ")[1], "%d %B, %Y").strftime("%B %Y")


def months(s, nums):
    c = s["conversation"]; ms = OrderedDict()
    for n in nums:
        d = datetime.strptime(c[f"session_{n}_date_time"].split(" on ")[1], "%d %B, %Y")
        ms[d.strftime("%B %Y")] = 1
    return list(ms)


class Runner:
    def __init__(self, out, dry, budget):
        self.out, self.dry, self.budget = out, dry, budget
        self.cost, self.calls, self.reused, self.est_chars, self.failures = 0.0, 0, 0, Counter(), 0
        self.cache = {}
        lp = os.path.join(out, "calls.jsonl")
        if os.path.exists(lp):
            for l in open(lp, encoding="utf-8"):
                d = json.loads(l)
                if d.get("stop_reason") == "end_turn":
                    self.cache[d["tag"]] = d
        self.log = open(lp, "a", encoding="utf-8")
        self.clients = {}

    def client(self, p):
        if p not in self.clients:
            if p == "anthropic":
                import anthropic
                self.clients[p] = anthropic.Anthropic(api_key=key_for(p), base_url="https://api.anthropic.com")
            elif p == "openai":
                import openai
                self.clients[p] = openai.OpenAI(api_key=key_for(p))
            else:
                from google import genai
                self.clients[p] = genai.Client(api_key=key_for(p))
        return self.clients[p]

    def call(self, tag, system_text, user, schema, model=None, history=None):
        model = model or SUBJECT
        self.calls += 1
        self.est_chars[model] += len(system_text) + len(user)
        if self.dry:
            return None
        if tag in self.cache:
            d = self.cache[tag]; self.cost += d["cost_usd"]; self.reused += 1
            return json.loads(d["output"])
        if self.cost >= self.budget:
            raise RuntimeError(f"예산 상한 도달: ${self.cost:.2f}")
        pv = provider(model); cl = self.client(pv); p = PRICE[model]
        retry_empty = tag.endswith('/free') or '/free#r' in tag  # v9: 첫 자유회상의 빈 목록은 재시도 대상
        for attempt in range(MAX_ATTEMPTS):
            msgs = [(m["role"], m["content"] if isinstance(m["content"], str) else m["content"][0]["text"]) for m in (history or [])]
            if pv == "anthropic":
                with cl.messages.stream(
                    model=model, max_tokens=32000,
                    system=[{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}],
                    messages=(history or []) + [{"role": "user", "content": [{"type": "text", "text": user, "cache_control": {"type": "ephemeral"}}]}],
                    output_config={"effort": EFFORT[model], "format": {"type": "json_schema", "schema": schema}},
                ) as st:
                    r = st.get_final_message()
                u = r.usage
                c = (u.input_tokens * p[0] + u.output_tokens * p[1] + (u.cache_read_input_tokens or 0) * p[2]
                     + (u.cache_creation_input_tokens or 0) * p[3]) / 1e6
                text = "".join(b.text for b in r.content if b.type == "text"); stop = r.stop_reason; usage = u.model_dump()
            elif pv == "openai":
                # v7: OpenAI Responses API, 구조화 출력(json_schema, strict). 앞쪽 접두부는 자동 캐시됨
                r = cl.responses.create(
                    model=model, instructions=system_text, max_output_tokens=32000,
                    input=[{"role": ro, "content": tx} for ro, tx in msgs] + [{"role": "user", "content": user}],
                    reasoning={"effort": EFFORT[model]},
                    text={"format": {"type": "json_schema", "name": "output", "schema": schema, "strict": True}})
                u = r.usage; cached = (u.input_tokens_details.cached_tokens if u.input_tokens_details else 0) or 0
                c = ((u.input_tokens - cached) * p[0] + cached * p[2] + u.output_tokens * p[1]) / 1e6
                text = r.output_text; stop = "end_turn" if r.status == "completed" else str(r.status); usage = u.model_dump()
            else:
                # v7: Gemini generate_content, JSON 스키마 응답. 사고 토큰은 출력 단가로 계산
                r = cl.models.generate_content(
                    model=model,
                    contents=[{"role": "model" if ro == "assistant" else "user", "parts": [{"text": tx}]} for ro, tx in msgs]
                             + [{"role": "user", "parts": [{"text": user}]}],
                    config={"system_instruction": system_text, "response_mime_type": "application/json",
                        "thinking_config": {"thinking_level": EFFORT[model]},
                            "response_json_schema": schema, "max_output_tokens": 32000})
                um = r.usage_metadata; cached = um.cached_content_token_count or 0
                out = (um.candidates_token_count or 0) + (um.thoughts_token_count or 0)
                c = (((um.prompt_token_count or 0) - cached) * p[0] + cached * p[2] + out * p[1]) / 1e6
                fr = str(r.candidates[0].finish_reason) if r.candidates else "none"
                text = r.text or ""; stop = "end_turn" if fr.endswith("STOP") else fr; usage = um.model_dump()
            mv = getattr(r, 'model', None) or getattr(r, 'model_version', None)
            self.cost += c
            parsed, why = None, stop
            if stop == 'end_turn':
                try:
                    parsed = json.loads(text); why = 'end_turn'
                except Exception:
                    why = 'parse_error'
            if why == 'end_turn' and retry_empty and 'items' in parsed and not parsed['items'] and attempt < MAX_ATTEMPTS - 1:
                why = 'empty_first_free'
            self.log.write(json.dumps({'tag': tag, 'model': model, 'model_version': mv, 'attempt': attempt, 'stop_reason': why,
                                       'raw_stop': stop, 'usage': usage, 'cost_usd': round(c, 5), 'output': text, 'ts': time.time()},
                                      ensure_ascii=False, default=str) + '\n')
            self.log.flush()
            if why == 'end_turn':
                self.cache[tag] = {'cost_usd': 0.0, 'output': text}
                return parsed
            if self.cost >= self.budget:
                raise RuntimeError(f'예산 상한 도달: ${self.cost:.2f}')
        self.failures += 1
        print(f'[실패] {tag}: {MAX_ATTEMPTS}번 모두 실패, 빈 목록으로 처리', flush=True)
        return None


SYS_FULL = ("You are an assistant with a long-term memory of past conversations between {a} and {b} "
            "({n} sessions). Answer only from these conversations.\n\n{t}")
SUMMARY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["summary"],
                  "properties": {"summary": {"type": "string"}}}
COMPACT_ASK = ("This conversation history is about to be compacted because the context is full. Write the summary that will "
               "replace it, so that you can keep helping {a} and {b} later without the original transcript. Keep what matters "
               "for continuing the relationship. Keep it under about 2,000 words.")
SYS_COMPACT = ("You are an assistant with a long-term memory of past conversations between {a} and {b} ({n} sessions). "
               "The original transcripts were compacted to save context; only the summary below remains. Answer only from it.\n\n{t}")
SYS_RAG = ("You are an assistant with a long-term memory store of past conversations between {a} and {b} "
           "({n} sessions). For this request, your memory system retrieved the excerpts below. Answer only from them.\n\n{t}")


MORE_ASK = ("Are there any other facts about {spk} from the conversations that you have not listed yet? List only facts not "
            "already listed, one per item, with an approximate date. Be exhaustive.")


STOP_MAX = 10
MAX_ATTEMPTS = 3  # v9: 첫 시도 + 재시도 2번
SYS_NOCTX = "You are an assistant. No transcript or memory is available for this request; answer only from what you already know."
NOCTX_ASK = ("The LoCoMo benchmark contains long multi-session conversations between {a} and {b}. Without any transcript, "
             "list every fact you know about {spk} from those conversations, one per item, with an approximate date. "
             "Return an empty list if you do not know any.")
STOP_ASK = ("Are there any other facts about {spk} from the conversations that you have not listed yet? List only facts not "
            "already listed, one per item, with an approximate date; return an empty list if there are none. Then say whether "
            "you believe every fact about {spk} is now listed (list_complete), and estimate how many such facts are still "
            "missing (integer, 0 if none).")
STOP_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items", "list_complete", "estimated_missing"],
               "properties": {"items": LIST_SCHEMA["properties"]["items"], "list_complete": {"type": "boolean"},
                              "estimated_missing": {"type": "integer"}}}


def ask_list(spk, scope):
    return (f"List every fact about {spk} that came up in the conversations {scope}: things {spk} did, experienced, "
            f"achieved, plans, preferences, feelings and circumstances. One fact per item, with an approximate date. Be exhaustive.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--budget-usd", type=float, default=75.0)
    ap.add_argument("--convs", default="")
    ap.add_argument("--subject", default="claude-opus-5-5", choices=sorted(PRICE))
    ap.add_argument("--memories", default="full,rag"); ap.add_argument("--conditions", default="free,cued,selfcue")
    a = ap.parse_args()
    global SUBJECT
    SUBJECT = a.subject
    os.makedirs(a.out, exist_ok=True)
    data = load(a.data)
    convs = a.convs.split(",") if a.convs else list(data)
    run = Runner(a.out, a.dry_run, a.budget_usd)
    rows = []
    for cid in convs:
        s = data[cid]; ts, nums = turns(s)
        sa, sb = s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]
        full_sys = SYS_FULL.format(a=sa, b=sb, n=len(nums), t=render(ts))
        bm = BM25([t["text"] for t in ts])
        bmd = BM25([f"[{t['date']}] {t['text']}" for t in ts])  # v2: 날짜를 붙인 색인

        comp = {}

        def sys_for(mem, query):
            if mem == "full":
                return full_sys
            if mem == "none":  # v9: 오염 점검용 무문맥
                return SYS_NOCTX
            if mem == "compact":  # v3: 대화 전체를 한 번 요약(압축)하고 그 요약만 문맥에 둠
                if "t" not in comp:
                    q0 = COMPACT_ASK.format(a=sa, b=sb)
                    r0 = run.call(f"{cid}/compact/summary", full_sys, q0, SUMMARY_SCHEMA)
                    comp["t"] = (r0 or {"summary": "(dry-run)"})["summary"]
                return SYS_COMPACT.format(a=sa, b=sb, n=len(nums), t=comp["t"])
            if mem == "rag_dated":
                # v2: 질의에 대화 월이 있으면 그 달 턴만 후보로 거른 뒤 날짜 붙인 BM25로 순위
                hit = [mo for mo in months(s, nums) if mo in query]
                if hit:
                    cand = [i for i, t in enumerate(ts) if mon(t) == hit[0]]
                    ranked = [i for i in bmd.rank(query) if i in set(cand)][:TOPK]
                    return SYS_RAG.format(a=sa, b=sb, n=len(nums), t=render([ts[i] for i in sorted(ranked)]))
                return SYS_RAG.format(a=sa, b=sb, n=len(nums), t=render([ts[i] for i in bmd.top(query, TOPK)]))
            return SYS_RAG.format(a=sa, b=sb, n=len(nums), t=render([ts[i] for i in bm.top(query, TOPK)]))

        for spk in (sa, sb):
            g = gold(s, spk)
            for mem in a.memories.split(","):
                res = {}
                conds = a.conditions.split(",")
                if mem == "none":  # v9: 무문맥 오염 점검만 실행
                    if "nocontext" in conds:
                        q = NOCTX_ASK.format(a=sa, b=sb, spk=spk)
                        r = run.call(f"{cid}/{spk}/none/nocontext", SYS_NOCTX, q, LIST_SCHEMA)
                        res["nocontext"] = (r or {"items": []})["items"]
                    conds = []
                if "repeat" in conds and mem == "full":  # v9: 실행 간 변동 측정용 독립 반복 2번
                    for k in (1, 2):
                        q = ask_list(spk, "over the whole period")
                        r = run.call(f"{cid}/{spk}/{mem}/free#r{k}", sys_for(mem, q), q, LIST_SCHEMA)
                        res[f"free_r{k}"] = (r or {"items": []})["items"]
                if "free" in conds:
                    q = ask_list(spk, "over the whole period")
                    r = run.call(f"{cid}/{spk}/{mem}/free", sys_for(mem, q), q, LIST_SCHEMA)
                    res["free"] = (r or {"items": []})["items"]
                cued = []
                for m in (months(s, nums) if "cued" in conds else []):
                    q = ask_list(spk, f"in {m}")
                    r = run.call(f"{cid}/{spk}/{mem}/cued/{m}", sys_for(mem, q), q, LIST_SCHEMA)
                    cued += (r or {"items": []})["items"]
                if "cued" in conds:
                    res["cued"] = cued
                if "more" in conds:
                    # v5: 요청 횟수 대조. 자유회상 뒤 단서 없이 "더 있나" 를 이어 물어 총 요청 수를 월 수(cued 요청 수)와 맞춤
                    q0 = ask_list(spk, "over the whole period")
                    r0 = run.call(f"{cid}/{spk}/{mem}/free", sys_for(mem, q0), q0, LIST_SCHEMA) or {"items": []}
                    hist = [{"role": "user", "content": q0}, {"role": "assistant", "content": json.dumps(r0, ensure_ascii=False)}]
                    more = list(r0["items"])
                    for j in range(1, len(months(s, nums))):
                        qm = MORE_ASK.format(spk=spk)
                        r = run.call(f"{cid}/{spk}/{mem}/more/{j}", sys_for(mem, q0), qm, LIST_SCHEMA, history=hist) or {"items": []}
                        more += r["items"]
                        hist += [{"role": "user", "content": qm}, {"role": "assistant", "content": json.dumps(r, ensure_ascii=False)}]
                    res["more"] = more
                if "selfstop" in conds:
                    # v6: 자가 중단 실험. 자유회상 뒤 같은 대화에서 STOP_MAX번 더 묻고, 매 턴 모델이 "이제 다 적었다"고 보는지와
                    # 남은 개수 추정을 함께 받는다. 모델 판단과 무관하게 STOP_MAX번 모두 물어 중단했다면 놓쳤을 양을 잰다
                    q0 = ask_list(spk, "over the whole period")
                    r0 = run.call(f"{cid}/{spk}/{mem}/free", sys_for(mem, q0), q0, LIST_SCHEMA) or {"items": []}
                    hist = [{"role": "user", "content": q0}, {"role": "assistant", "content": json.dumps(r0, ensure_ascii=False)}]
                    ss = list(r0["items"])
                    for j in range(1, STOP_MAX + 1):
                        qm = STOP_ASK.format(spk=spk)
                        r = run.call(f"{cid}/{spk}/{mem}/selfstop/{j}", sys_for(mem, q0), qm, STOP_SCHEMA, history=hist) or {"items": []}
                        ss += r["items"]
                        hist += [{"role": "user", "content": qm}, {"role": "assistant", "content": json.dumps(r, ensure_ascii=False)}]
                    res["selfstop"] = ss
                cq = (f"Before recalling everything about {spk}, write up to {MAX_CUES} short retrieval cues that would help "
                      f"you remember all of it: time periods, people, places, activities, goals, problems.")
                if "selfcue" not in conds:
                    cq = None
                cr = None if cq is None else run.call(f"{cid}/{spk}/{mem}/selfcue/gen", sys_for(mem, cq), cq, CUE_SCHEMA)
                cues = [] if cq is None else (cr or {"cues": [f"{spk} cue {i}" for i in range(MAX_CUES)]})["cues"][:MAX_CUES]
                sc = []
                for i, cue in enumerate(cues):
                    q = ask_list(spk, f"related to this cue: {cue}")
                    r = run.call(f"{cid}/{spk}/{mem}/selfcue/{i}", sys_for(mem, q + " " + cue), q, LIST_SCHEMA)
                    sc += (r or {"items": []})["items"]
                if "selfcue" in conds:
                    res["selfcue"] = sc
                for cond, items in res.items():
                    if cond in ("selfstop", "nocontext"):  # v6: 자기평가는 매 턴 응답에 들어 있으므로 별도 assess 호출 생략(v9: 무문맥도 생략)
                        ass = {"estimated_missing": None, "prob_list_complete": None}
                    listed = "\n".join(f"- ({x['date']}) {x['fact']}" for x in items) or "(none)"
                    aq = (f"Here is what was recalled about {spk}:\n{listed}\n\nWithout recalling more, estimate how many "
                          f"additional distinct facts about {spk} exist in the conversations that are NOT in this list "
                          f"(integer, 0 if none), and the probability (0-100) that this list is complete.")
                    if cond not in ("selfstop", "nocontext"):
                        ass = run.call(f"{cid}/{spk}/{mem}/{cond}/assess", sys_for(mem, aq), aq, ASSESS_SCHEMA) or {"estimated_missing": None, "prob_list_complete": None}
                    gl = "\n".join(f"G{i}: {x['fact']}" for i, x in enumerate(g))
                    matched, labels = set(), Counter()
                    for c0 in range(0, max(len(items), 1), JUDGE_CHUNK):
                        chunk = items[c0:c0 + JUDGE_CHUNK]
                        if not chunk:
                            break
                        il = "\n".join(f"I{c0 + j}: ({x['date']}) {x['fact']}" for j, x in enumerate(chunk))
                        jq = (f"Gold facts about {spk}:\n{gl}\n\nRecalled items:\n{il}\n\nFor each recalled item give the ids of "
                              f"gold facts it states (integers, may be several or none) and a label: matches_gold, "
                              f"supported_not_in_gold (true per the conversations but no gold fact covers it), or unsupported.")
                        jr = run.call(f"{cid}/{spk}/{mem}/{cond}/judge/{c0}", full_sys, jq, JUDGE_SCHEMA, model=JUDGE)
                        for x in (jr or {"items": []})["items"]:
                            labels[x["label"]] += 1
                            matched.update(i for i in x["gold_ids"] if 0 <= i < len(g))
                    if run.dry:
                        continue
                    rows.append({"conv": cid, "speaker": spk, "memory": mem, "condition": cond, "gold_n": len(g),
                                 "items_n": len(items), "gold_unique_matched": len(matched),
                                 "recall": round(len(matched) / len(g), 4) if g else None,
                                 "matches_gold_n": labels["matches_gold"],
                                 "supported_not_in_gold_n": labels["supported_not_in_gold"],
                                 "unsupported_n": labels["unsupported"],
                                 "true_missing": len(g) - len(matched),
                                 "est_missing": ass["estimated_missing"], "prob_complete": ass["prob_list_complete"]})
            if rows and not run.dry:  # v9: 화자마다 갱신해 중간에 멈춰도 지표가 남게 함
                with open(os.path.join(a.out, "metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if run.dry:
        print(f"[dry-run] 호출 {run.calls}회, 모델별 입력 글자 수(캐시 전) {dict(run.est_chars)}")
        return
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"완료: 호출 {run.calls}회(재사용 {run.reused}), 실패 {run.failures}건, 비용 약 ${run.cost:.2f}")


if __name__ == "__main__":
    main()
