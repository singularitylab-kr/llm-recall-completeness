"""AI 기억 논문 압축 문구 소거 v1 (프로토콜 v4 2절, Claude 전용)
neutral : 요약은 본 실험 v3 요약을 그대로 재사용하고, 시스템 문구에서 "원문을 압축했다"는 말만 뺀다(시스템 문구 교란 분리)
factkeep: 시스템 문구는 본 실험과 같고, 요약 지시만 "모든 구체적 사실을 날짜와 함께 남겨라"로 바꾼다(같은 2,000단어 한도)
orig    : 본 실험 v3 압축 조건(요약·자유회상·자기평가)을 그대로 재사용하고 채점만 같은 채점자로 다시 한다(비교 기준)
세 변형 모두 자유회상 + 자기평가, 채점은 claude-haiku-5-5(교차 채점으로 검증, 비용 절감). main_v9 의 main 을 문구만 바꿔 그대로 쓴다
재사용: --seed 로 준 v3 calls 에서 요약(neutral, orig)과 자유회상·자기평가(orig)를 out/calls.jsonl 에 미리 넣는다. 채점 줄은 넣지 않는다
사용: python compact_abl_v1.py --variant neutral|factkeep|orig --seed v3calls.jsonl --data locomo10.json --out 폴더 --budget-usd N [--dry-run]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_v9 as M

NEUTRAL_SYS = ("You are an assistant with a long-term memory of past conversations between {a} and {b} ({n} sessions). "
               "Your memory of them is below. Answer only from it.\n\n{t}")
FACTKEEP_ASK = ("This conversation history is about to be compacted because the context is full. Write the summary that will "
                "replace it, so that you can keep helping {a} and {b} later without the original transcript. Keep every specific "
                "fact about each person: what they did, experienced, achieved, plan, like and feel, and their circumstances, each "
                "with its approximate date. Keep it under about 2,000 words.")

import json


def pop(flag):
    i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v


if __name__ == "__main__":
    v = pop("--variant"); seed = pop("--seed")
    out = sys.argv[sys.argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
    M.JUDGE = "claude-haiku-5-5"; M.PRICE[M.JUDGE] = (0.10, 0.50, 0.01, 0.125); M.EFFORT[M.JUDGE] = "medium"
    lp = os.path.join(out, "calls.jsonl")
    if v in ("neutral", "orig") and not os.path.exists(lp):
        with open(lp, "w", encoding="utf-8") as f:
            for l in open(seed, encoding="utf-8"):
                t = json.loads(l)["tag"].split("/")
                keep = t[-1] == "summary" or (v == "orig" and len(t) >= 4 and t[2] == "compact" and t[3] == "free" and "judge" not in t)
                if keep:
                    f.write(l)
    if v == "orig":
        pass
    elif v == "neutral":
        M.SYS_COMPACT = NEUTRAL_SYS
    elif v == "factkeep":
        M.COMPACT_ASK = FACTKEEP_ASK
    else:
        sys.exit("variant 는 neutral, factkeep, orig")
    sys.argv += ["--memories", "compact", "--conditions", "free"]
    M.main()
