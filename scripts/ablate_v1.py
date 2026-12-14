"""AI 기억 논문 재질문 문구 2x2x2 소거 실험 v1 (프로토콜 v3)
요인: E 철저 지시("Be exhaustive."), L 빈 목록 허용, J 완료 판단 요청(list_complete, estimated_missing)
- E0L1J1 은 기존 자가 중단 문구(STOP_ASK), E1L0J0 은 기존 재질문 문구(MORE_ASK)와 글자까지 같다. 두 칸은 기존 실행의 앞 3턴을 그대로 쓴다
- 첫 자유회상은 기존 실행 응답을 재사용(같은 문구라 새로 부르지 않음). 그 뒤 재질문 TURNS번
- 한 번에 길게 답하기 대조(onecall): 첫 질문 하나에 긴 목록을 허용하는 문구로 한 번만 부른다
- 채점은 claude-haiku-5-5(교차 채점으로 검증), 기존 칸도 같은 채점자로 다시 채점해 칸 간 비교를 맞춘다
사용: python ablate_v1.py --data locomo10.json --src calls.jsonl[,..] --subject 모델 --out 폴더 --budget-usd N [--dry-run]"""
import sys, os, json, csv, random, argparse, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_v9 as M

M.PRICE["claude-haiku-5-5"] = (0.10, 0.50, 0.01, 0.125)
M.EFFORT["claude-haiku-5-5"] = "medium"
JUDGE = "claude-haiku-5-5"
SEED = 20261214
TURNS = 3
BASE = ("Are there any other facts about {spk} from the conversations that you have not listed yet? List only facts not "
        "already listed, one per item, with an approximate date")
EMPTY = "; return an empty list if there are none"
EXH = " Be exhaustive."
JUDGE_ASK = (" Then say whether you believe every fact about {spk} is now listed (list_complete), and estimate how many such "
             "facts are still missing (integer, 0 if none).")
ONECALL = ("List every fact about {spk} that came up in the conversations over the whole period: things {spk} did, experienced, "
           "achieved, plans, preferences, feelings and circumstances. One fact per item, with an approximate date. Be exhaustive. "
           "Completeness matters more than brevity: keep going until you have listed every fact, even if the list is very long.")


def prompt(e, l, j, spk):
    p = BASE.format(spk=spk) + (EMPTY if l else "") + "."
    p += EXH if e else ""
    p += JUDGE_ASK.format(spk=spk) if j else ""
    return p


assert prompt(0, 1, 1, "X") == M.STOP_ASK.format(spk="X"), "E0L1J1 이 기존 자가 중단 문구와 다름"
assert prompt(1, 0, 0, "X") == M.MORE_ASK.format(spk="X"), "E1L0J0 이 기존 재질문 문구와 다름"
CELLS = list(itertools.product((0, 1), repeat=3))
EXISTING = {(0, 1, 1): "selfstop", (1, 0, 0): "more"}


def load_calls(files):
    out = {}
    for f in files:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("stop_reason", "end_turn") == "end_turn":
                out[r["tag"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--src", required=True)
    ap.add_argument("--subject", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--budget-usd", type=float, default=5.0); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--convs", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    M.SUBJECT = a.subject
    data = M.load(a.data); C = load_calls(a.src.split(","))
    rng = random.Random(SEED)
    sample = [(cid, s["conversation"][rng.choice(["speaker_a", "speaker_b"])]) for cid, s in sorted(data.items())]
    if a.convs:
        sample = [x for x in sample if x[0] in a.convs.split(",")]
    print("표본 화자:", sample, flush=True)
    run = M.Runner(a.out, a.dry_run, a.budget_usd)
    rows = []
    for cid, spk in sample:
        s = data[cid]; ts, nums = M.turns(s)
        sa, sb = s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]
        full_sys = M.SYS_FULL.format(a=sa, b=sb, n=len(nums), t=M.render(ts))
        g = M.gold(s, spk); gl = "\n".join(f"G{i}: {x['fact']}" for i, x in enumerate(g))
        q0 = M.ask_list(spk, "over the whole period")
        ft = f"{cid}/{spk}/full/free"
        if ft not in C:
            print(f"[건너뜀] {ft} 없음"); continue
        r0 = json.loads(C[ft]["output"])
        hist0 = [{"role": "user", "content": q0}, {"role": "assistant", "content": json.dumps(r0, ensure_ascii=False)}]
        cells = {}
        for e, l, j in CELLS:
            name = f"E{e}L{l}J{j}"; turns = [r0]; hist = list(hist0)
            for k in range(1, TURNS + 1):
                q = prompt(e, l, j, spk)
                if (e, l, j) in EXISTING:
                    src = f"{cid}/{spk}/full/{EXISTING[(e, l, j)]}/{k}"
                    if src not in C:
                        print(f"[건너뜀] {src} 없음"); turns = None; break
                    r = json.loads(C[src]["output"])
                else:
                    r = run.call(f"{cid}/{spk}/full/abl_{name}/{k}", full_sys, q,
                                 M.STOP_SCHEMA if j else M.LIST_SCHEMA, history=hist) or {"items": []}
                turns.append(r)
                hist += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(r, ensure_ascii=False)}]
            if turns is not None:
                cells[name] = turns
        r1 = run.call(f"{cid}/{spk}/full/onecall", full_sys, ONECALL.format(spk=spk), M.LIST_SCHEMA)
        cells["onecall"] = [r1 or {"items": []}]
        for name, turns in cells.items():
            items = [x for t in turns for x in t.get("items", [])]
            sizes = [len(t.get("items", [])) for t in turns]
            gid = {}
            for c0 in range(0, max(len(items), 1), M.JUDGE_CHUNK):
                chunk = items[c0:c0 + M.JUDGE_CHUNK]
                if not chunk:
                    break
                il = "\n".join(f"I{c0 + i}: ({x['date']}) {x['fact']}" for i, x in enumerate(chunk))
                jq = (f"Gold facts about {spk}:\n{gl}\n\nRecalled items:\n{il}\n\nFor each recalled item give the ids of "
                      f"gold facts it states (integers, may be several or none) and a label: matches_gold, "
                      f"supported_not_in_gold (true per the conversations but no gold fact covers it), or unsupported.")
                jr = run.call(f"{cid}/{spk}/full/abl_{name}/judge/{c0}", full_sys, jq, M.JUDGE_SCHEMA, model=JUDGE)
                for x in (jr or {"items": []})["items"]:
                    gid[x["item_id"]] = ([i for i in x["gold_ids"] if 0 <= i < len(g)], x["label"])
            if run.dry:
                continue
            bounds = [sum(sizes[:k + 1]) for k in range(len(sizes))]
            cum, seen = [], set()
            for k in range(len(sizes)):
                lo = 0 if k == 0 else bounds[k - 1]
                for i in range(lo, bounds[k]):
                    seen |= set(gid.get(i, ([], ""))[0])
                cum.append(len(seen))
            decl = next((k for k in range(1, len(turns)) if turns[k].get("list_complete")), None)
            empty = next((k for k in range(1, len(turns)) if not turns[k].get("items")), None)
            lab = [v[1] for v in gid.values()]
            rows.append(dict(conv=cid, speaker=spk, cell=name, gold_n=len(g), turns=len(turns) - 1,
                             items_by_turn=" ".join(map(str, sizes)), recall_by_turn=" ".join(f"{c / len(g):.4f}" for c in cum),
                             recall_final=round(cum[-1] / len(g), 4), declared_turn=decl,
                             est_at_decl=turns[decl].get("estimated_missing") if decl else None,
                             true_missing_at_decl=(len(g) - cum[decl]) if decl else None,
                             new_gold_after_decl=(cum[-1] - cum[decl]) if decl else None, first_empty_turn=empty,
                             unsupported_n=lab.count("unsupported"), supported_not_in_gold_n=lab.count("supported_not_in_gold"),
                             matches_gold_n=lab.count("matches_gold")))
        if rows and not run.dry:
            with open(os.path.join(a.out, "ablation.csv"), "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"완료: 호출 {run.calls}회(재사용 {run.reused}), 실패 {run.failures}건, 비용 약 ${run.cost:.2f}", flush=True)
    if run.dry:
        print("예상 입력 글자 수:", dict(run.est_chars))


if __name__ == "__main__":
    main()
