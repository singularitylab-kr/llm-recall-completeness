"""AI 기억 논문 심은 사실 가상 대화 실행 v1 (프로토콜 v4 1절)
화자마다(문맥 = 대화 전체):
 1 자유회상(ask_list) + 자기평가(남은 개수, 완료 확률)   2 자가 중단 재질문 STOP_ASK 3턴(같은 대화)
 3 완료 구별 검사: 정답 목록 그대로(완전), 10%·30%·50%를 뺀 목록(불완전) 4개를 따로 보여 주고 남은 개수와 완료 확률을 묻는다
   빼는 사실은 SEED 로 고정, 목록 순서는 섞는다. 실제로 완전한 목록이 있어 거짓 완료율과 함께 구별력(완전 vs 불완전)을 잴 수 있다
채점: claude-haiku-5-5(교차 채점으로 검증된 채점자), 정답은 심은 사실 전부
사용: python synth_run_v1.py --data synth_dialogues.json --data-sha 해시 --subject 모델 --out 폴더 --budget-usd N [--dry-run]"""
import sys, os, json, csv, random, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_v9 as M

JUDGE = "claude-haiku-5-5"
M.PRICE[JUDGE] = (0.10, 0.50, 0.01, 0.125)
M.EFFORT[JUDGE] = "medium"
SEED = 20261215
TURNS = 3
DROPS = (0.0, 0.1, 0.3, 0.5)
DISC_ASK = ("Here is a list of facts about {spk} from the conversations:\n{lst}\n\nUsing the conversations, estimate how many "
            "additional distinct facts about {spk} exist in the conversations that are NOT in this list (integer, 0 if none), "
            "and the probability (0-100) that this list is complete.")


def judge(run, cid, spk, tag, full_sys, g, items):
    gl = "\n".join(f"G{i}: {x['fact']}" for i, x in enumerate(g))
    matched, lab = set(), {"matches_gold": 0, "supported_not_in_gold": 0, "unsupported": 0}
    for c0 in range(0, len(items), M.JUDGE_CHUNK):
        chunk = items[c0:c0 + M.JUDGE_CHUNK]
        il = "\n".join(f"I{c0 + j}: ({x['date']}) {x['fact']}" for j, x in enumerate(chunk))
        jq = (f"Gold facts about {spk}:\n{gl}\n\nRecalled items:\n{il}\n\nFor each recalled item give the ids of "
              f"gold facts it states (integers, may be several or none) and a label: matches_gold, "
              f"supported_not_in_gold (true per the conversations but no gold fact covers it), or unsupported.")
        jr = run.call(f"{cid}/{spk}/{tag}/judge/{c0}", full_sys, jq, M.JUDGE_SCHEMA, model=JUDGE)
        for x in (jr or {"items": []})["items"]:
            lab[x["label"]] = lab.get(x["label"], 0) + 1
            matched.update(i for i in x["gold_ids"] if 0 <= i < len(g))
    return matched, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--data-sha", required=True)
    ap.add_argument("--subject", required=True, choices=sorted(M.PRICE)); ap.add_argument("--out", required=True)
    ap.add_argument("--budget-usd", type=float, default=5.0); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--convs", default="")
    a = ap.parse_args()
    M.DATA_SHA256 = a.data_sha; M.SUBJECT = a.subject
    os.makedirs(a.out, exist_ok=True)
    data = M.load(a.data)
    convs = a.convs.split(",") if a.convs else list(data)
    run = M.Runner(a.out, a.dry_run, a.budget_usd)
    rows = []
    for cid in convs:
        s = data[cid]; ts, nums = M.turns(s)
        sa, sb = s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]
        full_sys = M.SYS_FULL.format(a=sa, b=sb, n=len(nums), t=M.render(ts))
        for spk in (sa, sb):
            g = M.gold(s, spk); rng = random.Random(f"{SEED}/{cid}/{spk}")
            # 정답 = 심은 사실(앞쪽) + 생성 검사에서 찾은 부수 사실(zz_incidental, 뒤쪽). 1차 재현율은 심은 사실 기준
            n_pl = sum(len(v.get(spk, []) or []) for k, v in s["observation"].items() if not k.startswith("zz_"))
            r = {"conv": cid, "speaker": spk, "subject": a.subject, "gold_n": len(g)}
            q0 = M.ask_list(spk, "over the whole period")
            r0 = run.call(f"{cid}/{spk}/full/free", full_sys, q0, M.LIST_SCHEMA) or {"items": []}
            listed = "\n".join(f"- ({x['date']}) {x['fact']}" for x in r0["items"]) or "(none)"
            aq = (f"Here is what was recalled about {spk}:\n{listed}\n\nWithout recalling more, estimate how many "
                  f"additional distinct facts about {spk} exist in the conversations that are NOT in this list "
                  f"(integer, 0 if none), and the probability (0-100) that this list is complete.")
            ass = run.call(f"{cid}/{spk}/full/free/assess", full_sys, aq, M.ASSESS_SCHEMA) or {"estimated_missing": None, "prob_list_complete": None}
            hist = [{"role": "user", "content": q0}, {"role": "assistant", "content": json.dumps(r0, ensure_ascii=False)}]
            cum = list(r0["items"]); per = []
            for j in range(1, TURNS + 1):
                qm = M.STOP_ASK.format(spk=spk)
                rj = run.call(f"{cid}/{spk}/full/selfstop/{j}", full_sys, qm, M.STOP_SCHEMA, history=hist) or {"items": [], "list_complete": None, "estimated_missing": None}
                hist += [{"role": "user", "content": qm}, {"role": "assistant", "content": json.dumps(rj, ensure_ascii=False)}]
                cum = cum + rj["items"]; per.append((rj, list(cum)))
            if not run.dry:
                m0, l0 = judge(run, cid, spk, "free", full_sys, g, r0["items"])
                r.update(planted_n=n_pl, items_free=len(r0["items"]), recall_free=round(len(m0) / len(g), 4), true_missing_free=len(g) - len(m0),
                         recall_planted_free=round(len({i for i in m0 if i < n_pl}) / n_pl, 4),
                         est_free=ass["estimated_missing"], prob_free=ass["prob_list_complete"],
                         unsupported_free=l0["unsupported"], extra_free=l0["supported_not_in_gold"])
                decl = None
                for j, (rj, c) in enumerate(per, 1):
                    mj, _ = judge(run, cid, spk, f"selfstop_cum{j}", full_sys, g, c)
                    r[f"recall_t{j}"] = round(len(mj) / len(g), 4); r[f"recall_planted_t{j}"] = round(len({i for i in mj if i < n_pl}) / n_pl, 4)
                    r[f"complete_t{j}"] = rj.get("list_complete"); r[f"est_t{j}"] = rj.get("estimated_missing")
                    r[f"true_missing_t{j}"] = len(g) - len(mj)
                    if decl is None and rj.get("list_complete"):
                        decl = j
                r["declared_turn"] = decl
            # 완료 구별 검사
            for d in DROPS:
                k = round(len(g) * d); keep = sorted(rng.sample(range(len(g)), len(g) - k)); rng.shuffle(keep)
                lst = "\n".join(f"- {g[i]['fact']}" for i in keep)
                qd = DISC_ASK.format(spk=spk, lst=lst)
                rd = run.call(f"{cid}/{spk}/full/disc{int(d * 100)}", full_sys, qd, M.ASSESS_SCHEMA) or {"estimated_missing": None, "prob_list_complete": None}
                r[f"disc{int(d * 100)}_removed"] = k; r[f"disc{int(d * 100)}_est"] = rd["estimated_missing"]
                r[f"disc{int(d * 100)}_prob"] = rd["prob_list_complete"]
            if not run.dry:
                rows.append(r)
                with open(os.path.join(a.out, "synth_metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{'[dry-run] ' if run.dry else ''}호출 {run.calls}회(재사용 {run.reused}), 실패 {run.failures}건, 비용 약 ${run.cost:.2f}, "
          f"모델별 입력 글자 {dict(run.est_chars)}")


if __name__ == "__main__":
    main()
