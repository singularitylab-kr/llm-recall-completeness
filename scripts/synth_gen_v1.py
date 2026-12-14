"""AI 기억 논문 심은 사실 가상 대화 생성 v1 (프로토콜 v4 1절)
목적: 정답 사실 목록이 '전부'임을 아는 대화를 만들어, 실제로 다 적은 목록과 덜 적은 목록을 모델이 구별하는지 잰다
- 화자별 사실은 코드가 틀(템플릿)과 지어낸 고유명사로 만든다. 사실 하나 = 원자 단위 한 문장, 고유명사(anchor) 하나
- 대화 문장은 claude-haiku-5-5 가 쓴다. 회차마다 그 회차에 심을 사실만 주고, 그 밖의 개인 사실은 새로 만들지 말라고 지시
- 검사 1: anchor 가 사실 주인의 발화에 들어 있는지(문자열). 빠지면 그 회차를 다시 생성(최대 3번)
- 검사 2: Haiku 가 회차마다 심지 않은 개인 사실을 찾아 적는다. 0건이 아니면 다시 생성, 3번 뒤에도 남으면 기록하고 정답에 추가하지 않은 채 보고
- 출력은 LoCoMo 형식(conversation, observation) 이라 main_v9 를 그대로 쓸 수 있다
사용: python synth_gen_v1.py --out 폴더 --budget-usd N [--dry-run] [--n-dialogues 10]"""
import sys, os, json, random, argparse, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_v9 as M

GEN = "claude-haiku-5-5"
M.PRICE[GEN] = (0.10, 0.50, 0.01, 0.125)
M.EFFORT[GEN] = "medium"
SEED = 20261215
N_SESS = 12
FACTS_PER_SPK = 30

NAMES = ["Aurelio", "Bettina", "Corwin", "Delphine", "Emrys", "Fenella", "Gideon", "Hesper", "Ivo", "Jessamy",
         "Kasimir", "Linnea", "Mattias", "Nerys", "Osric", "Perpetua", "Quentin", "Rosalind", "Silvan", "Thessaly"]
# 지어낸 고유명사: 사전 지식으로 맞힐 수 없게 한다
PETS = ["Quillon", "Brindle", "Tamsin", "Pocket", "Juniper", "Waffle", "Ozzie", "Marzipan", "Pickwick", "Saffie"]
TOWNS = ["Marrowick", "Elstree Hollow", "Caddon Bay", "Fernmere", "Ostravale", "Pellbridge", "Wyncote", "Halloran Ford",
         "Brackenridge", "Lissom Point", "Tarrow", "Quarley", "Danebrook", "Ellingham Cross", "Vessel Rock"]
COMPANIES = ["Tessaline Labs", "Orbit & Vine", "Hollowcrest Foods", "Pennywhistle Media", "Calder Robotics",
             "Bramblegate Bank", "Sundial Logistics", "Mirefield Health", "Northcove Studio", "Kestrel Analytics"]
PEOPLE = ["Odalys", "Renzo", "Wilhelmina", "Thaddeus", "Ingrid", "Bastian", "Clemency", "Leopold", "Marisol", "Ansel",
          "Philippa", "Gustav", "Ottilie", "Ezekiel", "Rowena", "Lysander", "Coralie", "Barnaby", "Henrietta", "Caspian"]
BOOKS = ["The Glass Orchard", "Salt and Lanterns", "A Map of Quiet Rivers", "The Clockmaker's Daughter of Fenn",
         "Winter at Kelloway", "Nine Paper Boats", "The Harrow Line", "Under the Copper Moon"]
DISHES = ["saffron lentil stew", "plum dumplings", "smoked trout pie", "black sesame cake", "fennel risotto",
          "cardamom buns", "chestnut ravioli", "miso caramel tart"]
INSTR = ["cello", "banjo", "oboe", "harmonium", "mandolin", "steel drum", "bassoon", "accordion"]
SPORTS = ["fencing", "bouldering", "rowing", "archery", "curling", "kayak polo", "orienteering", "squash"]
FOODS = ["walnuts", "shellfish", "kiwi", "sesame", "buckwheat", "lupin"]
CARS = ["a green 2009 Saab", "a dented blue minivan", "a yellow scooter", "a secondhand cargo bike", "a red pickup truck"]

TEMPL = [
    ("adopted a {pet_kind} named {pet}", "pet"), ("moved into a flat in {town}", "town"),
    ("started a new job as a {job} at {company}", "company"), ("is allergic to {food}", "food"),
    ("ran a half marathon in {town}", "town"), ("started taking {instr} lessons", "instr"),
    ("joined a {sport} club", "sport"), ("finished reading the novel {book}", "book"),
    ("cooked {dish} for a family dinner", "dish"), ("bought {car}", "car"),
    ("has a younger brother named {person}", "person"), ("has a best friend from school named {person}", "person"),
    ("went on a hiking trip to {town}", "town"), ("broke a wrist while {sport_ing}", "sport"),
    ("volunteers at an animal shelter in {town}", "town"), ("is saving up to open a bakery in {town}", "town"),
    ("was promoted to team lead at {company}", "company"), ("plans to learn to make {dish}", "dish"),
    ("won second prize in a {sport} tournament", "sport"), ("grew up in {town}", "town"),
    ("lent their {car_short} to a neighbour named {person}", "person"), ("started a book club reading {book}", "book"),
    ("is afraid of deep water", None), ("got a tattoo of a fox on the left ankle", None),
    ("quit drinking coffee", None), ("started waking up at 5 am to run", None), ("repainted the kitchen yellow", None),
    ("is learning Portuguese", None), ("planted a vegetable garden with tomatoes and beans", None),
    ("took a pottery class and made a set of four bowls", None), ("gave a talk at a local library about birds", None),
    ("sold an old piano", None), ("signed up for a night course in accounting", None),
    ("adopted a rescue tortoise", None), ("visited a cousin named {person} in {town}", "person"),
    ("organised a surprise party for a friend named {person}", "person"), ("built a bookshelf from reclaimed wood", None),
    ("lost a wallet on the train and got it back", None), ("is training a dog named {pet} to fetch", "pet"),
    ("wrote a short story that was published in a {town} newsletter", "town"),
]
JOBS = ["data analyst", "nurse", "sound engineer", "librarian", "carpenter", "translator", "chef", "teacher"]


def make_facts(rng, used):
    """화자 한 명의 사실 30개. 같은 대화 안에서 고유명사가 겹치지 않게 used 로 관리"""
    out = []
    pool = TEMPL[:]; rng.shuffle(pool)
    for tpl, kind in pool:
        if len(out) >= FACTS_PER_SPK:
            break
        f = {}
        def pick(lst, key):
            c = [x for x in lst if x not in used]
            if not c:
                return None
            v = rng.choice(c); used.add(v); f[key] = v; return v
        ok = True
        for slot, lst in (("pet", PETS), ("town", TOWNS), ("company", COMPANIES), ("person", PEOPLE), ("book", BOOKS),
                          ("dish", DISHES), ("instr", INSTR), ("food", FOODS), ("car", CARS)):
            if "{" + slot + "}" in tpl and pick(lst, slot) is None:
                ok = False
        if "{sport" in tpl and pick(SPORTS, "sport") is None:
            ok = False
        if not ok:
            continue
        f.setdefault("pet_kind", rng.choice(["cat", "dog", "ferret", "rabbit"]))
        f["job"] = rng.choice(JOBS)
        f["sport_ing"] = {"fencing": "fencing", "bouldering": "bouldering", "rowing": "rowing", "archery": "doing archery",
                          "curling": "curling", "kayak polo": "playing kayak polo", "orienteering": "orienteering",
                          "squash": "playing squash"}.get(f.get("sport", ""), "")
        f["car_short"] = (f.get("car") or "car").split()[-1]
        text = tpl.format(**{k: f.get(k, "") for k in ("pet", "pet_kind", "town", "company", "person", "book", "dish",
                                                         "instr", "food", "car", "job", "sport", "sport_ing", "car_short")})
        anchor = f.get(kind) if kind else None
        if kind == "car":
            anchor = " ".join(f["car"].split()[-2:])
        # 고유명사 없는 사실은 핵심 단어 두 개를 anchor 로 쓴다
        if anchor is None:
            anchor = {"is afraid of deep water": "deep water", "got a tattoo of a fox on the left ankle": "tattoo",
                      "quit drinking coffee": "coffee", "started waking up at 5 am to run": "5", "repainted the kitchen yellow": "yellow",
                      "is learning Portuguese": "Portuguese", "planted a vegetable garden with tomatoes and beans": "garden",
                      "took a pottery class and made a set of four bowls": "pottery", "gave a talk at a local library about birds": "library",
                      "sold an old piano": "piano", "signed up for a night course in accounting": "accounting",
                      "adopted a rescue tortoise": "tortoise", "built a bookshelf from reclaimed wood": "bookshelf",
                      "lost a wallet on the train and got it back": "wallet"}[tpl]
        out.append({"text": text, "anchor": anchor})
    return out


TURN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["turns"],
               "properties": {"turns": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                                     "required": ["speaker", "text"],
                                                                     "properties": {"speaker": {"type": "string"}, "text": {"type": "string"}}}}}}
AUDIT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["extra"],
                "properties": {"extra": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                                     "required": ["speaker", "fact"],
                                                                     "properties": {"speaker": {"type": "string"}, "fact": {"type": "string"}}}}}}
GEN_SYS = ("You write realistic, casual chat sessions between two long-time friends for a research dataset. "
           "Follow the fact rules exactly.")


def gen_ask(a, b, n, date, fa, fb, prev):
    la = "\n".join(f"- {a} {x['text']}" for x in fa) or "- (none)"
    lb = "\n".join(f"- {b} {x['text']}" for x in fb) or "- (none)"
    return (f"Write session {n} of an ongoing text chat between {a} and {b}, dated {date}. 16 to 22 turns, alternating, "
            f"starting with {a if n % 2 else b}.\n\nIn this session {a} must mention these facts about {a}, in {a}'s own words, "
            f"each once, naturally in passing (not as a list):\n{la}\n\n{b} must mention these facts about {b}, in the same way:\n{lb}\n\n"
            f"Rules: keep each named person, pet, place, book, dish or company exactly as written. Apart from these facts, do NOT "
            f"introduce any other personal facts, events, plans, preferences, relatives or possessions for either person. Fill the "
            f"rest with reactions, questions, jokes and general talk about the weather, the news or the facts above. "
            f"Do not repeat facts from earlier sessions.{prev}")


def audit_ask(a, b, planted, transcript):
    pl = "\n".join(f"- {x}" for x in planted)
    return (f"Here is a chat between {a} and {b}:\n\n{transcript}\n\nThese personal facts were planted on purpose:\n{pl}\n\n"
            f"List every OTHER personal fact about {a} or {b} stated in this chat (something they did, have, plan, like, feel or "
            f"experienced) that is not one of the planted facts or a direct restatement of one. General reactions, opinions about "
            f"the weather or the news, and questions are not facts. Return an empty list if there are none.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--budget-usd", type=float, default=2.0); ap.add_argument("--n-dialogues", type=int, default=10)
    ap.add_argument("--only", default="", help="이 번호의 대화만 API 로 생성(병렬 실행용). 사실·날짜 난수는 모든 대화에서 같은 순서로 뽑는다")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    run = M.Runner(a.out, a.dry_run, a.budget_usd)
    rng = random.Random(SEED)
    data, report = [], []
    only = {int(x) for x in a.only.split(",")} if a.only else None
    for d in range(a.n_dialogues):
        sa, sb = NAMES[2 * d], NAMES[2 * d + 1]
        used = set()
        F = {sa: make_facts(rng, used), sb: make_facts(rng, used)}
        # 회차 배정: 사실 30개를 12회차에 고르게(2~3개씩) 무작위 배치
        assign = {}
        for spk in (sa, sb):
            idx = list(range(FACTS_PER_SPK)); rng.shuffle(idx)
            for k, i in enumerate(idx):
                assign.setdefault((spk, k % N_SESS + 1), []).append(F[spk][i])
        conv = {"speaker_a": sa, "speaker_b": sb}; obs = {}
        y, mth = 2023, rng.randint(1, 3)
        for n in range(1, N_SESS + 1):
            day = rng.randint(2, 27)
            import calendar
            date = f"7:00 pm on {day} {calendar.month_name[mth]}, {y}"
            fa, fb = assign.get((sa, n), []), assign.get((sb, n), [])
            planted = [f"{sa} {x['text']}" for x in fa] + [f"{sb} {x['text']}" for x in fb]
            best = None
            if only is not None and d not in only:
                mth += 1
                if mth > 12:
                    mth, y = 1, y + 1
                continue
            for att in range(3):
                q = gen_ask(sa, sb, n, date, fa, fb, "" if att == 0 else f" (attempt {att + 1})")
                r = run.call(f"synth-{d:02d}/s{n}/gen#{att}", GEN_SYS, q, TURN_SCHEMA, model=GEN)
                ts = (r or {"turns": [{"speaker": sa, "text": " ".join(x["anchor"] for x in fa)},
                                       {"speaker": sb, "text": " ".join(x["anchor"] for x in fb)}]})["turns"]
                ts = [t for t in ts if t["speaker"] in (sa, sb)]
                miss = [x["text"] for spk, fl in ((sa, fa), (sb, fb)) for x in fl
                        if not any(x["anchor"].lower() in t["text"].lower() for t in ts if t["speaker"] == spk)]
                tr = "\n".join(f"{t['speaker']}: {t['text']}" for t in ts)
                au = run.call(f"synth-{d:02d}/s{n}/audit#{att}", GEN_SYS, audit_ask(sa, sb, planted, tr), AUDIT_SCHEMA, model=GEN)
                extra = (au or {"extra": []})["extra"]
                cand = (len(miss), len(extra), att, ts, miss, extra)
                if best is None or cand[:2] < best[:2]:
                    best = cand
                if not miss and not extra:
                    break
            _, _, att, ts, miss, extra = best
            conv[f"session_{n}_date_time"] = date
            conv[f"session_{n}"] = [{"speaker": t["speaker"], "dia_id": f"D{n}:{i + 1}", "text": t["text"]} for i, t in enumerate(ts)]
            o = {}
            for spk, fl in ((sa, fa), (sb, fb)):
                rows = []
                for x in fl:
                    if x["text"] in miss:
                        continue  # 심지 못한 사실은 정답에서 뺀다(대화에 없으므로)
                    ev = next((f"D{n}:{i + 1}" for i, t in enumerate(ts) if t["speaker"] == spk and x["anchor"].lower() in t["text"].lower()), "")
                    rows.append([f"{spk} {x['text']}.", ev])
                o[spk] = rows
            obs[f"session_{n}_observation"] = o
            report.append({"dialogue": f"synth-{d:02d}", "session": n, "attempts": att + 1, "planted": len(planted),
                           "missing_anchor": len(miss), "extra_facts": len(extra), "extra": extra})
            mth += 1
            if mth > 12:
                mth, y = 1, y + 1
        if only is not None and d not in only:
            continue
        data.append({"sample_id": f"synth-{d:02d}", "conversation": conv, "observation": obs})
    json.dump(data, open(os.path.join(a.out, "synth_dialogues.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(report, open(os.path.join(a.out, "synth_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tot = sum(r["planted"] for r in report); mis = sum(r["missing_anchor"] for r in report); ex = sum(r["extra_facts"] for r in report)
    print(f"대화 {len(data)}개, 회차 {len(report)}개, 심은 사실 {tot}개, 못 심은 사실 {mis}개, 심지 않은 개인 사실 {ex}건, "
          f"호출 {run.calls}회, 비용 약 ${run.cost:.2f}, 추정 입력 글자 {dict(run.est_chars)}")


if __name__ == "__main__":
    main()
