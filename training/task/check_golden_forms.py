"""N09 rule 4: no training text reuses a Golden Test synonym or phrasing form.
Flags (a) any Golden-only synonym form below, (b) the closest Golden item per training row (3-gram Jaccard),
(c) any shared word 4-gram with a Golden request. Usage: python check_golden_forms.py golden.jsonl train.jsonl"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_overlap import normalise, grams, jaccard
# Rule 4 (leader, 3 Dec): banned in training = Golden-only colloquial synonyms + Golden vagueness words + Golden unknown environments.
# Core Arabic class names (سبّاح، قارب، جت سكي/دراجة مائية، سترة نجاة، عوّامة، سيارة، شاحنة، حافلة/باص) are allowed.
SUBSTR = ["طراد", "ونيت", "كوستر", "شمندور", "دباب", "معدات الانقاذ", "الاجسام العائمه",   # leader's list
          "تريله", "المركبات"]                                                              # added: Golden slang / group word
WHOLE = ["عربيه", "العربيات", "عاليه", "جيده", "مضمونه", "النص", "الصحراء", "الجبال",          # leader's list
         "المرتفعه", "جمل", "طائرات", "الطائرات", "دراجه ناريه"]                               # added: Golden vagueness / invalid words
PREF = ("", "ال", "ب", "بال", "و", "وال", "لل")
def golden_forms(u):
    toks = u.split(); hits = [f for f in SUBSTR if f in u]
    for f in WHOLE:
        if " " in f: hits += [f] if f" {f} " in f" {u} " else []
        elif any(t in {p + f for p in PREF} for t in toks): hits.append(f)
    return hits
def words4(t):
    w = t.split(); return {" ".join(w[i:i+4]) for i in range(len(w) - 3)}
def main(gp, tp):
    G = [(x["id"], normalise(x["request"])) for x in map(json.loads, open(gp, encoding="utf-8"))]
    bad = 0
    for x in map(json.loads, open(tp, encoding="utf-8")):
        u = normalise(next(m["content"] for m in x["messages"] if m["role"] == "user"))
        forms = golden_forms(u)
        gid, best = max(((g, jaccard(grams(u), grams(gn))) for g, gn in G), key=lambda z: z[1])
        shared = sorted({s for g, gn in G for s in words4(u) & words4(gn)})
        flag = bool(forms or shared or best >= 0.8); bad += flag
        print(f"{x['id']}  max_jaccard={best:.2f} ({gid})  golden_forms={forms or '-'}  shared_4grams={shared or '-'}  {'FLAG' if flag else 'ok'}")
    print(f"flagged: {bad}"); sys.exit(1 if bad else 0)
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
