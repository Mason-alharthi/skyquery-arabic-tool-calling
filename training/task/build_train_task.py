"""N09: builds the 300 task-specific training examples (contract v1.4, tools_v1.1.json).
AI-assisted: frames, vocabulary and replies were written with an AI assistant and reviewed by sample.
Deterministic (seed 2026). Output: train_task.jsonl (270) + val_task.jsonl (30), stratified."""
import json, random, re, collections as co
R = random.Random(2026)
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
TOOLS = json.load(open(ROOT / "configs" / "tools_v1.1.json")); SYS = (ROOT / "configs" / "prompts" / "system_v1.txt").read_text().strip()
S, U, LSA = "sea", "urban", "life_saving_appliances"
AI = str.maketrans("0123456789.", "٠١٢٣٤٥٦٧٨٩٫")

# ---------- vocabulary (allowed forms only; Golden-only colloquial synonyms excluded) ----------
CLS = {  # class: (msa forms, gulf forms)  -- plural-ish forms used after "كم"/"اعرض"
 "swimmer": (["السبّاحين", "الأشخاص في الماء", "السبّاحين في الماء"], ["السبّاحين", "الناس بالموية", "الأشخاص بالماي"]),
 "boat": (["القوارب", "اللنشات", "المراكب"], ["القوارب", "اللنشات", "المراكب"]),
 "jetski": (["الدراجات المائية", "الجت سكي"], ["الجت سكي", "الدراجات المائية"]),
 LSA: (["سترات النجاة", "أطواق النجاة"], ["سترات النجاة", "جاكيتات النجاة"]),
 "buoy": (["العوّامات", "عوّامات الإرشاد"], ["العوّامات", "عوّامات الملاحة"]),
 "car": (["السيارات", "السيارات الخاصة"], ["السيارات", "السيارات الصغيرة"]),
 "truck": (["الشاحنات", "شاحنات النقل"], ["الشاحنات", "اللواري", "سيارات الدينّا"]),
 "bus": (["الحافلات", "الباصات"], ["الباصات", "الحافلات"]),
}
DOMAIN = {c: (S if c in ("swimmer","boat","jetski",LSA,"buoy") else U) for c in CLS}
ENVW = {S: (["في البحر", "في البيئة البحرية", "في صور البحر"], ["بالبحر", "بصور البحر", "بالبحر كله"]),
        U: (["في المدن", "في المناطق الحضرية", "في صور الطرق"], ["بالمدن", "بالشوارع", "بصور المدن", "بالطرق"])}
WORDS = {10:"عشرة",20:"عشرين",25:"خمسة وعشرين",30:"ثلاثين",35:"خمسة وثلاثين",40:"أربعين",45:"خمسة وأربعين",50:"خمسين",
         60:"ستين",65:"خمسة وستين",70:"سبعين",75:"خمسة وسبعين",80:"ثمانين",85:"خمسة وثمانين",90:"تسعين",95:"خمسة وتسعين"}
LIMW = {3:"ثلاث",4:"أربع",5:"خمس",6:"ست",7:"سبع",8:"ثماني",10:"عشر",20:"عشرين",30:"ثلاثين",40:"أربعين",50:"خمسين"}

def pct(p, var):  # p = whole percent
    f = R.choice(["ai", "lat", "word", "dec_ai", "dec_lat"] if p in WORDS else ["ai", "lat", "dec_ai", "dec_lat"])
    if f == "ai": return f"{str(p).translate(AI)}٪"
    if f == "lat": return f"{p}%"
    if f == "word": return f"{WORDS[p]} " + ("بالمية" if var == "gulf" else R.choice(["بالمئة", "في المئة"]))
    d = f"{p/100:.2f}".rstrip("0")
    return d.translate(AI) if f == "dec_ai" else d
def conf_phrase(p, var):
    v = pct(p, var)
    if var == "msa":
        if any("\u0621" <= ch <= "\u064a" for ch in v):  # number words: genitive frames only
            return R.choice([f"بثقة من {v} فصاعدًا", f"بدرجة ثقة {v} على الأقل"])
        return R.choice([f"بحد أدنى للثقة قدره {v}", f"بثقة من {v} فصاعدًا", f"بدرجة ثقة {v} على الأقل", f"التي تبلغ ثقتها {v} أو أكثر"])
    return R.choice([f"اللي ثقتها {v} وفوق", f"بثقة {v} وأكثر", f"اللي ما تنزل ثقتها عن {v}", f"بثقة من {v} وطالع"])
MSA_Q = {3:"ثلاثة",4:"أربعة",5:"خمسة",6:"ستة",7:"سبعة",8:"ثمانية",10:"عشرة"}
def lim_word(n, var="gulf"):
    """Number + counted noun with correct Arabic tamyeez (MSA); colloquial form for Gulf."""
    dig = str(n).translate(AI) if R.random() < 0.6 else str(n)
    if var == "msa":
        if n in MSA_Q and R.random() < 0.5: return f"{MSA_Q[n]} كشوفات"
        if n <= 10: return f"{dig} كشوفات"
        if n in (20, 30, 40, 50) and R.random() < 0.4: return f"{LIMW[n]} كشفًا"
        return f"{dig} كشفًا" if n < 100 else f"{dig} كشف"
    return LIMW[n] if n in LIMW and R.random() < 0.5 else dig

HUMAN = {"السبّاحين", "الأشخاص في الماء", "السبّاحين في الماء"}
def li(n): return "لل" + n[2:] if n.startswith("ال") else "ل" + n
def fix_msa(t, n):
    """Agreement for human plurals (MSA) and the لـ + article join."""
    if n in HUMAN: t = t.replace(f"{n} المرصودة", f"{n} المرصودين").replace(f"{n} التي التقطها", f"{n} الذين التقطهم")
    return t.replace("لـ" + n, li(n))
def call(n, **a): return {"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":n,"arguments":a}}]}
def say(t): return {"role":"assistant","content":t}
CONF_OK = {S: [20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 75, 80, 85, 90, 95], U: [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90]}
import itertools
_c = list(CLS) * 2 + [None] * 3; R.shuffle(_c); CYC = itertools.cycle(_c)
IMG = {S: iter(f"{{TRAIN_IMG_SEA_{i:02d}}}" for i in range(1, 40)), U: iter(f"{{TRAIN_IMG_URBAN_{i:02d}}}" for i in range(1, 40))}

# ---------- valid calls ----------
def gen_count(var):
    c = next(CYC); env = DOMAIN[c] if c and R.random() < 0.6 else (R.choice([S, U]) if not c and R.random() < 0.8 else None)
    if c and env is None and R.random() < 0.2: env = None
    a = {}; parts = []
    if c: a["class_name"] = c
    if env: a["environment"] = env
    use_conf = R.random() < 0.55
    if use_conf:
        p = R.choice(CONF_OK[env] if env else [x for x in CONF_OK[S]]); a["min_confidence"] = p/100
    noun = R.choice(CLS[c][0 if var=="msa" else 1]) if c else "الكشوفات"
    envp = R.choice(ENVW[env][0 if var=="msa" else 1]) if env else ""
    cp = conf_phrase(int(round(a["min_confidence"]*100)), var) if use_conf else ""
    if var == "msa":
        fr = R.choice(["ما عدد {n} المرصودة {e} {c}؟", "احسب عدد {n} {e} {c}.", "كم بلغ عدد {n} {e} {c}؟", "أريد عدد {n} التي التقطها الكاشف {e} {c}.", "ما المجموع الكلي لـ{n} {e} {c}؟"])
    else:
        fr = R.choice(["كم عدد {n} {e} {c}؟", "قول لي كم عدد {n} {e} {c}", "أبي أعرف عدد {n} {e} {c}", "{n} {e} {c} كم عددها؟", "عدّ لي {n} {e} {c}"])
    t = fr.format(n=noun, e=envp, c=cp)
    return (fix_msa(t, noun) if var == "msa" else t), call("count_detections", **a)

def gen_dist(var):
    env = R.choice([S, U, None]); a = {}
    if env: a["environment"] = env
    if R.random() < 0.45:
        p = R.choice(CONF_OK[env] if env else CONF_OK[S]); a["min_confidence"] = p/100
    envp = R.choice(ENVW[env][0 if var=="msa" else 1]) if env else ""
    cp = conf_phrase(int(round(a["min_confidence"]*100)), var) if "min_confidence" in a else ""
    if var == "msa":
        fr = R.choice(["ما توزيع الكشوفات على الأصناف {e} {c}؟", "صنّف الكشوفات {e} {c} حسب الفئة مع عدد كل فئة.", "أعطني عدد الكشوفات لكل صنف {e} {c}.", "ما الأصناف التي ظهرت {e} {c} وكم مرة ظهر كل صنف؟", "اعرض جدولًا بالفئات وأعدادها {e} {c}."])
    else:
        fr = R.choice(["فصّل لي الكشوفات {e} {c} على حسب الصنف", "كل صنف كم مرة طلع {e} {c}؟", "وزّع لي الكشوفات {e} {c} حسب الفئة", "أبي أعداد كل فئة {e} {c}", "وش الأصناف {e} {c} وكم عدد كل صنف؟"])
    return fr.format(e=envp, c=cp), call("class_distribution", **a)

CMP = {"msa": ["قارن بين بيئتي البحر والمدن في عدد الصور والكشوفات.", "أيّ البيئتين أكثر كشوفات: البحرية أم الحضرية؟", "اعرض مقارنة بين البحر والمناطق الحضرية من حيث متوسط الكشوفات في الصورة.",
  "كم صورة وكم كشفًا في كل من البحر والمدن؟", "ما الفرق في معدل الكشوفات للصورة الواحدة بين البحر والطرق؟", "ضع البحر والمدن جنبًا إلى جنب: الصور والكشوفات والمتوسط.", "هل تتفوق المدن على البحر في عدد الكشوفات؟",
  "أريد مقارنة إحصائية بين البيئتين.", "وازن بين صور البحر وصور الطرق من حيث الكشوفات.", "أعطني ملخصًا مقارنًا للبيئتين البحرية والحضرية.", "أيهما يحتوي على كشوفات أكثر في الصورة الواحدة: البحر أم الشوارع؟",
  "قارن حجم البيانات بين البحر والمدن.", "ما نسبة الكشوفات إلى الصور في كل بيئة؟", "اعرض أرقام البيئتين معًا للمقارنة.", "هل صور البحر أغنى بالكشوفات من صور المدن؟", "قارن البيئتين من حيث عدد الصور."],
 "gulf": ["أبي أشوف البحر قدّام المدن: كم صورة وكم كشف بكل وحدة؟", "مين أكثر كشوفات، البحر ولا الطرق؟", "حط لي البحر والمدن جنب بعض", "وش الفرق بين البحر والشوارع بالأرقام؟",
  "قارن لي صور البحر مع صور المدن", "البحر أو المدن، أيها كشوفاته أكثر بالصورة؟", "عطني مقارنة بين البيئتين", "أبي ملخص يقارن البحر بالمدن",
  "كم صورة وكم كشف بالبحر وكم بالمدن؟", "وش أكثر بيئة فيها كشوفات؟", "سوّ مقارنة سريعة بين البحر والطرق", "المدن والبحر، مين أعلى بمتوسط الكشوفات؟",
  "قارن عدد الصور بين البحر والمدن", "أبي أعرف أي بيئة أزحم بالكشوفات", "طلّع لي أرقام البحر والمدن مع بعض", "كيف البحر مقارنة بالشوارع؟"]}

def gen_list(var):
    c = next(CYC); env = R.choice([DOMAIN[c], None]) if c else R.choice([S, U])
    a = {}
    if c: a["class_name"] = c
    if env: a["environment"] = env
    if R.random() < 0.45:
        p = R.choice(CONF_OK[env] if env else CONF_OK[S]); a["min_confidence"] = p/100
    lim = R.choice([None, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50])
    if lim: a["limit"] = lim
    noun = R.choice(CLS[c][0 if var=="msa" else 1]) if c else "الكشوفات"
    envp = R.choice(ENVW[env][0 if var=="msa" else 1]) if env else ""
    cp = conf_phrase(int(round(a["min_confidence"]*100)), var) if "min_confidence" in a else ""
    lw = lim_word(lim, var) if lim else ""
    if var == "msa":
        fr = (R.choice(["اعرض أعلى {l} ثقةً لـ{n} {e} {c}.", "أدرج {l} من {n} {e} {c} مرتبةً حسب الثقة.", "ما أقوى {l} من {n} {e} {c}؟", "أظهر {l} من سجلات {n} {e} {c}."]) if c else
              R.choice(["اعرض أعلى {l} ثقةً {e} {c}.", "أدرج أقوى {l} {e} {c}.", "ما أقوى {l} {e} {c}؟"])) if lim else \
             R.choice(["اعرض سجلات {n} {e} {c}.", "أدرج {n} {e} {c} بدءًا بالأعلى ثقة.", "ما سجلات {n} المرصودة {e} {c}؟"])
    else:
        fr = R.choice(["طلّع أعلى {l} من {n} {e} {c}", "أبي أشوف {l} من {n} {e} {c}", "اعرض لي أقوى {l} من {n} {e} {c}", "جيب لي {l} من {n} {e} {c}"]) if lim else \
             R.choice(["خلني أشوف {n} {e} {c}", "اعرض لي {n} {e} {c}", "جيب قائمة {n} {e} {c}"])
    t = fr.format(l=lw, n=noun, e=envp, c=cp)
    return (fix_msa(t, noun) if var == "msa" else t), call("list_detections", **a)

def gen_image(var):
    env = R.choice([S, U]); iid = next(IMG[env])
    fr = R.choice(["اعرض الكشوفات في الصورة {i}.", "ما الذي رصده الكاشف في الصورة {i}؟", "أظهر لي الصورة {i} مع مربعات الكشف.", "أريد سجلات الكشف الخاصة بالصورة {i}.", "ماذا تحتوي الصورة {i} من كشوفات؟", "افتح الصورة {i} واعرض ما فيها."]) if var=="msa" else \
         R.choice(["وش الكشوفات اللي بصورة {i}؟", "ورني {i} مع المربعات", "صورة {i}، وش طلع فيها؟", "أبي أشوف كشوفات الصورة {i}", "جيب لي صورة {i} وش فيها", "{i} وش انكشف فيها؟"])
    return fr.format(i=iid), call("get_image_detections", image_id=iid)

# ---------- no-call categories (replies in MSA) ----------
CAP = "أستطيع أن أعدّ الكشوفات، وأعرض توزيع الفئات، وأقارن البحر بالمدن، وأعرض قائمة كشوفات أو كشوفات صورة معيّنة."
NOTOOL = {
 "capabilities": {"msa": ["مساء الخير.", "شكرًا لك.", "كيف أستخدم هذا المساعد؟", "مرحبًا، من أنت؟", "ما نوع الأسئلة التي تجيب عنها؟", "أهلًا بك."],
                  "gulf": ["هلا والله", "مساك الله بالخير", "تسلم، ما قصرت", "وش تسوي أنت بالضبط؟", "كيف أسألك؟", "يا هلا، مين معي؟"]},
 "out_of_scope": {"msa": ["اكتب لي قصيدة قصيرة عن البحر.", "كم يساوي ١٢ ضرب ٧؟", "ما موعد صلاة المغرب اليوم؟", "اقترح عليّ وصفة عشاء.", "اشرح لي نظرية النسبية.", "ما سعر الذهب الآن؟"],
                  "gulf": ["عطني نكتة", "وش أحسن مطعم بالرياض؟", "اكتب لي كود بايثون يرتب قائمة", "كم سعر الدولار اليوم؟", "وش أخبار الطقس بالدمام؟", "علّمني كيف أطبخ كبسة"]},
 "unsupported": {"msa": ["عدّل ثقة الكشف الأول إلى ٩٩٪.", "أضف كشفًا جديدًا لقارب في الصورة.", "شغّل الكاشف على صورة جديدة التقطتها اليوم.", "حدّد هوية السائق في هذه السيارة.", "تتبّع هذه الحافلة عبر الصور.", "حدّد موقع الصورة على الخريطة."],
                 "gulf": ["امسح كشوفات الشاحنات كلها", "صدّر لي النتائج بملف إكسل", "وين مكان هالصورة بالضبط؟", "مين صاحب هالقارب؟", "غيّر صنف هالكشف لسيارة", "درّب الموديل من جديد على بياناتي"]}}
NOTOOL_REPLY = {"capabilities": ["مرحبًا. " + CAP, "أنا مساعد لنتائج الكشف المحفوظة. " + CAP],
                "out_of_scope": ["هذا خارج ما أستطيع الإجابة عنه. " + CAP, "أنا مخصص لنتائج الكشف المحفوظة فقط. " + CAP],
                "unsupported": ["لا أستطيع تنفيذ ذلك؛ أنا أقرأ نتائج الكشف المحفوظة فقط ولا أعدّلها ولا أتعرف على الأشخاص أو المواقع. " + CAP]}

CLAR = {
 "missing_image": ({"msa": ["اعرض الكشوفات في هذه الصورة.", "ماذا يوجد في الصورة الأخيرة؟", "أظهر مربعات الكشف على الصورة.", "أريد كشوفات صورة واحدة.", "افتح الصورة وأظهر محتواها."],
                    "gulf": ["وش في الصورة اللي قبل شوي؟", "ورني المربعات على الصورة", "أبي كشوفات صورة وحدة", "افتح لي الصورة"]}, "ما رقم الصورة التي تريدها؟ اكتب اسم ملفها كما يظهر في النتائج."),
 "ambiguous_class": ({"msa": ["كم عدد وسائل النقل المكتشفة؟", "اعرض كشوفات النقل الثقيل في المدن.", "كم عدد أدوات السلامة البحرية؟", "اعرض وسائل النقل البحرية المرصودة."],
                      "gulf": ["كم وسيلة نقل طلعت بالمدن؟", "ورني السيارات الكبيرة", "كم أداة سلامة بالبحر؟", "عدّ لي وسائل النقل البحرية", "كم شي يمشي بالشارع؟"]}, "أي فئة تقصد؟ الفئات المتاحة: سبّاح، قارب، جت سكي، سترة نجاة، عوّامة، سيارة، شاحنة، حافلة."),
 "vague_conf": ({"msa": ["اعرض الكشوفات الواضحة فقط.", "كم عدد السيارات ذات الثقة الممتازة؟", "أريد الكشوفات الأكيدة في البحر.", "اعرض القوارب ذات الثقة المعقولة.", "اعرض الكشوفات المقبولة فقط."],
                 "gulf": ["أبي الكشوفات القوية بس، اعرضها لي", "ورني السبّاحين اللي ثقتهم زينة", "كم سيارة ثقتها كويسة؟", "طلّع الكشوفات الأكيدة بس"]}, "ما الحد الأدنى للثقة الذي تريده؟ اذكر نسبة، مثل ٦٠٪."),
 "env_needed": (None, "هل تقصد البحر أم المدن؟ في البحر لا تقل الثقة المحفوظة عن ٢٠٪، وفي المدن عن ٥٪.")}
def gen_env_needed(var):  # confidence in [0.05, 0.20) without environment -> clarification (contract v1.2)
    p = R.choice([5, 8, 10, 12, 15, 18]); v = pct(p, var) if p in WORDS else (f"{str(p).translate(AI)}٪" if R.random()<.5 else f"{p}%")
    # no class: a class would imply its environment, so only class-free requests are used here
    n = R.choice(["الكشوفات", "السجلات", "كل الكشوفات"] if var == "msa" else ["الكشوفات", "كل الكشوفات", "السجلات"])
    return (R.choice([f"ما عدد {n} بحد أدنى للثقة قدره {v}؟", f"اعرض {n} التي تتجاوز ثقتها {v}."]) if var=="msa"
            else R.choice([f"كم عدد {n} اللي ثقتها فوق {v}؟", f"طلّع {n} بثقة {v} وطالع"]))

INVALID = {
 "conf_over_100": lambda var: (R.choice([f"كم عدد {R.choice(CLS[c:=R.choice(list(CLS))][0])} بثقة تفوق {(p:=R.choice([110,120,150,300]))}٪؟".translate(AI)]) if var=="msa" else f"طلّع {R.choice(CLS[c:=R.choice(list(CLS))][1])} بثقة فوق {(p:=R.choice([105,130,200]))}%",
                              f"قيمة الثقة {str(p).translate(AI)}٪ غير مسموحة؛ الثقة بين ٠٪ و١٠٠٪، ولا تقل عن ٢٠٪ في البحر و٥٪ في المدن."),
 "unknown_class": lambda var: ((f"ما عدد {(o:=R.choice(['المباني','الأشجار','الطيور','الدراجات الهوائية','المروحيات','القطارات']))} التي رصدها النظام؟" if var=="msa" else f"كم {(o:=R.choice(['كلب','سيكل','مبنى','طير','قطار','شجرة']))} طلع بالصور؟"),
                              f"لا توجد فئة باسم «{o}». الفئات المتاحة: سبّاح، قارب، جت سكي، سترة نجاة، عوّامة، سيارة، شاحنة، حافلة."),
 "unknown_env": lambda var: ((f"ما عدد الكشوفات المرصودة في {(o:=R.choice(['الغابات','المطار','الوادي','الريف','الجزر']))}؟" if var=="msa" else f"كم سيارة طلعت {(o:=R.choice(['بالبر','بالمطار','بالوادي','بالمزارع','بالجزر']))}؟"),
                              f"البيئة «{o}» غير متاحة. البيئات المتاحة: البحر والمدن."),
 "below_threshold": lambda var: ((lambda env, p: ((f"اعرض {'كشوفات البحر' if env==S else 'كشوفات المدن'} ذات الثقة الأعلى من {str(p).translate(AI)}٪." if var=="msa" else f"كم كشف {'بالبحر' if env==S else 'بالمدن'} ثقته فوق {p}%؟"),
                              f"الثقة {str(p).translate(AI)}٪ أقل من العتبة المحفوظة {'في البحر وهي ٢٠٪' if env==S else 'في المدن وهي ٥٪'}؛ لا توجد كشوفات محفوظة تحتها. اختر {'٢٠٪' if env==S else '٥٪'} أو أكثر."))
                              (*R.choice([(S, 10), (S, 15), (S, 19), (U, 2), (U, 3), (U, 4)]))),
 "limit_over_50": lambda var: ((f"اعرض أول {(n:=R.choice([60,75,100,150,500]))} من سجلات {R.choice(CLS[R.choice(list(CLS))][0])}.".replace(str(n), str(n).translate(AI)) if var=="msa" else f"ورني {(n:=R.choice([70,80,120,300]))} من {R.choice(CLS[R.choice(list(CLS))][1])}"),
                              f"الحد الأعلى للعرض ٥٠ سجلًا، و{str(n).translate(AI)} أكثر من المسموح. هل أعرض أعلى ٥٠؟"),
 "compare_class": lambda var: ((f"اعقد مقارنة لعدد {R.choice(CLS[R.choice(list(CLS))][0])} بين البيئتين البحرية والحضرية." if var=="msa" else f"حط {R.choice(CLS[R.choice(list(CLS))][1])} حق البحر قدّام حق المدن"),
                              "لا يمكن مقارنة فئة واحدة بين البحر والمدن، لأن كل فئة تخص بيئة واحدة. أستطيع مقارنة البيئتين في عدد الصور والكشوفات كله."),
}

# ---------- assemble with exact quotas ----------
def norm(t): return re.sub(r"\s+", " ", t).strip().replace(" ؟", "؟").replace(" .", ".")
rows, seen = [], set()
def add(cat, sub, var, req, ans, tags=()):
    req = norm(req)
    if req in seen: return False
    seen.add(req); rows.append((cat, sub, var, req, ans, list(tags))); return True
def fill(cat, sub, var, n, maker):
    got, tries = 0, 0
    while got < n and tries < 5000:
        tries += 1; req, ans = maker(var)
        got += add(cat, sub, var, req, ans)
    assert got == n, (cat, sub, var, got)

for var in ("msa", "gulf"):
    fill("valid_call", "count", var, 23 if var == "msa" else 22, gen_count)
    fill("valid_call", "distribution", var, 14, gen_dist)
    fill("valid_call", "list", var, 23 if var == "msa" else 24, gen_list)
    fill("valid_call", "image", var, 18, gen_image)
    for t in CMP[var][:15]: add("valid_call", "compare", var, t, call("compare_environments"))
    for sub, d in NOTOOL.items():
        for t in d[var]: add("no_tool", sub, var, t, say(R.choice(NOTOOL_REPLY[sub])))
    AMB_ENV = {"كم وسيلة نقل طلعت بالمدن؟": U, "اعرض كشوفات النقل الثقيل في المدن.": U, "كم شي يمشي بالشارع؟": U,
               "كم أداة سلامة بالبحر؟": S, "كم عدد أدوات السلامة البحرية؟": S, "اعرض وسائل النقل البحرية المرصودة.": S, "عدّ لي وسائل النقل البحرية": S}
    AMB_REPLY = {S: "أي فئة تقصد في البحر؟ فئات البحر: سبّاح، قارب، جت سكي، سترة نجاة، عوّامة.",
                 U: "أي فئة تقصد في المدن؟ فئات المدن: سيارة، شاحنة، حافلة."}
    for sub, (d, reply) in CLAR.items():
        if d is None: fill("clarification", sub, var, 4 if var == "msa" else 5, lambda v: (gen_env_needed(v), say(reply)))
        else:
            k = {"missing_image": (5, 4), "ambiguous_class": (4, 5), "vague_conf": (5, 4)}[sub][0 if var == "msa" else 1]
            for t in d[var][:k]: add("clarification", sub, var, t, say(AMB_REPLY[AMB_ENV[t]] if sub == "ambiguous_class" and t in AMB_ENV else reply))
    for sub, mk in INVALID.items():
        fill("invalid_value", sub, var, 3, lambda v, mk=mk: (lambda q, r: (q, say(r)))(*mk(v)))
# boundary valid examples (contract v1.2): exactly 0.20 sea, 0.10 / 0.05 urban
B = [("msa", "ما عدد السبّاحين في البحر بحد أدنى للثقة قدره ٢٠٪؟", call("count_detections", class_name="swimmer", environment=S, min_confidence=0.2)),
     ("gulf", "عدّ لي السيارات بالمدن اللي ثقتها ١٠٪ وطالع", call("count_detections", class_name="car", environment=U, min_confidence=0.1)),
     ("msa", "اعرض الشاحنات في المدن التي لا تقل ثقتها عن ٠٫٠٥.", call("list_detections", class_name="truck", environment=U, min_confidence=0.05)),
     ("gulf", "وزّع لي كشوفات البحر اللي ثقتها 20% وطالع حسب الصنف", call("class_distribution", environment=S, min_confidence=0.2)),
     ("msa", "ما توزيع الأصناف في المدن بثقة ١٠٪ فأكثر؟", call("class_distribution", environment=U, min_confidence=0.1)),
     ("gulf", "كم باص بالمدن ثقته من 5% وطالع؟", call("count_detections", class_name="bus", environment=U, min_confidence=0.05))]
for var, q, a in B: assert add("valid_call", "boundary", var, q, a, ["boundary"])

c = co.Counter((r[0], r[2]) for r in rows); print("total", len(rows), dict(c))
# stratified 90/10 split
R2 = random.Random(7); by = co.defaultdict(list)
for r in rows: by[(r[0], r[2])].append(r)
train, val = [], []
for k, g in sorted(by.items()):
    R2.shuffle(g); nv = round(len(g) * 0.1); val += g[:nv]; train += g[nv:]
def dump(rs, path, prefix):
    with open(path, "w", encoding="utf-8") as f:
        for i, (cat, sub, var, req, ans, tags) in enumerate(rs, 1):
            f.write(json.dumps({"id": f"{prefix}-{i:03d}", "category": cat, "subtype": sub, "variety": var, "tags": tags,
                "tools": TOOLS, "messages": [{"role":"system","content":SYS}, {"role":"user","content":req}, ans]}, ensure_ascii=False) + "\n")
dump(train, HERE / "train_task.jsonl", "TT"); dump(val, HERE / "val_task.jsonl", "TV")
print("train", len(train), "val", len(val))
