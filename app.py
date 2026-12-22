"""RecallRx — Sana's frontend on Abdul Qadoos's Robbins RAG backend.

Backend (modules/backend.py, by Abdul Qadoos): FAISS + Sentence
Transformers retrieval over Robbins Pathology with page citations,
Groq MCQ generation + cited book chat, CSV/JSON export.
Frontend (this file, by Sana Asif): teal-green night-ward design,
English MCQs, Sure/Not sure/Guess confidence, four zones, Danger
takeover, My Progress calibration view, tour, nurse voice, red-flag vitals,
shift-handover summary.

book.index + chunks.pkl are NOT shipped (copyrighted Robbins text) —
copy them locally from Abdul's repo and keep them private.
GROQ_API_KEY comes from Streamlit Secrets / environment only.
If book or key is missing, the built-in golden demo case still runs:
the demo never crashes or opens empty.
"""
import csv
import html
import io
import json

import streamlit as st
import streamlit.components.v1 as components

from modules import backend
from modules.logic import calibration, classify_zone, handover_summary, red_flags

st.set_page_config(page_title="RecallRx", page_icon="🩺", layout="centered")

# ---------------------------------------------------------------- demo case
# Built-in fallback: demo NEVER crashes even if data/golden_case.json,
# the book index, or the Groq key are missing. Labelled demo, no fake
# page citation (source_pages stays empty).
BUILTIN_DEMO_CASE = {
    "id": "golden-dka-001", "title": "3 AM Call — Bed 12", "is_demo": True,
    "rotation": "Medicine", "topic": "Diabetic ketoacidosis",
    "nurse_call": ("Doctor, Bed 12. A 24-year-old man with type 1 diabetes "
                   "is vomiting and breathing fast. Glucose is 480 mg/dL, BP is "
                   "90 over 60. Please come quickly."),
    "case_text": ("A 24-year-old man with type 1 diabetes presents with "
                  "vomiting and rapid breathing. He missed his insulin "
                  "for two days."),
    "vitals": {"hr": 112, "systolic_bp": 90, "diastolic_bp": 60,
               "glucose": 480, "spo2": 97, "rr": 28, "temp_c": 37.2},
    "steps": [
        {"id": "golden-dka-001-s1", "concept": "Fluids in DKA",
         "question": "What is the first step in management?",
         "options": {"A": "IV insulin bolus immediately",
                     "B": "IV fluids — normal saline first",
                     "C": "Oral hypoglycaemic agent",
                     "D": "Wait for the HbA1c report"},
         "correct_answer": "B",
         "explanation": ("In DKA, correct dehydration with IV fluids first. "
                         "Insulin comes after fluids are running and "
                         "potassium is checked."),
         "source_pages": []},
        {"id": "golden-dka-001-s2", "concept": "Potassium in DKA",
         "question": ("Serum potassium is 3.1 mmol/L. What should you do "
                      "before starting the insulin infusion?"),
         "options": {"A": "Start insulin anyway, potassium will rise",
                     "B": "Give potassium replacement first",
                     "C": "Give IV calcium gluconate",
                     "D": "Restrict all IV fluids"},
         "correct_answer": "B",
         "explanation": ("Insulin shifts potassium into cells. With K+ "
                         "below 3.3 mmol/L, replace potassium before "
                         "insulin to avoid dangerous hypokalaemia."),
         "source_pages": []},
        {"id": "golden-dka-001-s3", "concept": "DKA monitoring",
         "question": ("Two hours later glucose is 240 mg/dL but the anion "
                      "gap is still open. What is the best next step?"),
         "options": {"A": "Stop insulin, the glucose is controlled",
                     "B": "Continue insulin and add dextrose fluids",
                     "C": "Discharge the patient",
                     "D": "Switch to oral hypoglycaemics"},
         "correct_answer": "B",
         "explanation": ("DKA resolves when the anion gap closes, not when "
                         "glucose normalises. Continue insulin and add "
                         "dextrose."),
         "source_pages": []},
    ],
}


def _valid_case(case):
    """A case file with the wrong shape must fall back to the built-in
    demo instead of crashing the UI on a missing key."""
    try:
        if not isinstance(case, dict) or not case.get("steps"):
            return False
        for step in case["steps"]:
            options = step["options"]
            if set(options) != set("ABCD"):
                return False
            if step["correct_answer"] not in options:
                return False
            if not str(step["question"]).strip():
                return False
            if any(not str(v).strip() for v in options.values()):
                return False
        return True
    except Exception:
        return False


def load_golden_case():
    try:
        with open("data/golden_case.json", encoding="utf-8") as f:
            case = json.load(f)
        if _valid_case(case):
            case.setdefault("id", "golden-dka-001")
            case.setdefault("title", "3 AM Call — Bed 12")
            case.setdefault("is_demo", True)
            case.setdefault("case_text", "")
            case.setdefault("nurse_call", "")
            case.setdefault("vitals", {})
            for i, step in enumerate(case["steps"]):
                step.setdefault("id", f"{case['id']}-s{i + 1}")
                step.setdefault("concept", "General")
                step.setdefault("explanation", "")
                step.setdefault("source_pages", [])
            return case
    except Exception:
        pass
    return json.loads(json.dumps(BUILTIN_DEMO_CASE))


def load_rotations():
    try:
        with open("data/rotations.json", encoding="utf-8") as f:
            data = json.load(f)
        clean = {str(k): [str(t) for t in v if str(t).strip()]
                 for k, v in data.items()
                 if isinstance(v, list) and v}
        if clean:
            return clean
    except Exception:
        pass
    return {"Medicine": ["Diabetic ketoacidosis"]}


# ------------------------------------------------------------------- styling
CSS = """
<style>
.stApp{background:radial-gradient(ellipse at 50% -20%,#0a4a41 0%,#06332d 55%,#04211d 100%);
 color:#ecfdf5}
#MainMenu,footer,header{visibility:hidden}
[data-testid='stToolbar'],[data-testid='stDecoration'],[data-testid='stStatusWidget'],.stDeployButton{display:none !important}
div[data-testid='stButton']>button:disabled{opacity:.45;cursor:not-allowed}
[class*='st-key-opt-'] button:disabled{opacity:1;cursor:default}
.block-container{max-width:760px;padding-top:1.4rem}
*{font-family:'Inter','Segoe UI',Arial,sans-serif}
.block-container{max-width:880px;padding-top:1.2rem}
h1.hero{letter-spacing:-.5px}
div[data-testid='stButton']>button{transition:all .15s ease}
div[data-testid='stButton']>button:hover{transform:translateY(-1px);box-shadow:0 8px 20px rgba(20,184,166,.25)}
.st-key-mainnav{background:rgba(20,184,166,.14);border:2px solid #14b8a6;border-radius:18px;padding:12px 12px 4px;margin:14px 0 18px}
.st-key-mainnav button{font-size:17px !important}
.headerbar{display:flex;justify-content:space-between;align-items:center;background:rgba(8,48,43,.92);border:1px solid #155e54;border-radius:16px;padding:10px 16px;margin-bottom:12px}
.headerbar .tag{color:#7dd3c0;font-size:12px}
.logo{text-align:center;font-size:13px;letter-spacing:.38em;color:#7dd3c0;
 text-transform:uppercase}
.logo b{color:#fff}.logo span{color:#fb7185}
h1.hero{text-align:center;font-size:27px;margin:12px 0 3px}
.sub{text-align:center;color:#a7e8d8;font-size:14px;margin-bottom:6px}
.vitals{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin:12px 0}
.vital{background:rgba(8,48,43,.88);border:1px solid #155e54;border-radius:13px;
 padding:8px 14px;font-size:11px;color:#7dd3c0;letter-spacing:.06em;
 text-transform:uppercase;text-align:center}
.vital b{display:block;font-size:17px;color:#fff;margin-top:1px}
.vital.flag{border-color:#fb7185;background:rgba(76,5,25,.9);
 animation:throb 1.2s infinite}
.vital.flag b{color:#fda4af}
@keyframes throb{0%,100%{box-shadow:0 0 0 0 rgba(251,113,133,.6)}
 50%{box-shadow:0 0 0 10px rgba(251,113,133,0)}}
.phone{background:linear-gradient(180deg,rgba(6,42,38,.97),rgba(4,32,29,.97));
 border:2px solid #0d3b35;border-radius:26px;padding:18px;
 box-shadow:0 30px 60px rgba(0,0,0,.5),0 0 70px rgba(20,184,166,.28)}
.step{display:flex;justify-content:space-between;font-size:11px;color:#7dd3c0;
 letter-spacing:.08em;text-transform:uppercase;margin-bottom:10px}
.case{background:#0a3530;border:1px solid #155e54;border-radius:15px;
 padding:13px 14px;font-size:14px;line-height:1.6}
.case b{color:#5eead4}
.mcqtag{display:inline-block;background:#14b8a6;color:#04211d;font-size:11px;font-weight:800;letter-spacing:.1em;border-radius:8px;padding:3px 10px;margin-bottom:10px;text-transform:uppercase}
/* --- MCQ exam card: case / question / options / confidence sections --- */
.st-key-mcqcard{background:linear-gradient(180deg,rgba(6,42,38,.97),rgba(4,32,29,.97));
 border:2px solid #155e54;border-radius:26px;padding:20px 20px 12px;margin-top:14px;
 box-shadow:0 30px 60px rgba(0,0,0,.5),0 0 70px rgba(20,184,166,.22)}
.st-key-mcqcard [data-testid='stVerticalBlock']{gap:.55rem}
.seclabel{display:inline-block;font-size:11px;font-weight:800;letter-spacing:.12em;
 text-transform:uppercase;border-radius:8px;padding:3px 10px;margin-bottom:9px}
.casecard{background:rgba(20,184,166,.10);border:1.5px solid #1b6a5e;
 border-left:6px solid #14b8a6;border-radius:15px;padding:13px 15px 14px;margin:4px 0 2px}
.casecard .seclabel{background:#14b8a6;color:#04211d}
.casetext{font-size:15.5px;line-height:1.65;color:#ecfdf5}
.qcard{background:rgba(4,33,29,.85);border:1.5px solid #2dd4bf;border-radius:15px;
 padding:13px 15px 15px;margin:10px 0 2px;box-shadow:0 0 0 1px rgba(45,212,191,.2)}
.qcard .seclabel{background:#2dd4bf;color:#04211d}
.q{font-size:19px;font-weight:800;line-height:1.45;color:#fff}
.opthead,.confhead{display:flex;align-items:center;gap:10px;margin:16px 0 4px;
 font-size:12px;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:#5eead4}
.opthead::after,.confhead::after{content:'';flex:1;height:1.5px;
 background:linear-gradient(90deg,#1b6a5e,transparent)}
.confhead{color:#fda4af}
.confhead::after{background:linear-gradient(90deg,#9f1239,transparent)}
[class*='st-key-opt-']{width:100% !important;align-self:stretch}
[class*='st-key-opt-'] [data-testid='stButton']{width:100% !important}
[class*='st-key-opt-'] button{display:flex;align-items:center;gap:13px;
 justify-content:flex-start;text-align:left;width:100% !important;
 box-sizing:border-box;min-height:58px;
 padding:13px 16px;background:#0a3530;border:1.5px solid #1b6a5e;
 font-size:16px;font-weight:600;line-height:1.45;white-space:normal}
[class*='st-key-opt-'] button:hover{border-color:#2dd4bf;background:#0d423a}
[class*='st-key-opt-'] button p{flex:1;margin:0;text-align:left;white-space:normal}
[class*='st-key-opt-'] button::before{flex:0 0 auto;width:32px;height:32px;
 border-radius:50%;background:rgba(4,33,29,.75);border:2px solid #2dd4bf;
 color:#5eead4;font-size:15px;font-weight:800;display:flex;
 align-items:center;justify-content:center}
.st-key-opt-A button::before{content:'A'}
.st-key-opt-B button::before{content:'B'}
.st-key-opt-C button::before{content:'C'}
.st-key-opt-D button::before{content:'D'}
[class*='st-key-conf-'] button{text-align:center;justify-content:center;
 background:transparent;border:1.5px dashed #9f1239;min-height:56px}
[class*='st-key-conf-'] button p{text-align:center;white-space:pre-line}
.st-key-voice-replay button,.st-key-voice-read button{min-height:40px;
 font-size:13px;font-weight:600;text-align:center;justify-content:center;
 background:transparent;border:1px solid #155e54;color:#a7e8d8}
.st-key-check-answer-btn button{min-height:56px;font-size:17px;margin-top:6px}
@media (max-width:640px){
 .st-key-mcqcard{padding:15px 13px 10px;border-radius:20px}
 .q{font-size:17.5px}
 .casetext{font-size:15px}
 [class*='st-key-opt-'] button{padding:12px 13px;min-height:54px;font-size:15.5px}
 [class*='st-key-opt-'] button::before{width:29px;height:29px}
}
.progress{height:6px;background:#0a3530;border-radius:4px;overflow:hidden;
 margin-bottom:12px}
.progress i{display:block;height:100%;
 background:linear-gradient(90deg,#14b8a6,#2dd4bf)}
.banner{padding:16px;border-radius:16px;margin:14px 0;font-weight:800;
 font-size:18px;text-align:center}
.Danger{background:linear-gradient(160deg,#9f1239,#881337);border:2px solid #fb7185}
.Solid{background:linear-gradient(160deg,#065f46,#064e3b);border:2px solid #34d399}
.Lucky{background:linear-gradient(160deg,#92400e,#78350f);border:2px solid #fbbf24}
.Gap{background:linear-gradient(160deg,#155e75,#164e63);border:2px solid #22d3ee}
.compare{display:flex;gap:9px;margin-top:11px}
.compare div{flex:1;border-radius:13px;padding:11px;font-size:13px;line-height:1.5}
.compare .you{background:#4c0519;border:1px solid #fb7185}
.compare .right2{background:#064e3b;border:1px solid #34d399}
.explain{background:#0a3530;border-radius:14px;padding:13px 14px;
 font-size:14px;line-height:1.6;margin-top:11px}
.pg{display:inline-block;background:#0f766e;border-radius:8px;padding:3px 9px;
 font-size:11px;font-weight:700;margin:8px 5px 0 0}
.big{font-size:72px;font-weight:800;letter-spacing:-3px;text-align:center;
 line-height:1}.big span{color:#fb7185}
.tile{border-radius:14px;padding:12px 14px;font-size:13px;margin:7px 0}
.tile.D{background:#881337;border:1px solid #fb7185;animation:throb 1.35s infinite}
.tile.G{background:#164e63;border:1px solid #22d3ee}
.tile.S{background:#064e3b;border:1px solid #34d399}
.tile.L{background:#78350f;border:1px solid #fbbf24}
.foot{text-align:center;font-size:11px;color:#4d8a7d;margin-top:20px}
div[data-testid="stButton"]>button{border-radius:13px;font-weight:800;font-size:16px;min-height:52px;
 border:1.5px solid #155e54;background:#08302b;color:#ecfdf5;width:100%;
 padding:.65rem .8rem;text-align:left}
div[data-testid="stButton"]>button:hover{border-color:#2dd4bf;color:#fff}
div[data-testid="stButton"]>button[kind="primary"]{
 background:linear-gradient(145deg,#14b8a6,#0d9488);border:0;color:#fff;
 text-align:center}
</style>
"""


def esc(text):
    """Escape LLM/book text before injecting into HTML (XSS guard)."""
    return html.escape(str(text or ""))


def plural(n, singular, plural_form=None):
    return f"{n} {singular if n == 1 else (plural_form or singular + 's')}"


def scroll_to(anchor_id, nonce):
    """Auto-scroll the parent page to an anchor div. Retries for a few
    seconds because Streamlit renders elements after this component."""
    components.html(
        "<script>(function(){var tries=0;"
        "function go(){try{var el=window.parent.document"
        ".getElementById(" + repr(anchor_id) + ");"
        "if(el){el.scrollIntoView({behavior:'smooth',block:'start'});"
        "return;}}catch(e){}"
        "if(++tries<12)setTimeout(go,300);}"
        "setTimeout(go,150);})();</script>"
        f"<!-- scroll {esc(anchor_id)} {nonce} -->", height=0)


def background_component(danger: bool):
    """Interactive medical background: monitor dots + crosses repel from
    the mouse, faint ECG line, whole background turns deep red on Danger.
    Drawn on a fixed canvas injected into the parent document; falls back
    silently to the CSS gradient if the browser blocks it."""
    components.html(
        """
<script>
(function(){
 try{
  var doc = window.parent.document;
  var cv = doc.getElementById('recallrx-bg');
  if(!cv){
    cv = doc.createElement('canvas'); cv.id = 'recallrx-bg';
    cv.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;' +
      'z-index:0;pointer-events:none';
    doc.body.prepend(cv);
    var st = doc.createElement('style');
    st.textContent = '[data-testid="stAppViewContainer"]{position:relative;z-index:1}' +
      '.stApp{background:transparent !important}';
    doc.head.appendChild(st);
    var ctx = cv.getContext('2d'), W, H, mx=-999, my=-999, t=0, parts=[];
    function resize(){W=cv.width=window.parent.innerWidth;
                      H=cv.height=window.parent.innerHeight;}
    resize(); window.parent.addEventListener('resize', resize);
    for(var i=0;i<55;i++) parts.push({x:Math.random(),y:Math.random(),
      z:.3+Math.random()*.7,r:Math.random()*2+.6,tw:Math.random()*6.28,
      cross:Math.random()<.2,iconFlag:Math.random()<.35,
      icon:['🩺','💊','🩹','💉','🌡️','❤️','🧠','🦴'][Math.floor(Math.random()*8)]});
    window.parent.addEventListener('mousemove',function(e){mx=e.clientX;my=e.clientY;});
    (function draw(){
      t+=.016;
      var danger = parseFloat(cv.dataset.danger||'0');
      var g = ctx.createRadialGradient(W/2,-H*.25,50,W/2,H*.4,H*1.1);
      if(danger>0){g.addColorStop(0,'rgba(140,20,45,'+(.6*danger)+')');
        g.addColorStop(1,'rgba(4,33,29,1)');
        cv.dataset.danger = Math.max(0,danger-.008);}
      else{g.addColorStop(0,'#0a4a41');g.addColorStop(.55,'#06332d');
        g.addColorStop(1,'#04211d');}
      ctx.fillStyle=g; ctx.fillRect(0,0,W,H);
      ctx.strokeStyle='rgba(52,211,153,.12)'; ctx.lineWidth=2;
      ctx.beginPath();
      for(var x=0;x<=W;x+=4){var p=((x+t*90)%220)/220,y=H*.1;
        if(p>.42&&p<.46)y-=14;else if(p>=.46&&p<.5)y+=20;
        else if(p>=.5&&p<.54)y-=8;
        x===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}
      ctx.stroke();
      for(var i=0;i<parts.length;i++){var s=parts[i];
        var x=s.x*W+Math.sin(t*.25+s.tw)*8*s.z,
            y=s.y*H+Math.cos(t*.2+s.tw)*6*s.z;
        var dx=x-mx,dy=y-my,d=Math.sqrt(dx*dx+dy*dy);
        if(d<125){var f=(125-d)/125*27*s.z;x+=dx/(d||1)*f;y+=dy/(d||1)*f;}
        var a=.12+.3*Math.abs(Math.sin(t*1.3+s.tw));
        ctx.fillStyle=danger>0?'rgba(255,170,180,'+a+')'
                              :'rgba(140,255,220,'+a+')';
        ctx.shadowBlur=9*s.z;
        ctx.shadowColor=danger>0?'#f43f5e':'#2dd4bf';
        if(s.cross){var L=5*s.z+2,w=1.8*s.z+.6;
          ctx.fillRect(x-w/2,y-L/2,w,L);ctx.fillRect(x-L/2,y-w/2,L,w);}
        else if(s.iconFlag&&s.z>.6){ctx.font=(11*s.z+4)+'px serif';
          var ix=s.x<.5?s.x*.14*W:(.86+(s.x-.5)*.28)*W;
          ctx.globalAlpha=.16;ctx.fillText(s.icon,ix,y);
          ctx.globalAlpha=1;}
        else{ctx.beginPath();ctx.arc(x,y,s.r*s.z+.3,0,6.29);ctx.fill();}
        ctx.shadowBlur=0;}
      requestAnimationFrame(draw);
    })();
  }
  if(__DANGER__) cv.dataset.danger = '1';
 }catch(e){/* CSS gradient fallback stays */}
})();
</script>
""".replace("__DANGER__", "true" if danger else "false"),
        height=0,
    )


def nurse_voice(text, nonce):
    """TriageBoost addition 1: browser speechSynthesis speaks the nurse
    call. No API key needed; graceful if the browser blocks autoplay —
    the Replay button click counts as the user gesture."""
    if not text:
        return
    components.html(
        """
<script>
(function(){
  try{
    var u = new SpeechSynthesisUtterance(%s);
    u.rate = 0.98; u.pitch = 1.05;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(u);
  }catch(e){}
})();
</script>
<!-- nonce %s -->
""" % (json.dumps(text), nonce),
        height=0,
    )


# --------------------------------------------------------------------- state
def init_state():
    defaults = {
        "case": None, "step_i": 0, "selected": None, "confidence": None,
        "checked": False, "attempts": [], "cases_done": 0,
        "tour_step": 0, "tour_done": False, "tour_choice": None, "voice_on": True,
        "voice_nonce": 0, "voice_spoken_for": None, "screen": "call",
        "streak": 0, "handover": None, "generated_mcqs": [],
        "uploaded_assets": None, "uploaded_name": "",
        "scroll_target": None, "scroll_nonce": 0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


TOUR = [
    ("Step 1 of 4 — Start a case",
     "This is your practice page. The highlighted button starts "
     "10 MCQs from your book on the topic you pick below."),
    ("Step 2 of 4 — Or try the sample first",
     "New here? The highlighted sample case shows how it works "
     "right away — no book or setup needed."),
    ("Step 3 of 4 — How sure are you?",
     "Inside each case, after picking your answer (A, B, C or D), "
     "you also say how sure you are — Sure, Not sure, or Guess. "
     "That is what makes RecallRx different."),
    ("Step 4 of 4 — My progress",
     "If you were Sure and wrong, the red Danger Zone appears in "
     "the case. The highlighted My progress tab shows your "
     "overconfidence gap over time."),
]


def render_tour():
    if st.session_state.tour_done:
        return
    i = st.session_state.tour_step
    title, body = TOUR[i]
    st.info(f"**{title}**\n\n{body}")
    # Spotlight the real element this step talks about.
    targets = ["Start practice", "Try a sample case", "Start practice",
               "My progress"]
    components.html(
        "<script>(function(){var t=" + repr(targets) + "[" + str(i) + "];"
        "var tries=0;function go(){try{var doc=window.parent.document;"
        "doc.querySelectorAll('.recallrx-spot').forEach(function(e){"
        "e.classList.remove('recallrx-spot');e.style.outline='';"
        "e.style.boxShadow='';});"
        "var els=doc.querySelectorAll('button');"
        "for(var j=0;j<els.length;j++){if(els[j].innerText.indexOf(t)>=0){"
        "els[j].classList.add('recallrx-spot');"
        "els[j].style.outline='3px solid #fb7185';"
        "els[j].style.boxShadow='0 0 0 6px rgba(251,113,133,.35)';"
        "els[j].scrollIntoView({behavior:'smooth',block:'center'});"
        "return;}}"
        "if(++tries<12)setTimeout(go,300);"
        "}catch(e){if(++tries<12)setTimeout(go,300);}}"
        "setTimeout(go,150);})();</script>", height=0)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        if st.button("Skip tour"):
            st.session_state.tour_done = True
            st.rerun()
    with c2:
        st.markdown(
            "<div style='text-align:center;color:#7dd3c0'>"
            + " ".join("●" if j == i else "○" for j in range(len(TOUR)))
            + "</div>", unsafe_allow_html=True)
    with c3:
        if st.button("Next →" if i < len(TOUR) - 1 else "Done ✓",
                     type="primary"):
            if i < len(TOUR) - 1:
                st.session_state.tour_step += 1
            else:
                st.session_state.tour_done = True
            st.rerun()


def vitals_html(case):
    v = case.get("vitals") or {}
    if not v:
        return ""
    flagged = {f for f, _ in red_flags(v)}
    cards = [
        ("hr", "HR (bpm)", v.get("hr", "—")),
        ("systolic_bp", "BP (mmHg)",
         f"{v.get('systolic_bp','—')}/{v.get('diastolic_bp','—')}"),
        ("glucose", "Glucose (mg/dL)", v.get("glucose", "—")),
        ("spo2", "SpO₂ (%)", f"{v.get('spo2','—')}%"),
    ]
    out = ['<div class="vitals">']
    for field, label, value in cards:
        cls = "vital flag" if field in flagged else "vital"
        badge = " 🚩 RED FLAG" if field in flagged else ""
        out.append(f'<div class="{cls}">{esc(label)}{badge}'
                   f"<b>{esc(value)}</b></div>")
    out.append("</div>")
    return "".join(out)


ZONE_MSG = {
    "Danger": ("You were sure, but you were wrong.<br>This is the most "
               "dangerous mistake — fix it first."),
    "Gap": ("This topic is still weak.<br>Now you know what to revise."),
    "Lucky": ("Correct, but you were not sure.<br>"
              "This will come back tomorrow."),
    "Solid": "Sure and correct.<br>This topic is solid.",
}


def start_case(case):
    st.session_state.update(case=case, step_i=0, selected=None,
                            confidence=None, checked=False, handover=None,
                            voice_spoken_for=None,
                            scroll_target="recallrx-case-anchor")
    st.session_state.voice_nonce += 1
    st.session_state.scroll_nonce += 1


def render_call(rotations):
    ss = st.session_state
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        rotation = st.selectbox("Rotation", list(rotations.keys()))
    with c2:
        topic = st.selectbox("Topic", rotations.get(rotation) or ["General"])
    with c3:
        ss.voice_on = st.toggle("🔊 Nurse voice", value=ss.voice_on)
    if ss.uploaded_assets:
        sugg = backend.suggest_topics(ss.uploaded_assets[2])
        if sugg:
            st.caption("Topics found in your book — tap one:")
            cols = st.columns(min(4, len(sugg)))
            for j, tname in enumerate(sugg):
                with cols[j % len(cols)]:
                    if st.button(tname, key=f"sugg-{j}"):
                        ss["custom_topic_box"] = tname
                        st.rerun()
    custom_topic = st.text_input(
        "✍️ What topic do you want to practise? (optional)",
        placeholder="e.g. Diabetes, Heart failure, Asthma", key="custom_topic_box")
    if custom_topic.strip():
        topic = custom_topic.strip()
        st.caption("✓ Your written topic will be used instead of the "
                   "rotation/topic dropdowns above.")
    else:
        st.caption("Leave blank to use the dropdowns above. If you write "
                   "a topic, it replaces them.")

    with st.expander("📚 Use your own book (optional)"):
        files = st.file_uploader(
            "Upload your book — PDF or page photos",
            type=["pdf", "jpg", "jpeg", "png"],
            accept_multiple_files=True, key="book_upload")
        if files:
            sig = ",".join(f.name for f in files)
            if ss.uploaded_name != sig:
                with st.spinner("Preparing your book..."):
                    pdfs = [f for f in files
                            if f.name.lower().endswith(".pdf")]
                    pics = [f for f in files if f not in pdfs]
                    if pdfs:
                        emb, idx, chunks, _n = \
                            backend.build_uploaded_assets(pdfs[0].getvalue())
                    else:
                        pages = backend.ocr_images(
                            [f.getvalue() for f in pics])
                        emb, idx, chunks = \
                            backend.build_assets_from_pages(pages)
                if idx is None:
                    st.warning("We could not read that file. Try a clearer "
                               "PDF or straight, well-lit page photos.")
                else:
                    ss.uploaded_assets = (emb, idx, chunks)
                    ss.uploaded_name = sig
                    st.success("Your book is ready. Pick a topic above, "
                               "then press Start practice.")
        elif ss.uploaded_name:
            st.success("Practising from your book.")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("📞 Start practice", type="primary"):
            with st.spinner("Writing MCQs from your book excerpts..."):
                mcqs, _chunks = backend.generate_mcqs(
                    topic, num_q=10, assets=ss.uploaded_assets)
                case = backend.mcqs_to_case(mcqs, topic, rotation)
                ss.generated_mcqs = mcqs
            if case is None:
                st.warning("Book/Groq not available — loading the demo case "
                           "so you can still practise.")
                case = load_golden_case()
            start_case(case)
            st.rerun()
    with b2:
        if st.button("▶ Try a sample case first"):
            start_case(load_golden_case())
            st.rerun()

    case = ss.case
    if not case:
        st.markdown(
            '<div class="phone"><div class="case">👆 New here? '
            "<b>Try a sample case first</b> — it takes one minute and "
            "needs no setup.</div></div>",
            unsafe_allow_html=True)
        return

    # Nurse voice: speak once per case (replay button re-speaks).
    if not ss.voice_on and ss.voice_spoken_for is not None:
        components.html(
            "<script>try{window.speechSynthesis.cancel();}catch(e){}</script>",
            height=0)
        ss.voice_spoken_for = None
    if ss.voice_on and ss.voice_spoken_for != case["id"]:
        nurse_voice(case.get("nurse_call", ""), ss.voice_nonce)
        ss.voice_spoken_for = case["id"]

    def render_voice_buttons(step):
        # Utility row at the bottom of the card, so it never sits
        # between the question and the options.
        v1, v2 = st.columns(2)
        with v1:
            if st.button("🔁 Replay nurse call", key="voice-replay"):
                ss.voice_nonce += 1
                nurse_voice(case.get("nurse_call", ""), ss.voice_nonce)
        with v2:
            if st.button("🔊 Read the question aloud", key="voice-read"):
                opts = ". ".join(
                    f"Option {letter}: {text}"
                    for letter, text in step["options"].items())
                ss.voice_nonce += 1
                nurse_voice(f"Question. {step['question']} {opts}",
                            ss.voice_nonce)

    with st.container(key="mcqcard"):
        st.markdown('<div id="recallrx-case-anchor"></div>',
                    unsafe_allow_html=True)
        if ss.scroll_target == "recallrx-case-anchor":
            scroll_to("recallrx-case-anchor", ss.scroll_nonce)
            ss.scroll_target = None
        steps = case["steps"]
        i = ss.step_i
        if i >= len(steps):
            ss.handover = handover_summary(ss.attempts, ss.cases_done)
            st.success("Case complete. Open My Progress to see where you were "
                       "confidently wrong.")
            st.markdown(f'<div class="explain"><b>📋 Shift handover</b><br>'
                        f"{esc(ss.handover)}</div>", unsafe_allow_html=True)
            return

        step = steps[i]
        pct = int(100 * i / len(steps)) if not ss.checked else int(
            100 * (i + 1) / len(steps))
        case_card = ""
        if str(case.get("case_text", "")).strip():
            case_card = ('<div class="casecard">'
                         '<span class="seclabel">📋 Case</span>'
                         f'<div class="casetext">{esc(case["case_text"])}</div>'
                         "</div>")
        st.markdown(
            f'<div class="progress"><i style="width:{pct}%"></i></div>'
            f'<div class="step"><span>📞 {esc(case["title"])}</span>'
            f"<span>📝 MCQ · Step {i + 1} / {len(steps)}</span></div>"
            + vitals_html(case),
            unsafe_allow_html=True)
        if case.get("is_demo"):
            st.caption("Demo case — fictional, for practice. "
                       "No book citation is shown for demo content.")
        st.markdown(
            case_card
            + '<div class="qcard"><span class="seclabel">❓ Question</span>'
            + f'<div class="q">{esc(step["question"])}</div></div>',
            unsafe_allow_html=True)

        # Nurse also reads the MCQ aloud: question + options, once per step.
        spoken_key = f"{case['id']}-{i}"
        if ss.voice_on and ss.get("mcq_spoken_for") != spoken_key:
            opts = ". ".join(
                f"Option {letter}: {text}"
                for letter, text in step["options"].items())
            ss.voice_nonce += 1
            nurse_voice(f"Question. {step['question']} {opts}", ss.voice_nonce)
            ss["mcq_spoken_for"] = spoken_key
        # Options A-D. NOTE: pure-Streamlit rendering means option text is in
        # the page; the correct answer key itself is only revealed after
        # Check. For strict answer privacy, move this block into a
        # declare_component that receives options without correct_answer.
        st.markdown('<div class="opthead">✏️ Choose one answer</div>',
                    unsafe_allow_html=True)
        opt_css = ""
        if ss.checked:
            opt_css += (f".st-key-opt-{step['correct_answer']} button{{"
                        "background:linear-gradient(145deg,#059669,#047857) !important;"
                        "border:2px solid #34d399 !important;color:#fff !important}")
            if ss.selected and ss.selected != step["correct_answer"]:
                opt_css += (f".st-key-opt-{ss.selected} button{{"
                            "background:linear-gradient(145deg,#9f1239,#881337) !important;"
                            "border:2px solid #fb7185 !important;color:#fff !important}")
        elif ss.selected:
            opt_css += (f".st-key-opt-{ss.selected} button{{"
                        "background:linear-gradient(145deg,#14b8a6,#0d9488) !important;"
                        "border:2px solid #2dd4bf !important;color:#fff !important}")
        if opt_css:
            st.markdown(f"<style>{opt_css}</style>", unsafe_allow_html=True)
        for letter in "ABCD":
            # Letter badge is drawn by CSS ::before per st-key-opt-<letter>.
            label = step["options"].get(letter, "")
            if ss.checked:
                if letter == step["correct_answer"]:
                    label += "  ✓"
                elif letter == ss.selected:
                    label += "  ✗"
            if st.button(label, key=f"opt-{letter}",
                         disabled=ss.checked, use_container_width=True):
                ss.selected = letter
                st.rerun()

        if not ss.checked:
            st.markdown('<div class="confhead">🎯 How sure are you about '
                        'your answer?</div>', unsafe_allow_html=True)
            st.caption("Scoring: Sure = 90% · Not sure = 55% · Guess = 25%. "
                       "My progress compares this with how often you are right.")
            conf_names = ["Sure", "Not sure", "Guess"]
            if ss.confidence in conf_names:
                ci = conf_names.index(ss.confidence)
                st.markdown(
                    f"<style>.st-key-conf-{ci} button{{"
                    "background:linear-gradient(145deg,#14b8a6,#0d9488) !important;"
                    "border:2px solid #2dd4bf !important;color:#fff !important}"
                    "</style>", unsafe_allow_html=True)
            cols = st.columns(3)
            for ci, (col, (name, sub)) in enumerate(zip(cols, [
                    ("Sure", "I am certain"), ("Not sure", "some doubt"),
                    ("Guess", "guessing")])):
                with col:
                    mark = "● " if ss.confidence == name else ""
                    if st.button(f"{mark}{name}\n{sub}", key=f"conf-{ci}"):
                        ss.confidence = name
                        st.rerun()
            ready = bool(ss.selected and ss.confidence)
            if not ready:
                st.caption("Pick an answer above, then tell us how sure you "
                           "are — then Check answer will switch on."
                           if not ss.selected else
                           "Now tell us how sure you are — then Check answer "
                           "will switch on.")
            if st.button("Check answer ✓", type="primary", key="check-answer-btn",
                         disabled=not ready):
                correct = ss.selected == step["correct_answer"]
                zone = classify_zone(ss.confidence, correct)
                ss.attempts.append({
                    "id": step["id"], "concept": step["concept"],
                    "topic": case.get("topic", ""), "confidence": ss.confidence,
                    "selected": ss.selected, "correct": correct, "zone": zone,
                })
                ss.checked = True
                ss.scroll_target = "recallrx-feedback-anchor"
                ss.scroll_nonce += 1
                st.rerun()
            render_voice_buttons(step)
            return

        # ---- feedback ----
        st.markdown('<div id="recallrx-feedback-anchor"></div>',
                    unsafe_allow_html=True)
        if ss.scroll_target == "recallrx-feedback-anchor":
            scroll_to("recallrx-feedback-anchor", ss.scroll_nonce)
            ss.scroll_target = None
        correct = ss.selected == step["correct_answer"]
        zone = classify_zone(ss.confidence, correct)
        st.markdown(
            f'<div class="banner {zone}">{zone.upper()} ZONE'
            f'<div style="font-weight:500;font-size:13px;margin-top:7px;'
            f'line-height:1.55">{ZONE_MSG[zone]}</div></div>',
            unsafe_allow_html=True)
        if not correct:
            st.markdown(
                '<div class="compare">'
                f'<div class="you"><b>Your answer</b><br>{esc(ss.selected)}. '
                f'{esc(step["options"][ss.selected])}</div>'
                f'<div class="right2"><b>Correct answer</b><br>'
                f'{esc(step["correct_answer"])}. '
                f'{esc(step["options"][step["correct_answer"]])}</div></div>',
                unsafe_allow_html=True)
        pages = step.get("source_pages") or []
        chips = "".join(f'<span class="pg">📖 Robbins, page {esc(p)} '
                        f"✓ verified</span>" for p in pages)
        if not pages and not case.get("is_demo"):
            chips = '<span class="pg">Source page unavailable</span>'
        quote = str(step.get("supporting_quote", "") or "").strip()
        if quote and not case.get("is_demo"):
            qpage = step.get("supporting_page") or (pages[0] if pages else "")
            quote_html = (
                '<div class="explain"><b>📖 Exact sentence from your book'
                + (f" (page {esc(qpage)})" if qpage else "") + ":</b><br>"
                f"<i>“{esc(quote)}”</i></div>")
        elif case.get("is_demo"):
            quote_html = ('<div class="explain"><b>Demo explanation</b> — '
                          "fictional practice case, so no textbook quote or "
                          "page is shown.</div>")
        else:
            quote_html = ""
        st.markdown(
            f'<div class="explain"><b>Why:</b> {esc(step["explanation"])}'
            f"<br>{chips}</div>" + quote_html, unsafe_allow_html=True)
        last = i + 1 >= len(steps)
        if st.button("Finish case →" if last else "Next step →", type="primary"):
            ss.scroll_target = "recallrx-case-anchor"
            ss.scroll_nonce += 1
            ss.step_i += 1
            ss.selected = None
            ss.confidence = None
            ss.checked = False
            if last:
                ss.cases_done += 1
                ss.streak = ss.cases_done
            st.rerun()
        render_voice_buttons(step)


def render_mirror():
    ss = st.session_state
    overall, per = calibration(ss.attempts)
    st.markdown('<h1 class="hero">Your calibration mirror</h1>',
                unsafe_allow_html=True)
    if not ss.attempts:
        st.markdown(
            '<div class="sub">Answer a 3 AM Call case first — your mirror '
            "will show how sure you felt vs how right you were.</div>",
            unsafe_allow_html=True)
        return
    st.caption("How scoring works: Sure = 90%, Not sure = 55%, "
               "Guess = 25%. Gap = average stated confidence − accuracy. "
               "Positive gap = overconfident.")
    if overall["n"] < 10:
        st.caption(f"Based on {plural(overall['n'], 'question')} so far — "
                   "answer more for a reliable mirror. Small numbers "
                   "swing a lot.")
    gap_pct = overall["gap"] * 100
    sign = "+" if gap_pct >= 0 else ""
    if gap_pct >= 10:
        gap_color, gap_label = "#fb7185", "overconfidence gap"
    elif gap_pct > -10:
        gap_color, gap_label = "#2dd4bf", "gap — well calibrated"
    else:
        gap_color = "#34d399"
        gap_label = "underconfidence gap — you knew more than you felt"
    st.markdown(
        f'<div class="sub">You felt {overall["confidence"]*100:.0f}% sure. '
        f'You were {overall["accuracy"]*100:.0f}% right.</div>'
        f'<div class="big">{sign}{gap_pct:.0f}'
        f'<span style="color:{gap_color}">%</span></div>'
        f'<div class="sub">{gap_label}</div>',
        unsafe_allow_html=True)
    for label, value, color in [
            ("You thought", overall["confidence"], "#f43f5e"),
            ("Reality", overall["accuracy"], "#14b8a6")]:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;'
            f'margin:8px 0;font-size:12px"><span style="width:88px;'
            f'color:#7dd3c0">{label}</span><div style="flex:1;height:15px;'
            f'background:#0a3530;border-radius:9px;overflow:hidden">'
            f'<div style="height:100%;width:{value*100:.0f}%;'
            f'background:{color};border-radius:9px"></div></div>'
            f"<span>{value*100:.0f}%</span></div>",
            unsafe_allow_html=True)
    zone_cls = {"Danger": "D", "Gap": "G", "Solid": "S", "Lucky": "L"}
    zone_note = {"Danger": "Danger — fix this first",
                 "Gap": "Gap — revise today",
                 "Solid": "Solid — reliable",
                 "Lucky": "Lucky — shaky, will return"}
    for row in per:
        z = row["last_zone"]
        st.markdown(
            f'<div class="tile {zone_cls[z]}"><b>{esc(row["concept"])}</b>'
            f'<br><small>{zone_note[z]} • gap {row["gap"]*100:+.0f}%'
            f'{" • " + plural(row["danger_count"], "danger hit") if row["danger_count"] else ""}'
            "</small></div>", unsafe_allow_html=True)
    # Export (Abdul's export feature, kept): attempts CSV + Anki txt
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=[
        "id", "concept", "topic", "confidence", "selected", "correct", "zone"])
    writer.writeheader()
    writer.writerows(ss.attempts)
    st.download_button("⬇ Export attempts (CSV)", buf.getvalue(),
                       file_name="recallrx_attempts.csv", mime="text/csv")
    revise = [r for r in per if r["last_zone"] in ("Danger", "Gap")]
    if revise:
        anki = "\n".join(
            f"Revise: {r['concept']}\tZone: {r['last_zone']}. "
            "Re-read this in your textbook." for r in revise)
        st.download_button("⬇ Export Danger/Gap to Anki", anki,
                           file_name="recallrx_anki.txt", mime="text/plain")
    if ss.generated_mcqs:
        st.download_button(
            "⬇ Export generated MCQs (CSV)",
            backend.mcqs_to_csv(ss.generated_mcqs),
            file_name="recallrx_mcqs.csv", mime="text/csv")
        st.download_button(
            "⬇ Export generated MCQs (JSON)",
            json.dumps(ss.generated_mcqs, indent=2),
            file_name="recallrx_mcqs.json", mime="application/json")
    st.markdown(
        f'<div class="explain"><b>📋 Shift handover</b><br>'
        f'{esc(handover_summary(ss.attempts, ss.cases_done))}</div>',
        unsafe_allow_html=True)


def render_explain():
    st.markdown('<h1 class="hero">Ask your book</h1>'
                '<div class="sub">Cited explanation from Robbins — '
                "page numbers come from retrieval, never invented.</div>",
                unsafe_allow_html=True)
    question = st.text_input("What do you want to revise?",
                             value="Diabetic ketoacidosis")
    with st.expander("Retrieval settings"):
        top_k = st.slider("Excerpts to retrieve", 2, 10, 6)
        skip_toc = st.toggle("Skip table-of-contents noise", value=True)
    if st.button("Explain", type="primary"):
        with st.spinner("Searching your book..."):
            text, chunks = backend.ask_book(
                question, top_k=top_k, skip_toc=skip_toc,
                assets=st.session_state.uploaded_assets)
        if text is None:
            st.warning("Book index not available here. Copy book.index + "
                       "chunks.pkl from Abdul's repo (keep them private) "
                       "to enable this tab. The demo case still works.")
        else:
            st.markdown('<div id="recallrx-explain-anchor"></div>',
                        unsafe_allow_html=True)
            st.session_state.scroll_nonce += 1
            scroll_to("recallrx-explain-anchor",
                      st.session_state.scroll_nonce)
            st.markdown('<div class="explain">'
                        + esc(text).replace("\n", "<br>") + "</div>",
                        unsafe_allow_html=True)
            with st.expander("Retrieved excerpts (with scores)"):
                for c in chunks:
                    st.markdown(
                        f"**PDF p. {esc(c.get('page'))}** · "
                        f"score {c['score']:.3f}\n\n{esc(c['text'][:800])}")


def main():
    init_state()
    ss = st.session_state
    danger_now = bool(
        ss.checked and ss.case and ss.step_i < len(ss.case["steps"])
        and ss.selected
        and classify_zone(ss.confidence or "Guess",
                          ss.selected == ss.case["steps"][ss.step_i]
                          ["correct_answer"]) == "Danger")
    background_component(danger_now)
    st.markdown(CSS, unsafe_allow_html=True)
    header = ('<div class="headerbar"><div class="logo"><b>Recall</b>'
              '<span>Rx</span> 🩺</div>'
              '<div class="tag">Know what you don\'t know</div></div>')
    if ss.tour_choice is not None:
        header += ('<h1 class="hero">Revision for house officers</h1>'
                   '<div class="sub">Read the case, pick your answer, '
                   "and tell us how sure you are.</div>")
        if ss.cases_done or ss.attempts:
            header += (
                f'<div class="sub">🔥 {plural(ss.cases_done, "case")} '
                f"completed · {plural(len(ss.attempts), 'question')} "
                "answered this session</div>"
                '<div class="progress"><i style="width:'
                + str(min(100, ss.cases_done * 20)) + '%"></i></div>')
    st.markdown(header, unsafe_allow_html=True)
    if ss.tour_choice is None:
        st.markdown(
            '<div class="phone" style="text-align:center;padding:34px 22px">'
            '<div style="font-size:44px">🩺</div>'
            '<h2 style="margin:8px 0">Welcome to RecallRx</h2>'
            '<div class="sub">Practise from your own book, and find out '
            'where you are sure but wrong.</div>'
            '<p style="font-size:17px;margin-top:16px">Would you like a '
            'quick tour first?</p></div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Yes, show me the tour", type="primary"):
                ss.tour_choice = "yes"
                st.rerun()
        with c2:
            if st.button("No, take me straight in"):
                ss.tour_choice = "no"
                ss.tour_done = True
                st.rerun()
        return
    render_tour()
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    with st.container(key="mainnav"):
        nav = st.columns(3, gap='medium')
        for col, (key, label) in zip(nav, [("call", "📞 Practise"),
                                           ("mirror", "🪞 My progress"),
                                           ("explain", "📖 Ask a question")]):
            with col:
                if st.button(label, type="primary" if ss.screen == key
                             else "secondary"):
                    ss.screen = key
                    st.rerun()
    rotations = load_rotations()
    if ss.screen == "call":
        render_call(rotations)
    elif ss.screen == "mirror":
        render_mirror()
    else:
        render_explain()
    st.markdown(
        '<div class="foot">RecallRx is a revision tool. All cases are '
        "fictional. For learning only — never for treating real patients. Review with a qualified medical person.</div>",
        unsafe_allow_html=True)


if __name__ == "__main__":
    main()
