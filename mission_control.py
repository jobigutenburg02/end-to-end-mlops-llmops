"""
SutlejPay MISSION CONTROL: the live room scoreboard (facilitator only, for the projector)
==========================================================================================
Shows every team's progress live, cricket-scoreboard style: experiments logged, champions
registered, decisions served, drift alerts, promotions, rollback times and Sahayak messages.

Setup (facilitator laptop, shared-server mode):
  1. python start_mlflow.py --shared          (window 1; everyone points workshop_config.txt at this machine)
  2. python mission_control.py                (window 2)
  3. Open http://127.0.0.1:8050 on the projector, full screen (F11)

Options:  http://127.0.0.1:8050/?wall=off    hides the Sahayak message wall
Works only when teams log to the SAME MLflow server. Participants do nothing extra.
"""
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from common import TRACKING_URI

client = MlflowClient(tracking_uri=TRACKING_URI)
app = FastAPI(title="SutlejPay Mission Control")
_cache = {"at": 0.0, "state": None}
_lock = threading.Lock()

CHEERS = {
    "experiment": ["{t} logs {m}: ₹{c} lakh", "{t} is on the scoreboard with {m} (₹{c} lakh)"],
    "padosi": ["{t} tried padosi ka model: ₹{c} lakh. Fancy coaching, no result!"],
    "register": ["{t} registers version {v}. Model ka Aadhaar card ban gaya!"],
    "traffic": ["{t} opened the dukaan: {d} decisions served", "{t} served {d} {s} decisions"],
    "alert": ["Arre baap re! {t} spots the Diwali drift ({f} PSI {p})", "DRIFT ALERT at {t}: {f} PSI {p}"],
    "retrain": ["{t} trains a Diwali challenger: saves ₹{s} lakh"],
    "promote": ["Badhaai ho! {t} has a new @champion: version {v}"],
    "rollback": ["What a reflex! {t} rolls back in {s} s, faster than a Mumbai local!",
                 "{t}: Ctrl+Z for production in {s} s"],
    "prompt_eval": ["{t} evaluates Sahayak prompt v{v}"],
    "gate_yes": ["Shabash! {t}'s Sahayak v{v} passes the gate and goes live"],
    "gate_no": ["Villain caught! {t}'s risky prompt v{v} was blocked at the gate"],
}


def cheer(kind, **kw):
    rnd = random.Random(f"{kind}{sorted(kw.items())}")  # stable wording per event
    return rnd.choice(CHEERS[kind]).format(**kw)


def runs(exp_id):
    if exp_id is None:
        return []
    return client.search_runs([exp_id], max_results=300, order_by=["attributes.start_time ASC"])


def build_state():
    exps = client.search_experiments(filter_string="name LIKE 'sutlejpay-%'", max_results=1000)
    teams = {}
    for e in exps:
        kind, _, team = e.name.partition("/")
        if team:
            teams.setdefault(team, {})[kind] = e.experiment_id

    board, events, wall = [], [], []
    room = {"teams": len(teams), "runs": 0, "decisions": 0, "alerts": 0, "rollbacks": 0}
    awards = {"rollback": None, "drift": None, "sahayak": None}

    for team, ids in sorted(teams.items()):
        t = {"team": team, "stages": {}, "best_cost": None, "saving": None, "rollback": None, "runs": 0}

        # ---- Lab 1 and Lab 4b: experiments and the Diwali retrain
        for r in runs(ids.get("sutlejpay-credit-risk")):
            m, tags, ts = r.data.metrics, r.data.tags, r.info.start_time
            name = tags.get("mlflow.runName", "run")
            if tags.get("stage") == "experiment" and "business_cost_lakh" in m:
                t["runs"] += 1
                c = round(m["business_cost_lakh"], 1)
                t["best_cost"] = c if t["best_cost"] is None else min(t["best_cost"], c)
                kind = "padosi" if "padosi" in name else "experiment"
                events.append((ts, team, "track", cheer(kind, t=team, m=name, c=c)))
            if tags.get("stage") == "retrain" and "diwali_test_cost_lakh" in m:
                s = round(m["champion_diwali_test_cost_lakh"] - m["diwali_test_cost_lakh"], 1)
                t["saving"] = s
                events.append((ts, team, "fix", cheer("retrain", t=team, s=s)))
        t["stages"]["track"] = t["runs"] > 0
        room["runs"] += t["runs"]

        # ---- Lab 2: registry
        try:
            rm = client.get_registered_model(f"sutlejpay-credit-risk-{team}")
            aliases = dict(rm.aliases or {})
            t["champion"] = aliases.get("champion")
            t["stages"]["register"] = "champion" in aliases
            for mv in client.search_model_versions(f"name='sutlejpay-credit-risk-{team}'"):
                if str(mv.version) == "1":
                    events.append((mv.creation_timestamp, team, "register", cheer("register", t=team, v=mv.version)))
        except MlflowException:
            t["champion"] = None
            t["stages"]["register"] = False

        # ---- Labs 3 and 4: traffic, health checks, promote, rollback
        for r in runs(ids.get("sutlejpay-monitoring")):
            m, tags, ts = r.data.metrics, r.data.tags, r.info.start_time
            ev = tags.get("event")
            if ev == "traffic":
                d = int(m.get("decisions", 0))
                room["decisions"] += d
                t["stages"]["deploy"] = True
                events.append((ts, team, "deploy", cheer("traffic", t=team, d=d, s=tags.get("scenario", ""))))
            elif ev == "health_check" or r.data.tags.get("mlflow.runName", "").startswith("health-check"):
                t["stages"]["deploy"] = True
                if m.get("alerts", 0) > 0:
                    psis = {k[4:]: v for k, v in m.items() if k.startswith("psi_")}
                    f, p = max(psis.items(), key=lambda kv: kv[1]) if psis else ("a feature", 0)
                    if not t["stages"].get("drift"):
                        room["alerts"] += 1
                        events.append((ts, team, "drift", cheer("alert", t=team, f=f, p=f"{p:.2f}")))
                        if awards["drift"] is None or ts < awards["drift"][1]:
                            awards["drift"] = (team, ts)
                    t["stages"]["drift"] = True
            elif ev == "promote":
                t["stages"]["fix"] = True
                events.append((ts, team, "fix", cheer("promote", t=team, v=tags.get("to_version"))))
            elif ev == "rollback":
                s = round(m.get("rollback_seconds", 0), 2)
                room["rollbacks"] += 1
                t["rollback"] = s if t["rollback"] is None else min(t["rollback"], s)
                events.append((ts, team, "fix", cheer("rollback", t=team, s=f"{s:.1f}")))
                if awards["rollback"] is None or s < awards["rollback"][1]:
                    awards["rollback"] = (team, s)

        # ---- Lab 5: Sahayak
        seen = set()
        for r in runs(ids.get("sutlejpay-sahayak")):
            tags, ts = r.data.tags, r.info.start_time
            if tags.get("event") == "prompt_gate":
                v = tags.get("prompt_version")
                if tags.get("promoted") == "yes":
                    t["stages"]["hinglish"] = True
                    events.append((ts, team, "llm", cheer("gate_yes", t=team, v=v)))
                    wall.append((ts, team, tags.get("sample_message", "")))
                    if awards["sahayak"] is None or ts < awards["sahayak"][1]:
                        awards["sahayak"] = (team, ts)
                else:
                    events.append((ts, team, "llm", cheer("gate_no", t=team, v=v)))
            elif "prompt_version" in tags:
                t["stages"]["sahayak"] = True
                v = tags["prompt_version"]
                if v not in seen:
                    seen.add(v)
                    events.append((ts, team, "llm", cheer("prompt_eval", t=team, v=v)))

        order = ["track", "register", "deploy", "drift", "fix", "sahayak", "hinglish"]
        t["score"] = sum(bool(t["stages"].get(k)) for k in order)
        t["stages"] = {k: bool(t["stages"].get(k)) for k in order}
        board.append(t)

    board.sort(key=lambda x: (-x["score"], x["best_cost"] or 1e9, x["team"]))
    events.sort(key=lambda e: e[0], reverse=True)
    wall.sort(key=lambda w: w[0], reverse=True)
    return {
        "updated": time.strftime("%H:%M:%S"), "room": room, "board": board,
        "events": [{"ts": e[0], "team": e[1], "kind": e[2], "text": e[3]} for e in events[:11]],
        "wall": [{"team": w[1], "message": w[2]} for w in wall[:4]],
        "awards": {"rollback": awards["rollback"] and {"team": awards["rollback"][0], "value": f"{awards['rollback'][1]:.2f} s"},
                   "drift": awards["drift"] and {"team": awards["drift"][0], "value": "first to spot it"},
                   "sahayak": awards["sahayak"] and {"team": awards["sahayak"][0], "value": "first Hinglish v3 live"}},
    }


@app.get("/api/state")
def state():
    with _lock:
        if time.time() - _cache["at"] > 4 or _cache["state"] is None:
            try:
                _cache["state"] = build_state()
            except Exception as e:  # keep the screen alive if the server hiccups
                if _cache["state"] is None:
                    _cache["state"] = {"error": str(e)}
            _cache["at"] = time.time()
        return JSONResponse(_cache["state"])


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>SutlejPay Mission Control · From Notebook to Production</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--ink:#0F1B2D;--ink2:#17263D;--line:#2A3D58;--paper:#F5F3EC;--soft:#B9C6D3;--teal:#4FD1C5;--saffron:#F2A33A;--red:#F87171;--green:#6EE7A8}
*{box-sizing:border-box}body{margin:0;background:var(--ink);color:var(--paper);font-family:Inter,Arial,sans-serif;padding:22px 32px}
h1{font-family:'Space Grotesk',Arial,sans-serif;font-size:40px;margin:0}.sub{color:var(--soft);font-size:18px}
.top{display:flex;justify-content:space-between;align-items:center;margin-bottom:20px}
.live{display:inline-flex;align-items:center;gap:10px;font-weight:600;color:var(--red);font-size:20px}
.dot{width:14px;height:14px;border-radius:50%;background:var(--red);animation:pulse 1.2s infinite}
@keyframes pulse{50%{opacity:.25}}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:16px;margin-bottom:20px}
.stat{background:var(--ink2);border:1px solid var(--line);border-radius:14px;padding:14px 18px}
.stat .k{color:var(--soft);font-size:15px;text-transform:uppercase;letter-spacing:.08em}.stat .v{font-family:'Space Grotesk';font-size:36px;font-weight:700;color:var(--saffron)}
.grid{display:grid;grid-template-columns:1.6fr 1fr;gap:20px}
.panel{background:var(--ink2);border:1px solid var(--line);border-radius:14px;padding:16px 20px}
.panel h2{font-family:'Space Grotesk';font-size:22px;margin:0 0 10px;color:var(--teal)}
table{width:100%;border-collapse:collapse;font-size:18px}th{text-align:left;color:var(--soft);font-weight:600;font-size:14px;text-transform:uppercase;letter-spacing:.06em;padding:6px}
td{padding:8px 6px;border-top:1px solid var(--line)}td.team{font-weight:600;font-size:20px}
.pips{display:flex;gap:5px}.pip{font-size:12px;font-weight:700;padding:5px 7px;border-radius:6px;background:#22324A;color:#5D7290;white-space:nowrap}
.pip.on{background:var(--teal);color:var(--ink)}.pip.on.hot{background:var(--saffron)}
.feed div{padding:8px 0;border-top:1px solid var(--line);font-size:18px;line-height:1.35}
.feed .new{animation:flash 2s}@keyframes flash{from{background:#3B4F2A}}
.tag{display:inline-block;font-size:12px;font-weight:700;padding:2px 7px;border-radius:5px;margin-right:8px;background:#22324A;color:var(--soft);vertical-align:2px}
.tag.drift{background:var(--red);color:var(--ink)}.tag.fix{background:var(--green);color:var(--ink)}.tag.llm{background:var(--saffron);color:var(--ink)}
.awards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:20px}
.award .k{color:var(--saffron);font-weight:700;font-size:15px;letter-spacing:.06em}.award .v{font-size:22px;font-weight:600;margin-top:4px}.award .s{color:var(--soft)}
.wall{margin-top:20px}.msg{background:#0B1524;border-left:5px solid var(--saffron);border-radius:8px;padding:10px 14px;margin-top:10px;font-size:17px}
.msg b{color:var(--teal)}.err{color:var(--red);font-size:20px}
</style></head><body>
<div class="top"><div><h1>SutlejPay Mission Control</h1><div class="sub">IIT Ropar · MLOps + LLMOps workshop · every team, live</div></div>
<div style="text-align:right"><div class="live"><span class="dot"></span>LIVE</div><div class="sub" id="upd"></div></div></div>
<div class="stats" id="stats"></div>
<div class="grid"><div class="panel"><h2>Scoreboard</h2><table id="board"></table></div>
<div class="panel feed"><h2>Live commentary</h2><div id="feed"></div></div></div>
<div class="awards" id="awards"></div>
<div class="wall panel" id="wallbox"><h2>Sahayak wall: messages that passed the gate</h2><div id="wall"></div></div>
<script>
const hideWall = new URLSearchParams(location.search).get('wall') === 'off';
if (hideWall) document.getElementById('wallbox').style.display = 'none';
const seen = new Set();
function el(tag, cls, text){const e=document.createElement(tag); if(cls) e.className=cls; if(text!==undefined) e.textContent=text; return e;}
const STAGES=[["track","TRACK"],["register","REGISTER"],["deploy","DEPLOY"],["drift","DRIFT"],["fix","FIX"],["sahayak","SAHAYAK"],["hinglish","★ HINGLISH"]];
async function tick(){
  let s; try{ s = await (await fetch('/api/state')).json(); }catch(e){ return; }
  if (s.error){ document.getElementById('upd').textContent = 'MLflow not reachable: ' + s.error; return; }
  document.getElementById('upd').textContent = 'updated ' + s.updated;
  const st=document.getElementById('stats'); st.replaceChildren();
  [["Teams",s.room.teams],["Experiments logged",s.room.runs],["Loan decisions served",s.room.decisions.toLocaleString('en-IN')],["Drift alerts",s.room.alerts],["Rollbacks",s.room.rollbacks]].forEach(([k,v])=>{const d=el('div','stat');d.append(el('div','k',k),el('div','v',String(v)));st.append(d);});
  const b=document.getElementById('board'); b.replaceChildren();
  const h=el('tr'); ["#","Team","Progress","Lab 1 best","Diwali saving","Rollback"].forEach(x=>h.append(el('th',null,x))); b.append(h);
  s.board.forEach((t,i)=>{const r=el('tr'); r.append(el('td',null,String(i+1)), el('td','team',t.team));
    const pc=el('td'), p=el('div','pips'); STAGES.forEach(([k,l])=>p.append(el('span','pip'+(t.stages[k]?' on'+(k==='hinglish'||k==='drift'?' hot':''):''),l))); pc.append(p); r.append(pc);
    r.append(el('td',null,t.best_cost!=null?'₹'+t.best_cost+' L':'–'), el('td',null,t.saving!=null?'₹'+t.saving+' L':'–'), el('td',null,t.rollback!=null?t.rollback.toFixed(2)+' s':'–')); b.append(r);});
  const f=document.getElementById('feed'); f.replaceChildren();
  s.events.forEach(e=>{const key=e.ts+e.text; const d=el('div',seen.has(key)?'':'new'); seen.add(key);
    d.append(el('span','tag '+e.kind,e.kind.toUpperCase()), document.createTextNode(e.text)); f.append(d);});
  const a=document.getElementById('awards'); a.replaceChildren();
  [["MUMBAI LOCAL AWARD · fastest rollback",s.awards.rollback],["DRIFT DETECTIVE · first alert",s.awards.drift],["SAHAYAK SAMMAN · first Hinglish live",s.awards.sahayak]].forEach(([k,v])=>{
    const d=el('div','panel award'); d.append(el('div','k',k), el('div','v',v?v.team:'up for grabs'), el('div','s',v?v.value:'')); a.append(d);});
  const w=document.getElementById('wall'); w.replaceChildren();
  if(!s.wall.length) w.append(el('div','sub','No Hinglish Sahayak yet. Lab 5, Exercise 6 unlocks this wall.'));
  s.wall.forEach(m=>{const d=el('div','msg'); d.append(el('b',null,m.team+': '), document.createTextNode(m.message)); w.append(d);});
}
tick(); setInterval(tick, 4000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE


if __name__ == "__main__":
    print(f"Mission Control reading {TRACKING_URI}")
    print("Open http://127.0.0.1:8050 on the projector (F11 for full screen). Ctrl+C to stop.")
    uvicorn.run(app, host="0.0.0.0", port=8050, log_level="warning")
