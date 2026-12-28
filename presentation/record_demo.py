"""Drive the Streamlit demo in headless Chrome (CDP) and save one screenshot per scene.

Start the app first: streamlit run app.py --server.port 8502 --client.toolbarMode minimal
Then: python presentation/record_demo.py && python presentation/build_demo_video.py (macOS: uses `say`).
"""
import base64, json, subprocess, sys, time, urllib.request
from pathlib import Path
import websocket

OUT = Path(__file__).parent / "demo_frames" / "shots"; OUT.mkdir(exist_ok=True)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
URL = "http://localhost:8502"
PORT = 9333
W, H = 1600, 900

proc = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", f"--window-size={W},{H}",
                         "--hide-scrollbars", "--force-device-scale-factor=1.2",
                         f"--user-data-dir={Path(__file__).parent / 'demo_frames' / 'chrome-profile'}", "about:blank"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(50):
    try:
        tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
        page = next(t for t in tabs if t["type"] == "page"); break
    except Exception:
        time.sleep(0.2)
ws = websocket.create_connection(page["webSocketDebuggerUrl"], max_size=None)
_id = 0

def cdp(method, **params):
    global _id
    _id += 1
    ws.send(json.dumps({"id": _id, "method": method, "params": params}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == _id:
            if "error" in msg: raise RuntimeError(f"{method}: {msg['error']}")
            return msg.get("result", {})

def js(expr):
    r = cdp("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
    if "exceptionDetails" in r: raise RuntimeError(r["exceptionDetails"])
    return r["result"].get("value")

def wait_idle(extra=1.0, timeout=60):
    time.sleep(0.6)
    t0 = time.time()
    while time.time() - t0 < timeout:
        busy = js("""(() => {
          const s = document.querySelector('[data-testid="stStatusWidget"]');
          const running = s && /Running|Stop/i.test(s.innerText);
          return running || !!document.querySelector('[data-testid="stSpinner"]') ||
                 !document.querySelector('[data-testid="stMetric"], [data-testid="stAlert"], [data-testid="stMarkdownContainer"]');
        })()""")
        if not busy: break
        time.sleep(0.3)
    time.sleep(extra)

def click_rect(r):
    x, y = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
    for t in ("mouseMoved", "mousePressed", "mouseReleased"):
        cdp("Input.dispatchMouseEvent", type=t, x=x, y=y, button="left", clickCount=1)

RECT = "(el => { if(!el) return null; el.scrollIntoView({block:'center'}); const r = el.getBoundingClientRect(); return {x:r.x, y:r.y, w:r.width, h:r.height}; })"

def click(selector_js):
    r = js(f"{RECT}({selector_js})")
    if not r: raise RuntimeError(f"not found: {selector_js}")
    time.sleep(0.2)
    r = js(f"{RECT}({selector_js})")
    click_rect(r)

def by_text(sel, text):
    return f"[...document.querySelectorAll({json.dumps(sel)})].find(e => e.innerText.trim() === {json.dumps(text)})"

def radio(label):
    click(by_text('[data-testid="stSidebar"] label', label)); wait_idle()

def selectbox(label, option):
    box = f"[...document.querySelectorAll('[data-testid=\"stSelectbox\"]')].find(e => e.innerText.includes({json.dumps(label)})).querySelector('input')"
    click(box); time.sleep(0.6)
    click(by_text('[role="option"]', option)); wait_idle()

def tab(name):
    click(by_text('[role="tab"]', name)); wait_idle(0.8)

def set_text(index, text):
    sel = f"document.querySelectorAll('textarea')[{index}]"
    click(sel)
    js(f"{sel}.select()")
    cdp("Input.dispatchKeyEvent", type="keyDown", key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
    cdp("Input.dispatchKeyEvent", type="keyUp", key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
    if text:
        cdp("Input.insertText", text=text)
    click("document.querySelector('h1')")  # blur commits the text area
    wait_idle()

def scroll_to(selector_js, block="start"):
    js(f"(el => el && el.scrollIntoView({{block:{json.dumps(block)}}}))({selector_js})"); time.sleep(0.8)

def top():
    js("(document.querySelector('[data-testid=\"stMain\"]')||document.scrollingElement).scrollTo(0,0); window.scrollTo(0,0)")
    time.sleep(0.6)

def shot(name):
    js("document.activeElement && document.activeElement.blur()")
    data = cdp("Page.captureScreenshot", format="png")["data"]
    (OUT / f"{name}.png").write_bytes(base64.b64decode(data)); print("shot", name, flush=True)

cdp("Page.enable"); cdp("Runtime.enable")
cdp("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1.2, mobile=False)
cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
cdp("Page.navigate", url=URL)
time.sleep(4); wait_idle(2.5, timeout=180)
# hide Streamlit's own header decoration so the recording is clean
js("const s=document.createElement('style'); s.textContent='[data-testid=\"stHeader\"]{display:none} [data-testid=\"stDecoration\"]{display:none}'; document.head.appendChild(s)")
time.sleep(0.5)

EXPL = by_text('h3', 'Why? M3 exact explanation')
top(); shot("01_overview")
scroll_to(by_text('h3', 'Why? M3 exact explanation'), "start"); shot("03_explanation")

selectbox("Example pair", "Negation")
top(); shot("04_negation_top")
scroll_to(by_text('h3', 'Why? M3 exact explanation'), "start"); shot("05_negation_words")
scroll_to("document.querySelector('.js-plotly-plot')", "center"); shot("06_negation_heatmap")

radio("Cross-encoder (DistilRoBERTa)")
selectbox("Explanation method", "Occlusion")
scroll_to("document.querySelector('[data-testid=\"stMetric\"]')", "start"); shot("07_cross_occlusion")

tab("Compare models"); top(); scroll_to(by_text('[role="tab"]', 'Compare models'), "start"); shot("08_compare")

tab("Score and explanation")
radio("M3 alignment (explainable)")
selectbox("Example pair", "Word order")
scroll_to("document.querySelector('[data-testid=\"stMetric\"]')", "start"); shot("09_word_order")
scroll_to("document.querySelector('.js-plotly-plot')", "center"); shot("10_word_order_heatmap")

selectbox("Example pair", "Antonym")
scroll_to(by_text('h3', 'Why? M3 exact explanation'), "center"); shot("11_antonym")

set_text(1, "")
top(); shot("12_empty_warning")

tab("About"); top(); scroll_to(by_text('[role="tab"]', 'About'), "start"); shot("13_about")

ws.close(); proc.terminate()
