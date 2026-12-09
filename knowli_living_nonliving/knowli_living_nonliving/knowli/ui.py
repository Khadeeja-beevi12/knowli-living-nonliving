"""Colourful Gradio app for Class 3 (Learn tab + Ask the AI tab)."""
from __future__ import annotations

import html

import gradio as gr

from .images import example_photo_uri, hero_images
from .ml import KnowliService

HEROES = hero_images()
HERO_FULL = HEROES["full"] if HEROES else None
HERO_BOY = HEROES["boy"] if HEROES else None
HERO_GIRL = HEROES["girl"] if HEROES else None

LIVING_EXAMPLES = [
    ("Elephant", "🐘", "Elephants grow big, eat plants, drink lots of water and breathe air."),
    ("Dog", "🐶", "A puppy grows into a big dog. It eats, drinks and breathes."),
    ("Rose plant", "🌹", "Plants are living too! They grow and need water and air."),
    ("Butterfly", "🦋", "A butterfly grows from a tiny egg. It drinks sweet nectar."),
    ("Mango tree", "🌳", "Trees grow taller every year and drink water through roots."),
    ("Goldfish", "🐠", "Fish eat food, drink water and breathe with gills."),
    ("Girl", "👧", "People are living things. We grow, eat, drink and breathe!"),
]
NONLIVING_EXAMPLES = [
    ("Stone", "🪨", "A stone never grows. It does not eat, drink or breathe."),
    ("Chair", "🪑", "A chair stays the same size forever. It needs no food."),
    ("Ball", "⚽", "A ball can roll, but only when we kick it. It is not alive."),
    ("Car", "🚗", "A car moves, but it needs petrol, not food. It does not grow."),
    ("Pencil", "✏️", "A pencil gets shorter when used. It never grows."),
    ("Book", "📚", "A book does not drink water or breathe air."),
    ("Cloud", "☁️", "Clouds float in the sky but they are not alive."),
]
CLUE_LABELS = {"grows": "📈 Grows", "needs_food": "🍎 Needs food",
               "needs_water": "💧 Needs water", "breathes": "🌬️ Breathes"}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@500;700;800&display=swap');
.gradio-container {font-family:'Baloo 2','Comic Sans MS',sans-serif !important;
  background:linear-gradient(135deg,#FFF3E0 0%,#E1F5FE 50%,#F3E5F5 100%) !important;}
.big-btn {font-size:22px !important; font-weight:800 !important; border-radius:18px !important; min-height:60px;}
button[role="tab"] {font-size:19px !important; font-weight:700 !important;}
label span {font-size:18px !important; font-weight:700 !important;}
textarea, input[type="text"] {font-size:22px !important;}
"""


def hero_say(who: str, text: str) -> str:
    if who == "hero":
        name, img, emo, col = "Knowli Hero", HERO_BOY, "🦸‍♂️", "#FFE0B2"
    else:
        name, img, emo, col = "Knowli Shero", HERO_GIRL, "🦸‍♀️", "#FFCCBC"
    face = ('<img src="%s" style="width:86px;height:86px;border-radius:50%%;object-fit:cover;'
            'object-position:top;border:4px solid #FB8C00;">' % img
            if img else '<div style="font-size:60px;">%s</div>' % emo)
    return ('<div style="display:flex;align-items:center;gap:14px;margin:12px 0;">'
            '<div style="text-align:center;min-width:96px;">%s<div style="font-weight:800;color:#E65100;'
            'font-size:15px;">%s</div></div>'
            '<div style="background:%s;border-radius:22px;padding:14px 20px;font-size:21px;color:#4E342E;'
            'box-shadow:0 3px 8px rgba(0,0,0,.15);flex:1;">%s</div></div>' % (face, name, col, text))


def header_html() -> str:
    pic = ('<img src="%s" style="height:210px;border-radius:20px;background:white;">' % HERO_FULL
           if HERO_FULL else '<div style="font-size:90px;">🦸‍♂️🦸‍♀️</div>')
    return ('<div style="background:linear-gradient(90deg,#FF9800,#FF5722);border-radius:26px;padding:16px 24px;'
            'display:flex;align-items:center;gap:22px;flex-wrap:wrap;justify-content:center;'
            'box-shadow:0 5px 14px rgba(0,0,0,.25);">%s<div style="color:white;text-align:center;">'
            '<div style="font-size:38px;font-weight:800;">Knowli Hero &amp; Knowli Shero</div>'
            '<div style="font-size:26px;font-weight:700;">🌱 Living vs Non-Living Things 🪨</div>'
            '<div style="font-size:19px;margin-top:6px;">🤖 Let\'s see if the AI can tell the difference!</div>'
            '</div></div>' % pic)


def example_visual(name: str, emoji: str) -> str:
    uri = example_photo_uri(name)
    if uri:
        return '<img src="%s" style="width:110px;height:110px;object-fit:cover;border-radius:18px;">' % uri
    return '<div style="font-size:78px;line-height:110px;height:110px;">%s</div>' % emoji


def cards_html(examples, color, border, tick) -> str:
    out = '<div style="display:flex;flex-wrap:wrap;gap:16px;justify-content:center;margin-top:10px;">'
    for i, (name, emoji, why) in enumerate(examples):
        badge = ('<div style="background:%s;color:white;border-radius:14px;padding:2px 12px;font-weight:800;'
                 'font-size:15px;display:inline-block;margin-bottom:4px;">⭐ Example</div>' % border
                 if i == 0 else '<div style="height:28px;"></div>')
        out += ('<div style="background:%s;border:4px solid %s;border-radius:22px;padding:12px;width:215px;'
                'text-align:center;box-shadow:0 4px 10px rgba(0,0,0,.15);">%s'
                '<div style="display:flex;justify-content:center;">%s</div>'
                '<div style="font-size:26px;font-weight:800;color:%s;">%s %s</div>'
                '<div style="font-size:16px;color:#37474F;">%s</div></div>'
                % (color, border, badge, example_visual(name, emoji), border, tick, name, why))
    return out + "</div>"


def chips(items, bg) -> str:
    return "".join('<span style="background:%s;color:white;border-radius:30px;padding:8px 18px;margin:5px;'
                   'display:inline-block;font-size:20px;font-weight:700;">%s</span>' % (bg, t) for t in items)


def learn_html() -> str:
    living = ('<div style="background:#E8F5E9;border:5px solid #43A047;border-radius:28px;padding:18px;margin:14px 0;">'
              '<div style="font-size:32px;font-weight:800;color:#2E7D32;">1️⃣ What are LIVING things? 🌱</div>'
              + hero_say("shero", "Living things are <b>alive</b>! They <b>grow</b>, need <b>food</b>, "
                                  "need <b>water</b> and <b>breathe</b>.")
              + '<div style="text-align:center;">'
              + chips(["📈 They GROW", "🍎 They need FOOD", "💧 They need WATER", "🌬️ They BREATHE"], "#43A047")
              + '</div><div style="font-size:24px;font-weight:800;color:#2E7D32;margin-top:14px;">'
                'Examples of living things:</div>'
              + cards_html(LIVING_EXAMPLES, "#F1F8E9", "#43A047", "✅") + "</div>")
    nonliving = ('<div style="background:#E3F2FD;border:5px solid #1E88E5;border-radius:28px;padding:18px;margin:14px 0;">'
                 '<div style="font-size:32px;font-weight:800;color:#1565C0;">2️⃣ What are NON-LIVING things? 🪨</div>'
                 + hero_say("hero", "Non-living things are <b>not alive</b>. They do <b>NOT</b> grow, do <b>NOT</b> "
                                    "need food or water and do <b>NOT</b> breathe.")
                 + '<div style="text-align:center;">'
                 + chips(["🚫 Do NOT grow", "🚫 No food", "🚫 No water", "🚫 Do NOT breathe"], "#1E88E5")
                 + '</div><div style="font-size:24px;font-weight:800;color:#1565C0;margin-top:14px;">'
                   'Examples of non-living things:</div>'
                 + cards_html(NONLIVING_EXAMPLES, "#E1F5FE", "#1E88E5", "❌") + "</div>")
    tip = ('<div style="background:#FFF8E1;border:4px dashed #FFB300;border-radius:22px;padding:14px;'
           'font-size:20px;color:#5D4037;">💡 <b>Remember:</b> Plants and trees are living even though they '
           'do not walk! A car can move, but it is NOT living because it does not grow, eat or breathe.</div>')
    return living + nonliving + tip


def result_html(r: dict) -> str:
    """r = KnowliService.predict(...) result"""
    name = html.escape(r["name"])                    # student text -> escape for safety
    known = r["source"] == "dataset"
    if r["is_living"]:
        icon, word, bg, bd, col = "🌱", "LIVING", "#E8F5E9", "#43A047", "#2E7D32"
        talk = "Yes! <b>%s</b> is a living thing. Living things grow, eat, drink and breathe! 🎉" % name
    else:
        icon, word, bg, bd, col = "🪨", "NON-LIVING", "#E3F2FD", "#1E88E5", "#1565C0"
        talk = "<b>%s</b> is a non-living thing. It does not grow, eat, drink or breathe. 👍" % name
    if r["uncertain"]:
        icon = "🤔"
        talk = "Hmm, I am not very sure about <b>%s</b>. Ask your teacher to help us check! 🧑‍🏫" % name
    sure = "📚 I remember this one from my training!" if known else "🤖 I am %.0f%% sure." % (r["confidence"] * 100)
    chip_html = "".join(
        '<span style="background:white;color:%s;border-radius:24px;padding:6px 14px;margin:4px;'
        'display:inline-block;font-size:18px;font-weight:700;border:2px solid %s;">%s %s</span>'
        % (col, bd, "✅" if r["clues"][k] else "❌", CLUE_LABELS[k]) for k in CLUE_LABELS)
    return ('<div style="background:%s;border:5px solid %s;border-radius:26px;padding:18px;text-align:center;color:%s;">'
            '<div style="font-size:70px;">%s</div>'
            '<div style="font-size:34px;font-weight:800;">The AI says <u>%s</u> is %s!</div>'
            '<div style="font-size:20px;margin-top:6px;">%s</div>'
            '<div style="margin-top:8px;">%s</div></div>%s'
            % (bg, bd, col, icon, name, word, sure, chip_html, hero_say("shero", talk)))


def build_demo(service: KnowliService) -> gr.Blocks:
    def ask_ai(name):
        if not (name or "").strip():
            return hero_say("shero", "Please type the name of a thing first! ✏️ (Try: Elephant or Stone)")
        return result_html(service.predict(name))

    with gr.Blocks(css=CSS, theme=gr.themes.Soft(primary_hue="orange", secondary_hue="green"),
                   title="Knowli Hero & Shero - Living vs Non-Living") as demo:
        gr.HTML(header_html())
        with gr.Tabs():
            with gr.Tab("📘 1. Learn"):
                gr.HTML(learn_html())
            with gr.Tab("🤖 2. Ask the AI"):
                gr.HTML(hero_say("hero", "Think of any thing around you. Type its name and the AI will tell "
                                         "us if it is living or non-living! 🔮"))
                name_in = gr.Textbox(label="✏️ Type the name of a thing",
                                     placeholder="Example: Elephant, Stone, Tree, Chair ...")
                gr.Examples(examples=[["Elephant"], ["Stone"], ["Mango tree"], ["Chair"], ["Butterfly"], ["Car"]],
                            inputs=name_in, label="👆 Or tap one of these")
                go_btn = gr.Button("🔮 Ask the AI!", variant="primary", elem_classes="big-btn")
                out = gr.HTML()
                go_btn.click(ask_ai, name_in, out)
                name_in.submit(ask_ai, name_in, out)
    return demo
