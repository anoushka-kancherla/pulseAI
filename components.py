import streamlit.components.v1 as components


def draw_pipeline_timeline(placeholder, steps: list[str], completed: int, icons: list[str] | None = None) -> None:
    n = len(steps)

    # Dots are centred in equal flex:1 columns → dot i centre = (2i+1)/(2n) of usable width.
    # Fill extends to the active dot (the one currently being worked on).
    active_idx = min(completed, n - 1)
    fill_frac = (2 * active_idx + 1) / (2 * n)
    fill_w = f"calc({fill_frac * 100:.2f}% - {fill_frac * 14:.2f}px)"

    items = []
    for i, step in enumerate(steps):
        done   = i < completed
        active = i == completed
        above  = (i % 2 == 1)

        bg     = "#2B9348" if done else ("#56c278" if active else "#E8F5EE")
        border = "#1a7a38" if done else ("#2B9348" if active else "#c5dfc9")
        color  = "#1C1C1E" if (done or active) else "#aacbb5"
        weight = "600"     if (done or active) else "400"
        glow   = "box-shadow:0 0 0 4px rgba(43,147,72,0.15);" if (done or active) else ""

        lbl = (f'<div style="position:absolute;{"bottom:calc(100% + 10px)" if above else "top:calc(100% + 10px)"}; '
               f'left:50%;transform:translateX(-50%);width:88px;text-align:center;'
               f'font-family:Merriweather,serif;font-size:11px;color:{color};'
               f'font-weight:{weight};line-height:1.15;">{step}</div>')

        dot_class = ' class="dot-active"' if active else ''
        items.append(
            f'<div style="flex:1;display:flex;justify-content:center;position:relative;">'
            f'{lbl}'
            f'<div{dot_class} style="width:14px;height:14px;border-radius:50%;background:{bg};'
            f'border:2px solid {border};{glow}flex-shrink:0;"></div>'
            f'</div>'
        )

    html = f"""<!DOCTYPE html><html><head>
<style>
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{ background:transparent; }}
@keyframes pulse {{
  0%, 100% {{ box-shadow: 0 0 0 3px rgba(86,194,120,0.4); }}
  50%       {{ box-shadow: 0 0 0 7px rgba(86,194,120,0.0); }}
}}
.dot-active {{ animation: pulse 1.2s ease-in-out infinite; }}
</style>
</head><body>
<div style="position:relative; padding:52px 7px 52px; font-family:Merriweather,serif;">
  <div style="position:absolute;left:7px;right:7px;top:50%;height:4px;
              transform:translateY(-50%);background:#E8F5EE;border-radius:2px;z-index:0;"></div>
  <div style="position:absolute;left:7px;top:50%;width:{fill_w};height:4px;
              transform:translateY(-50%);background:linear-gradient(90deg,#1a7a38,#2B9348);
              border-radius:2px;z-index:1;"></div>
  <div style="display:flex;position:relative;z-index:2;">
    {"".join(items)}
  </div>
</div>
</body></html>"""

    with placeholder.container():
        components.html(html, height=175, scrolling=False)
