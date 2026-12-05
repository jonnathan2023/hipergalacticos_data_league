"""Panel visual (HTML/CSS/JS) para la app Radar de Crédito.

Se dibuja dentro de Streamlit con components.html: así se ve como un tablero de producto
(tarjetas, avatares, territorios, dona, ruteo animado) y no como gráficos sueltos.
No necesita internet: todo es HTML, CSS y JavaScript propio.
"""

from __future__ import annotations

import html as _h

PALETA = ["#7C5CFF", "#22B8CF", "#F59F00", "#40C057", "#F06595", "#4DABF7", "#FF8787", "#94D82D",
          "#B197FC", "#63E6BE", "#FFD43B", "#FFA94D"]
VERDE, AMARILLO, GRIS, ROJO = "#40C057", "#F5B700", "#5C6675", "#FA5252"

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Inter,system-ui,-apple-system,sans-serif;background:transparent;color:#E8ECF3}
.wrap{padding:4px 2px 10px}
.top{display:flex;justify-content:space-between;align-items:center;background:linear-gradient(90deg,#1B1F3B,#151A26);
     border:1px solid #2A3142;border-radius:16px;padding:16px 20px;margin-bottom:14px}
.top h1{font-size:20px;font-weight:700;letter-spacing:.2px}
.top p{color:#98A2B3;font-size:12.5px;margin-top:3px}
.pills{display:flex;gap:8px;align-items:center}
.pill{font-size:12px;padding:6px 12px;border-radius:999px;background:#232A3A;border:1px solid #333C50;color:#C9D1DE}
.live{display:flex;align-items:center;gap:7px;color:#8CE99A;background:#16291F;border-color:#24543A}
.dot{width:8px;height:8px;border-radius:50%;background:#40C057;box-shadow:0 0 0 0 rgba(64,192,87,.7);animation:pulse 1.6s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(64,192,87,.7)}70%{box-shadow:0 0 0 9px rgba(64,192,87,0)}100%{box-shadow:0 0 0 0 rgba(64,192,87,0)}}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}
.kpi{background:#161B26;border:1px solid #262E3F;border-radius:14px;padding:14px 16px;position:relative;overflow:hidden}
.kpi:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--c)}
.kpi .l{color:#98A2B3;font-size:12px;text-transform:uppercase;letter-spacing:.6px}
.kpi .v{font-size:28px;font-weight:800;margin-top:4px}
.kpi .s{color:#98A2B3;font-size:12px;margin-top:2px}
.grid{display:grid;grid-template-columns:1.05fr 1.45fr 1.1fr;gap:14px}
.card{background:#161B26;border:1px solid #262E3F;border-radius:16px;padding:16px;animation:up .5s ease both}
.card h3{font-size:14.5px;font-weight:700;margin-bottom:12px;display:flex;justify-content:space-between;align-items:center}
.card h3 span{color:#98A2B3;font-weight:500;font-size:12px}
@keyframes up{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.team{display:flex;flex-direction:column;gap:8px;max-height:var(--mh);overflow:auto;padding-right:2px}
.row{display:flex;align-items:center;gap:10px;background:#1D2331;border:1px solid #283044;border-radius:12px;padding:8px 10px;
     transition:transform .15s, border-color .15s}
.row:hover{transform:translateX(3px);border-color:#46506A}
.av{width:36px;height:36px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:800;
    font-size:13px;color:#fff;flex:none;box-shadow:inset 0 0 0 2px rgba(255,255,255,.15)}
.who{flex:1;min-width:0}
.who b{font-size:13px;display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.who small{color:#98A2B3;font-size:11.5px}
.load{height:5px;background:#2A3244;border-radius:4px;margin-top:5px;overflow:hidden;display:flex}
.load i{display:block;height:100%;width:0;transition:width 1.1s cubic-bezier(.2,.8,.2,1)}
.cnt{font-weight:800;font-size:15px;background:#262E40;border-radius:8px;padding:4px 9px;min-width:52px;text-align:center}
.row.na{background:#2A1A1E;border-color:#5C2B33}
.row.na .cnt{background:#4A2229;color:#FFC9C9}
.terr{display:flex;gap:8px;height:190px}
.tcol{display:flex;flex-direction:column;gap:8px}
.tile{border-radius:12px;padding:10px 12px;color:#fff;display:flex;flex-direction:column;justify-content:space-between;
      min-height:0;min-width:0;overflow:hidden;transition:filter .15s;animation:grow .7s ease both}
.tile:hover{filter:brightness(1.12)}
.tile b{font-size:13.5px}
.tile .n{font-size:22px;font-weight:800}
.tile small{opacity:.9;font-size:11.5px}
@keyframes grow{from{opacity:0;transform:scale(.94)}to{opacity:1;transform:none}}
.bars{display:flex;flex-direction:column;gap:7px;margin-top:4px}
.bar{display:grid;grid-template-columns:92px 1fr 46px;align-items:center;gap:8px;font-size:12px}
.bar .nm{color:#C9D1DE;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.track{height:14px;background:#222939;border-radius:7px;overflow:hidden;display:flex}
.track i{display:block;height:100%;width:0;transition:width 1.2s cubic-bezier(.2,.8,.2,1)}
.bar .v{text-align:right;color:#98A2B3}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:#C9D1DE;margin-top:10px}
.legend span{display:flex;align-items:center;gap:6px}
.legend i{width:10px;height:10px;border-radius:3px;display:inline-block}
.donut{position:relative;width:190px;height:190px;margin:2px auto 6px}
.donut svg{transform:rotate(-90deg)}
.donut circle{fill:none;stroke-width:22;transition:stroke-dasharray 1.3s cubic-bezier(.2,.8,.2,1)}
.center{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.center b{font-size:28px;font-weight:800}
.center small{color:#98A2B3;font-size:12px}
.flow{display:flex;flex-direction:column;align-items:stretch;gap:0}
.step{border-radius:11px;padding:9px 12px;font-size:12.5px;font-weight:700;display:flex;justify-content:space-between;
      align-items:center;border:1px solid rgba(255,255,255,.08)}
.step small{font-weight:500;opacity:.85}
.link{height:22px;position:relative;margin:0 auto;width:2px;background:#323B4F}
.link:after{content:"";position:absolute;left:-3px;width:8px;height:8px;border-radius:50%;background:#B197FC;
            animation:flow 1.4s linear infinite}
@keyframes flow{from{top:-4px;opacity:0}20%{opacity:1}to{top:18px;opacity:0}}
.note{margin-top:12px;color:#7E8899;font-size:11.5px}
.warn{color:#FFC078}
"""

JS = """
function countUp(){document.querySelectorAll('[data-n]').forEach(function(el){
  var t=parseFloat(el.dataset.n),d=parseInt(el.dataset.d||'0'),pre=el.dataset.p||'',suf=el.dataset.s||'',t0=null;
  function f(ts){if(!t0)t0=ts;var k=Math.min(1,(ts-t0)/1100),e=1-Math.pow(1-k,3),v=t*e;
    el.textContent=pre+v.toLocaleString('es-PE',{minimumFractionDigits:d,maximumFractionDigits:d})+suf;if(k<1)requestAnimationFrame(f);}
  requestAnimationFrame(f);});}
function grow(){document.querySelectorAll('[data-w]').forEach(function(el){el.style.width=el.dataset.w;});
  document.querySelectorAll('circle[data-dash]').forEach(function(c){c.style.strokeDasharray=c.dataset.dash;});}
window.addEventListener('load',function(){countUp();setTimeout(grow,80);});
"""


def _e(x) -> str:
    return _h.escape(str(x))


def _ini(nombre: str) -> str:
    p = nombre.split()
    if not p:
        return "?"
    if len(p) >= 2 and p[-1].isdigit():
        return (p[0][0] + str(int(p[-1]))).upper()[:3]
    if len(p) >= 2:
        return (p[0][0] + p[1][0]).upper()
    return p[0][:2].upper()


def _n(v, d=0, pre="", suf=""):
    """Número animado (cuenta desde 0)."""
    txt = f"{pre}{v:,.{d}f}{suf}"
    return f'<span data-n="{v}" data-d="{d}" data-p="{_e(pre)}" data-s="{_e(suf)}">{txt}</span>'


def panel_asignacion(*, equipo: list[dict], zonas: list[dict], cats: list[tuple[str, str]], kpi: dict, ruteo: dict,
                     titulo_dona: str = "Distribución de leads") -> tuple[str, int]:
    """Devuelve (html, alto_en_px).

    equipo: [{nombre, zona, seg:[n por categoría], creditos}]  (en el orden de los colocadores)
    zonas:  [{zona, leads, creditos}]
    cats:   [(etiqueta, color)] de las categorías de seg
    kpi:    {cartera, lista, asignados, sin_asignar, creditos, cupo, mes, ejemplo_zonas(bool)}
    ruteo:  {criterio, regla, n_asesores}
    """
    cupo = max(1, kpi["cupo"])

    # ---------------- Equipo comercial
    filas = []
    for j, a in enumerate(equipo):
        tot = sum(a["seg"])
        col = PALETA[j % len(PALETA)]
        seg = "".join(f'<i style="background:{c}" data-w="{100 * v / cupo:.2f}%"></i>'
                      for v, (_, c) in zip(a["seg"], cats))
        filas.append(
            f'<div class="row" title="{_e(a["nombre"])}: {tot:,} leads · {a["creditos"]:.0f} créditos esperados">'
            f'<div class="av" style="background:{col}">{_e(_ini(a["nombre"]))}</div>'
            f'<div class="who"><b>{_e(a["nombre"])}</b><small>{_e(a["zona"])} · {a["creditos"]:.0f} créditos esp.</small>'
            f'<div class="load">{seg}</div></div>'
            f'<div class="cnt">{_n(tot)}</div></div>')
    fila_na = (
        f'<div class="row na" style="margin-top:8px"><div class="av" style="background:{ROJO}">!</div>'
        f'<div class="who"><b>SIN ASIGNAR</b><small>{"falta cupo: sube días o colocadores" if kpi["sin_asignar"] else "todo asignado ✓"}</small></div>'
        f'<div class="cnt">{_n(kpi["sin_asignar"])}</div></div>')
    alto_equipo = min(len(filas), 7) * 66
    team = (f'<div class="card"><h3>Equipo comercial <span>{len(equipo)} colocadores · cupo {cupo:,}</span></h3>'
            f'<div class="team" style="--mh:{alto_equipo}px">{"".join(filas)}</div>{fila_na}'
            f'<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{_e(l)}</span>' for l, c in cats)
            + '</div></div>')

    # ---------------- Territorios (treemap simple: la zona más grande a la izquierda)
    zs = sorted(zonas, key=lambda z: -z["leads"])
    tot_z = sum(z["leads"] for z in zs) or 1

    def tile(z, k, flex):
        return (f'<div class="tile" style="background:{PALETA[k % len(PALETA)]};flex:{flex};animation-delay:{.08 * k:.2f}s">'
                f'<b>{_e(z["zona"])}</b><div><div class="n">{_n(z["leads"])}</div>'
                f'<small>{z["leads"] / tot_z:.0%} · {z["creditos"]:.0f} créditos esp.</small></div></div>')

    if len(zs) == 1:
        terr = f'<div class="terr">{tile(zs[0], 0, 1)}</div>'
    else:
        resto = zs[1:]
        izq = zs[0]["leads"] / tot_z
        terr = (f'<div class="terr"><div class="tcol" style="flex:{izq:.3f}">{tile(zs[0], 0, 1)}</div>'
                f'<div class="tcol" style="flex:{1 - izq:.3f}">'
                + "".join(tile(z, k + 1, max(z["leads"], 1)) for k, z in enumerate(resto)) + "</div></div>")
    tag = '<span class="warn">zonas de ejemplo</span>' if kpi.get("ejemplo_zonas") else "<span>del CRM</span>"

    # ---------------- Leads por colocador (barras apiladas por prioridad)
    mx = max([sum(a["seg"]) for a in equipo] + [1])
    barras = "".join(
        f'<div class="bar"><div class="nm">{_e(a["nombre"])}</div><div class="track">'
        + "".join(f'<i style="background:{c}" data-w="{100 * v / mx:.2f}%"></i>'
                  for v, (_, c) in zip(a["seg"], cats))
        + f'</div><div class="v">{sum(a["seg"]):,}</div></div>'
        for a in equipo[:12])
    mas = f'<div class="note">+ {len(equipo) - 12} colocadores más en la descarga</div>' if len(equipo) > 12 else ""
    centro = (f'<div class="card" style="animation-delay:.08s"><h3>Territorios {tag}</h3>{terr}'
              f'<h3 style="margin-top:16px">Leads por colocador <span>por tipo de oportunidad</span></h3>'
              f'<div class="bars">{barras}</div>{mas}</div>')

    # ---------------- Dona + ruteo
    r, circ = 70, 2 * 3.14159265 * 70
    tot_cat = [sum(a["seg"][i] for a in equipo) for i in range(len(cats))]
    total = sum(tot_cat) or 1
    arcos, off = "", 0.0
    for n_c, (_, c) in zip(tot_cat, cats):
        L = circ * n_c / total
        arcos += (f'<circle r="{r}" cx="95" cy="95" stroke="{c}" style="stroke-dasharray:0 {circ:.1f}" '
                  f'data-dash="{max(L - 2, 0):.1f} {circ:.1f}" stroke-dashoffset="{-off:.1f}"></circle>')
        off += L
    dona = (f'<div class="donut"><svg width="190" height="190"><circle r="{r}" cx="95" cy="95" stroke="#222939"></circle>{arcos}</svg>'
            f'<div class="center"><b>{_n(sum(tot_cat))}</b><small>leads asignados</small></div></div>'
            f'<div class="legend" style="justify-content:center;flex-direction:column;align-items:flex-start;gap:6px">'
            + "".join(f'<span><i style="background:{c}"></i>{_e(l)}: <b>&nbsp;{n_c:,}</b>&nbsp;({n_c / total:.0%})</span>'
                      for n_c, (l, c) in zip(tot_cat, cats)) + '</div>')
    pasos = [
        ("#2B4C7E", "NUEVO MES", f"{kpi['cartera']:,} clientes"),
        ("#3B3363", "MODELO", f"top {kpi['lista']:,} por {ruteo['criterio']}"),
        ("#2F3A4F", "REGLAS", f"{ruteo['regla']} · cupo {cupo:,}"),
        ("#1F5B43", "ASIGNADO", f"{ruteo['n_asesores']} colocadores"),
    ]
    flujo = '<div class="link"></div>'.join(
        f'<div class="step" style="background:{c}">{t}<small>{_e(s)}</small></div>' for c, t, s in pasos)
    derecha = (f'<div class="card" style="animation-delay:.16s"><h3>{_e(titulo_dona)}</h3>{dona}</div>'
               f'<div class="card" style="margin-top:14px;animation-delay:.24s"><h3>Ruteo automático <span>cada mes</span></h3>'
               f'<div class="flow">{flujo}</div></div>')

    # ---------------- Cabecera + KPIs
    top = (f'<div class="top"><div><h1>🧭 Smart Lead Assignment · Radar de Crédito</h1>'
           f'<p>El modelo prioriza, las reglas reparten y cada colocador recibe su lista del día</p></div>'
           f'<div class="pills"><div class="pill">{_e(kpi["mes"])}</div>'
           f'<div class="pill live"><span class="dot"></span>Ruteo activo</div></div></div>')
    kpis = (
        f'<div class="kpis">'
        f'<div class="kpi" style="--c:#7C5CFF"><div class="l">Leads en campaña</div><div class="v">{_n(kpi["lista"])}</div>'
        f'<div class="s">de {kpi["cartera"]:,} clientes</div></div>'
        f'<div class="kpi" style="--c:{VERDE}"><div class="l">Asignados</div><div class="v">{_n(kpi["asignados"])}</div>'
        f'<div class="s">{kpi["asignados"] / max(kpi["lista"], 1):.0%} de la lista</div></div>'
        f'<div class="kpi" style="--c:{ROJO}"><div class="l">Sin asignar</div><div class="v">{_n(kpi["sin_asignar"])}</div>'
        f'<div class="s">por falta de cupo</div></div>'
        f'<div class="kpi" style="--c:#22B8CF"><div class="l">Créditos esperados</div><div class="v">{_n(kpi["creditos"])}</div>'
        f'<div class="s">con los leads asignados</div></div></div>')

    cuerpo = f'<div class="grid">{team}{centro}<div>{derecha}</div></div>'
    html = f'<html><head><meta charset="utf-8"><style>{CSS}</style></head><body><div class="wrap">{top}{kpis}{cuerpo}</div><script>{JS}</script></body></html>'

    alto_centro = 190 + 60 + min(len(equipo), 12) * 21 + 70
    alto = 92 + 112 + max(alto_equipo + 66 + 110, alto_centro + 40, 620) + 20
    return html, int(alto)


def banda_kpis(items: list[tuple[str, float, int, str, str, str]]) -> tuple[str, int]:
    """Banda de tarjetas para la pestaña del plan. items: (titulo, valor, decimales, prefijo, sufijo, subtítulo)."""
    cols = ["#7C5CFF", VERDE, "#22B8CF", AMARILLO, "#F06595", "#4DABF7", "#FF8787", "#94D82D"]
    tarjetas = "".join(
        f'<div class="kpi" style="--c:{cols[i % len(cols)]}"><div class="l">{_e(t)}</div>'
        f'<div class="v">{_n(v, d, p, s)}</div><div class="s">{_e(sub)}</div></div>'
        for i, (t, v, d, p, s, sub) in enumerate(items))
    filas = (len(items) + 3) // 4
    html = (f'<html><head><meta charset="utf-8"><style>{CSS}</style></head><body><div class="wrap">'
            f'<div class="kpis">{tarjetas}</div></div><script>{JS}</script></body></html>')
    return html, 12 + filas * 112
