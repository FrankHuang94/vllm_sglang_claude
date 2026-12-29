#let serif = ((name: "Source Serif 4", covers: "latin-in-cjk"), "Noto Serif CJK SC", "DejaVu Sans")
#let sans = ((name: "Noto Sans CJK SC", covers: "latin-in-cjk"), "Noto Sans CJK SC", "DejaVu Sans")
#let mono = ("DejaVu Sans Mono", "Noto Sans Mono CJK SC")
#let ink = rgb("#1c3553")
#let c1 = rgb("#257de0")
#let c2 = rgb("#f47230")
#let c3 = rgb("#00b894")
#let gr = luma(178)
#let wash = rgb("#eef3f9")
#let t2 = luma(85)
#let han = regex("[\p{Han}\u{3000}-\u{303f}\u{ff00}-\u{ffef}]+")
#let lab(s, size: 7.8pt, fill: t2, weight: "regular") = text(font: sans, size: size, fill: fill, weight: weight, s)

// ---------- text furniture ----------
#let topic(num, title, line, part) = {
  pagebreak(weak: true)
  block(below: 3mm, lab(size: 8.8pt, fill: c1, weight: "medium")[#part #h(0.5em)·#h(0.5em) 主题 #num])
  [#heading(level: 1, supplement: [#num], title)#label("t" + str(num))]
  block(above: 4mm, below: 6mm, width: 100%, fill: wash, radius: 2pt, inset: (x: 11pt, y: 9pt),
    text(font: sans, size: 10.6pt, weight: "medium", fill: ink, { set par(leading: 0.75em, justify: false); line }))
}
#let nums(..items) = {
  let xs = items.pos()
  block(above: 1.3em, below: 1.4em, width: 100%, breakable: false,
    grid(columns: (1fr,) * xs.len(), column-gutter: 7pt,
      ..xs.map(x => block(width: 100%, stroke: (top: 1.4pt + c1), inset: (top: 6pt, right: 4pt), {
        set par(leading: 0.5em, justify: false)
        text(font: sans, weight: "bold", size: 15pt, fill: ink, x.at(0)); v(-4pt); lab(size: 8pt, x.at(1))
      }))))
}
#let ask(..items) = block(above: 1.5em, below: 1em, width: 100%, breakable: false, stroke: 0.7pt + luma(200), radius: 2pt, inset: (x: 11pt, y: 9pt), {
  text(font: sans, weight: "bold", size: 9.6pt, fill: ink)[向团队提问]
  v(-2pt)
  set text(size: 10.3pt); set par(leading: 0.78em)
  list(marker: text(fill: c1, "?"), spacing: 0.9em, ..items.pos())
})
#let more(body) = block(above: 1em, below: 0em, lab(size: 8.2pt)[*深入阅读* #h(0.4em) #body])
#let tip(title, body) = block(above: 1.2em, below: 1.3em, width: 100%, breakable: false, stroke: (left: 2pt + c1), inset: (left: 10pt, y: 3pt), {
  text(font: sans, weight: "bold", fill: ink, size: 10.6pt, title); h(0.5em); body })
#let fig(title, body, src: none) = block(above: 1.6em, below: 1.7em, width: 100%, breakable: false, {
  set par(leading: 0.55em, justify: false)
  block(below: 9pt, { counter("fig").step(); text(font: sans, weight: "bold", size: 9.8pt, fill: ink)[图 #context counter("fig").display() #h(0.4em) #title] })
  align(center, body)
  if src != none { block(above: 6pt, lab(size: 7.2pt, fill: luma(120))[#src]) }
})
#let tbl(cols, ..cells, aligns: left, dy: 6pt) = {
  set text(size: 9.7pt); set par(leading: 0.62em, justify: false)
  block(above: 1.3em, below: 1.5em, width: 100%, breakable: false, table(
    columns: cols, align: (x, y) => (if type(aligns) == array { aligns.at(x, default: left) } else { aligns }) + horizon,
    inset: (x: 6pt, y: dy),
    stroke: (x, y) => (top: if y == 0 { 1pt + ink } else if y == 1 { 0.6pt + ink } else { 0.35pt + luma(205) }, bottom: 0.35pt + luma(205)),
    fill: (x, y) => if y == 0 { wash }, ..cells))
}

// ---------- charts ----------
#let mapper(lo, hi, a, b, log: false) = v => {
  let f = if log { (calc.log(v) - calc.log(lo)) / (calc.log(hi) - calc.log(lo)) } else { (v - lo) / (hi - lo) }
  a + (b - a) * f
}
#let at(x, y, body, anchor: center + horizon) = {
  // place body so that its anchor point is at (x, y); lengths in pt
  context {
    let m = measure(body)
    let dx = if anchor.x == left { 0pt } else if anchor.x == right { -m.width } else { -m.width / 2 }
    let dy = if anchor.y == top { 0pt } else if anchor.y == bottom { -m.height } else { -m.height / 2 }
    place(dx: x * 1pt + dx, dy: y * 1pt + dy, body)
  }
}
#let seg(x1, y1, x2, y2, stroke) = place(line(start: (x1 * 1pt, y1 * 1pt), end: (x2 * 1pt, y2 * 1pt), stroke: stroke))
#let dot(x, y, c, r: 3.2) = place(dx: (x - r - 1) * 1pt, dy: (y - r - 1) * 1pt, circle(radius: (r + 0.5) * 1pt, fill: c, stroke: 1.2pt + white))
#let poly(pts, c, w: 1.8pt, dash: none) = place(curve(stroke: (paint: c, thickness: w, join: "round", cap: "round", dash: dash),
  curve.move((pts.first().at(0) * 1pt, pts.first().at(1) * 1pt)), ..pts.slice(1).map(p => curve.line((p.at(0) * 1pt, p.at(1) * 1pt)))))
#let arrow(x1, y1, x2, y2, c: ink, w: 1.1pt, dash: none) = {
  let a = calc.atan2(x2 - x1, y2 - y1); let L = 5.5
  let bx = x2 - L * calc.cos(a); let by = y2 - L * calc.sin(a)
  place(line(start: (x1 * 1pt, y1 * 1pt), end: (bx * 1pt, by * 1pt), stroke: (paint: c, thickness: w, dash: dash)))
  let px = -calc.sin(a) * 2.6; let py = calc.cos(a) * 2.6
  place(polygon(fill: c, (x2 * 1pt, y2 * 1pt), ((bx + px) * 1pt, (by + py) * 1pt), ((bx - px) * 1pt, (by - py) * 1pt)))
}
#let node(x, y, w, h, body, fill: wash, stroke: 0.8pt + ink, size: 8.2pt, tfill: ink, weight: "medium") = place(dx: x * 1pt, dy: y * 1pt,
  box(width: w * 1pt, height: h * 1pt, fill: fill, stroke: stroke, radius: 2.5pt, inset: 3pt, align(center + horizon, { set par(leading: 0.45em, justify: false); text(font: sans, size: size, fill: tfill, weight: weight, body) })))
#let canvas(w, h, body) = box(width: w * 1pt, height: h * 1pt, { set align(left + top); body })

// line chart. series: ((name, color, pts, label-dy), ...)
#let linechart(w: 440, h: 180, xr: (0, 1), yr: (0, 1), xt: (), yt: (), xl: "", yl: "", logx: false, logy: false, series: (), ref: none, dots: true, mr: 78, extra: none) = canvas(w, h, {
  let ml = 40; let mt = 14; let mb = 28
  let X = mapper(xr.at(0), xr.at(1), ml, w - mr, log: logx); let Y = mapper(yr.at(0), yr.at(1), h - mb, mt, log: logy)
  for t in yt { let (v, s) = if type(t) == array { t } else { (t, str(t)) }; seg(ml, Y(v), w - mr, Y(v), 0.5pt + luma(222)); at(ml - 5, Y(v), lab(size: 7.4pt, s), anchor: right + horizon) }
  seg(ml, h - mb, w - mr, h - mb, 0.7pt + luma(150))
  for t in xt { let (v, s) = if type(t) == array { t } else { (t, str(t)) }; at(X(v), h - mb + 5, lab(size: 7.4pt, s), anchor: center + top) }
  at(ml, 0, lab(size: 7.6pt, yl), anchor: left + top); at((ml + w - mr) / 2, h, lab(size: 7.6pt, xl), anchor: center + bottom)
  if ref != none { let (v, s) = ref; place(line(start: (ml * 1pt, Y(v) * 1pt), end: ((w - mr) * 1pt, Y(v) * 1pt), stroke: (paint: t2, thickness: 1.1pt, dash: (4.5pt, 3pt)))); at(w - mr + 5, Y(v), lab(size: 7.6pt, s), anchor: left + horizon) }
  for s in series {
    let (name, c, pts, dy) = s
    let q = pts.map(p => (X(p.at(0)), Y(p.at(1))))
    poly(q, c)
    if dots { for p in q { dot(p.at(0), p.at(1), c, r: 2.6) } }
    if name != none { let e = q.last(); if dy != 0 or not dots { dot(w - mr + 9, e.at(1) + dy, c, r: 2.4) }; at(w - mr + (if dy != 0 or not dots { 15 } else { 8 }), e.at(1) + dy, lab(size: 7.8pt, fill: luma(40), name), anchor: left + horizon) }
  }
  if extra != none { extra(X, Y) }
})
// horizontal bars. rows: ((label, value, text, color?), ...)
#let hbars(rows, w: 440, lw: 130, max: none, bh: 14, gap: 10, c: c1, vw: 70) = {
  let m = if max == none { calc.max(..rows.map(r => r.at(1))) } else { max }
  canvas(w, rows.len() * (bh + gap), {
    for (i, r) in rows.enumerate() {
      let y = i * (bh + gap) + gap / 2
      at(lw - 7, y + bh / 2, lab(size: 8.2pt, fill: luma(40), r.at(0)), anchor: right + horizon)
      let bw = calc.max(1.5, r.at(1) / m * (w - lw - vw))
      place(dx: lw * 1pt, dy: y * 1pt, rect(width: bw * 1pt, height: bh * 1pt, fill: r.at(3, default: c), radius: (right: 2.5pt)))
      at(lw + bw + 5, y + bh / 2, lab(size: 8.2pt, fill: luma(40), weight: "medium", r.at(2)), anchor: left + horizon)
    }
    seg(lw, 0, lw, rows.len() * (bh + gap), 0.7pt + luma(150))
  })
}
// stacked horizontal bars. rows: ((label, (v1, v2, ...), total-text), ...)
#let stacks(rows, colors, w: 440, lw: 150, max: none, bh: 16, gap: 9, vw: 60, unit: "", txt: (white, black, black)) = {
  let m = if max == none { calc.max(..rows.map(r => r.at(1).sum())) } else { max }
  canvas(w, rows.len() * (bh + gap), {
    for (i, r) in rows.enumerate() {
      let y = i * (bh + gap) + gap / 2
      at(lw - 7, y + bh / 2, lab(size: 8.2pt, fill: luma(40), r.at(0)), anchor: right + horizon)
      let x = lw
      for (k, v) in r.at(1).enumerate() {
        if v > 0 {
          let bw = v / m * (w - lw - vw)
          place(dx: x * 1pt, dy: y * 1pt, rect(width: calc.max(0.8, bw - 1.4) * 1pt, height: bh * 1pt, fill: colors.at(k), radius: 1.5pt))
          if bw > 26 { at(x + bw / 2, y + bh / 2, lab(size: 7.8pt, fill: txt.at(k), weight: "medium", str(v))) }
          x += bw
        }
      }
      at(x + 4, y + bh / 2, lab(size: 8.2pt, fill: luma(40), weight: "medium", r.at(2)), anchor: left + horizon)
    }
  })
}
#let legend(..xs) = align(center, block(below: 6pt, xs.pos().map(x => box({ box(baseline: 1pt, rect(width: 8pt, height: 8pt, radius: 1.5pt, fill: x.at(0))); h(3pt); lab(size: 7.9pt, fill: luma(40), x.at(1)) })).join(h(14pt))))
// grouped columns. groups: ((label, (v1, v2)), ...)
#let columns2(groups, colors, w: 440, h: 170, ymax: 1, yt: (), yl: "", bw: 20) = canvas(w, h, {
  let ml = 34; let mt = 14; let mb = 22
  let Y = mapper(0, ymax, h - mb, mt)
  for t in yt { seg(ml, Y(t), w, Y(t), 0.5pt + luma(222)); at(ml - 5, Y(t), lab(size: 7.4pt, str(t)), anchor: right + horizon) }
  at(ml, 0, lab(size: 7.6pt, yl), anchor: left + top)
  let step = (w - ml) / groups.len()
  for (i, g) in groups.enumerate() {
    let n = g.at(1).len(); let cx = ml + step * (i + 0.5); let tw = n * bw + (n - 1) * 1.6
    for (k, v) in g.at(1).enumerate() {
      let x = cx - tw / 2 + k * (bw + 1.6)
      place(dx: x * 1pt, dy: Y(v) * 1pt, rect(width: bw * 1pt, height: calc.max(0.8, h - mb - Y(v)) * 1pt, fill: colors.at(k), radius: (top: 2.5pt)))
      at(x + bw / 2, Y(v) - 3, lab(size: 7.8pt, fill: luma(40), weight: "medium", str(v)), anchor: center + bottom)
    }
    at(cx, h - mb + 5, lab(size: 8pt, fill: luma(40), g.at(0)), anchor: center + top)
  }
  seg(ml, h - mb, w, h - mb, 0.7pt + luma(150))
})
