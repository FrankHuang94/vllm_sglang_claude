#let serif = ((name: "Source Serif 4", covers: "latin-in-cjk"), "Noto Serif CJK SC", "DejaVu Sans")
#let sans = ((name: "Noto Sans CJK SC", covers: "latin-in-cjk"), "Noto Sans CJK SC", "DejaVu Sans")
#let mono = ("DejaVu Sans Mono", "Noto Sans Mono CJK SC")
#let ink = rgb("#1c3553")
#let rule-c = luma(150)
#let han = regex("[\p{Han}\u{3000}-\u{303f}\u{ff00}-\u{ffef}]+")
#let parts = (
  "01": "基础", "02": "基础", "03": "vLLM", "04": "vLLM", "05": "vLLM", "06": "vLLM", "07": "vLLM",
  "08": "SGLang", "09": "SGLang", "10": "内核与性能", "11": "内核与性能", "12": "内核与性能", "13": "内核与性能",
  "14": "特殊负载与研究", "15": "特殊负载与研究", "16": "硬件、生态与运维", "17": "硬件、生态与运维",
  "18": "硬件、生态与运维", "19": "硬件、生态与运维", "20": "硬件、生态与运维")
#let primary = ("02", "03", "04", "05", "08", "09", "10", "11", "15")

// code: Han glyphs are scaled so that one Han character is exactly two columns wide
#let codeblock(cols, txt) = {
  let size = if cols <= 95 { 7.8pt } else if cols <= 112 { 6.7pt } else { 6.7pt }
  block(width: 100%, fill: luma(246), stroke: (left: 1.6pt + luma(170)), inset: (x: 8pt, y: 6.5pt),
    breakable: txt.split("\n").len() > 26, above: 0.95em, below: 1.1em, {
      set text(font: mono, size: size, lang: "en", cjk-latin-spacing: none, costs: (hyphenation: 1000%))
      set par(leading: 0.55em, justify: false, hanging-indent: 2em)
      show han: set text(size: 1.204em)
      raw(txt, block: true)
    })
}
#let note(body) = block(width: 100%, inset: (left: 10pt, right: 4pt, y: 5pt), stroke: (left: 1.6pt + ink), above: 1em, below: 1.1em, {
  set text(size: 9pt); set par(leading: 0.8em); body })
#let tbl(cols, aligns, ..cells) = {
  set text(size: 8.6pt); set par(leading: 0.62em, justify: false, spacing: 0.7em)
  show raw: set text(size: 0.92em)
  let ncol = if type(cols) == array { cols.len() } else { cols }
  let short = cells.pos().len() / ncol <= 13
  block(above: 1em, below: 1.25em, width: 100%, breakable: not short, align(center, table(
    columns: cols, align: (x, y) => aligns.at(x, default: left) + horizon,
    inset: (x: 5pt, y: 4.4pt),
    stroke: (x, y) => (top: if y == 0 { 0.9pt + ink } else if y == 1 { 0.6pt + ink } else { 0.35pt + luma(200) }, bottom: 0.35pt + luma(200)),
    fill: (x, y) => if y == 0 { luma(240) },
    ..cells)))
}
#let frontsec(t) = heading(level: 2, outlined: false, bookmarked: false, t)
#let chapter(num, title) = {
  pagebreak(weak: true, to: "odd")
  v(8mm)
  block(below: 5mm, text(font: sans, size: 11pt, fill: ink, tracking: 0.5pt)[#parts.at(num) #h(0.4em)·#h(0.4em) 第 #num 篇#if num in primary [ #h(0.4em)·#h(0.4em) 核心篇目]])
  [#heading(level: 1, supplement: [第 #num 篇], title)#label("c" + num)]
  v(1mm); line(length: 100%, stroke: 1.2pt + ink); v(3mm)
}
#let xl(key, body) = if sys.inputs.at("only", default: "") == "" { link(label(key), body) } else { body }
