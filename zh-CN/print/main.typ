#import "/lib.typ": *
#let only = sys.inputs.at("only", default: "")
#set document(title: "vLLM 与 SGLang 技术知识库（简体中文参考译本）", author: "vllm_sglang_claude", keywords: ("vLLM", "SGLang", "LLM 推理"), date: datetime(year: 2026, month: 12, day: 29))
#set text(font: serif, size: 10pt, lang: "zh", region: "cn", fallback: true)
#set par(justify: true, leading: 0.88em, spacing: 1.15em)
#set list(indent: 0.4em, body-indent: 0.55em, spacing: 0.92em, marker: ([•], [–]))
#set enum(indent: 0.2em, body-indent: 0.55em, spacing: 0.92em)
#set strong(delta: 0)
#show strong: set text(font: sans, weight: "bold", size: 0.97em)
#show emph: it => text(style: "italic", it.body)
#show raw: set text(font: mono, size: 1.25em, cjk-latin-spacing: none)
#show raw.where(block: false): set text(size: 0.85em)
#show raw.where(block: false): it => { show han: set text(size: 1.17em); it }
#show heading: set text(font: sans, weight: "bold", fill: ink)
#show heading: set par(justify: false, leading: 0.6em)
#show heading.where(level: 1): set text(size: 21pt)
#show heading.where(level: 2): set text(size: 14pt)
#show heading.where(level: 2): set block(above: 2em, below: 1em, sticky: true)
#show heading.where(level: 3): set text(size: 11.5pt)
#show heading.where(level: 3): set block(above: 1.6em, below: 0.85em, sticky: true)
#show heading.where(level: 4): set text(size: 10.5pt)
#show heading.where(level: 4): set block(above: 1.4em, below: 0.8em, sticky: true)

#set page(paper: "a4", margin: (inside: 25mm, outside: 20mm, top: 25mm, bottom: 22mm), binding: left)

// ---------- cover ----------
#page(margin: (x: 25mm, y: 30mm), header: none, footer: none)[
  #set align(left)
  #v(38mm)
  #text(font: sans, size: 12pt, fill: ink, tracking: 1pt)[推理工程师技术参考]
  #v(7mm)
  #text(font: sans, weight: "bold", size: 34pt, fill: ink)[vLLM 与 SGLang]
  #v(1mm)
  #text(font: sans, weight: "bold", size: 34pt, fill: ink)[技术知识库]
  #v(8mm)
  #line(length: 100%, stroke: 1.5pt + ink)
  #v(6mm)
  #text(size: 14pt)[从注意力内核到每 token 成本]
  #v(3mm)
  #text(size: 11pt, fill: luma(80))[简体中文参考译本 #h(0.6em)·#h(0.6em) 共 20 篇]
  #v(1fr)
  #set text(size: 9.5pt, fill: luma(70)); #set par(leading: 0.85em)
  核对版本：vLLM 0.36.0，SGLang 1.0.1 \
  最后修订：2026 年 12 月 29 日 \
  本译本仅供参考，内容以英文版为准。
]
#set page(header: none, footer: none)
#pagebreak(to: "odd", weak: true)

// ---------- front matter ----------
#counter(page).update(1)
#set page(numbering: "i", footer: context align(center, text(size: 9pt, counter(page).display("i"))))
#include "/build/front.typ"
#pagebreak(weak: true)
#heading(level: 1, outlined: false, bookmarked: true)[目录]
#v(4mm)
#{
  set text(size: 8.6pt); set par(leading: 0.58em, justify: false, spacing: 0.58em)
  show outline.entry.where(level: 1): it => {
    set block(above: 1.35em, below: 0.75em, sticky: true); set text(font: sans, weight: "bold", size: 9.4pt, fill: ink)
    block(link(it.element.location(), grid(columns: (auto, 1fr, auto), column-gutter: 5pt, if it.element.supplement != [] { it.element.supplement }, it.element.body, it.page())))
  }
  show outline.entry.where(level: 2): it => block(above: 0.62em, below: 0.62em, link(it.element.location(), grid(columns: (1fr, auto), column-gutter: 6pt, {it.element.body; [ ]; box(width: 1fr, text(fill: luma(170), repeat[.#h(1.5pt)]))}, it.page())))
  columns(2, gutter: 8mm, outline(title: none, depth: 2, indent: 0pt))
}

// ---------- body ----------
#pagebreak(to: "odd", weak: true)
#set page(numbering: "1", header: context {
    let p = here().page()
    let ends = query(selector(<chend>).before(here()))
    if ends.len() > 0 and ends.last().location().page() < p and query(selector(heading.where(level: 1)).before(here())).last().location().page() <= ends.last().location().page() { return }
    let starts = query(heading.where(level: 1)).filter(h => h.location().page() == p)
    if starts.len() > 0 { return }
    let ch = query(selector(heading.where(level: 1)).before(here()))
    if ch.len() == 0 { return }
    let c = ch.last()
    let nxt = query(selector(heading.where(level: 1)).after(here()))
    set text(font: sans, size: 8.2pt, fill: luma(90))
    let secs = query(heading.where(level: 2)).filter(h => h.location().page() <= p and h.location().page() >= c.location().page())
    let left-t = [vLLM 与 SGLang 技术知识库]
    let right-t = [#c.supplement #h(0.5em) #c.body]
    if calc.even(p) { grid(columns: (auto, 1fr), left-t, align(right, right-t)) } else { grid(columns: (1fr, auto), right-t, if secs.len() > 0 { secs.last().body }) }
    v(-0.65em); line(length: 100%, stroke: 0.5pt + luma(160))
  }, footer: context {
    let p = here().page()
    let ends = query(selector(<chend>).before(here()))
    if ends.len() > 0 and ends.last().location().page() < p and query(selector(heading.where(level: 1)).before(here())).last().location().page() <= ends.last().location().page() { return }
    set text(font: sans, size: 9pt, fill: luma(60))
    if calc.even(p) { align(left, counter(page).display("1")) } else { align(right, counter(page).display("1")) }
  })
#counter(page).update(1)
#for i in range(1, 21) {
  let n = if i < 10 { "0" + str(i) } else { str(i) }
  if only == "" or n in only.split(",") { include "/build/" + n + ".typ"; [#metadata("end") <chend>] }
}
// ---------- appendices ----------
#let appendix(sup, t) = { pagebreak(weak: true, to: "odd"); v(8mm); block(below: 5mm, text(font: sans, size: 11pt, fill: ink, tracking: 0.5pt, sup)); heading(level: 1, supplement: sup, t); v(1mm); line(length: 100%, stroke: 1.2pt + ink); v(3mm) }
#appendix([附录 A], [核心概念索引])
#include "/build/app_index.typ"
#metadata("end") <chend>
#appendix([附录 B], [术语对照])
#include "/build/app_terms.typ"
