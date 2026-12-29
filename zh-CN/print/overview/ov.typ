#import "/ovlib.typ": *
#set document(title: "vLLM 与 SGLang 高管速览（简体中文）", author: "vllm_sglang_claude", keywords: ("vLLM", "SGLang", "LLM 推理", "速览"), date: datetime(year: 2026, month: 12, day: 29))
#set text(font: serif, size: 11.3pt, lang: "zh", region: "cn")
#set par(justify: true, leading: 0.99em, spacing: 1.32em)
#set list(indent: 0.3em, body-indent: 0.55em, spacing: 0.95em, marker: ([•], [–]))
#set enum(indent: 0.2em, body-indent: 0.55em, spacing: 0.95em)
#set strong(delta: 0)
#show strong: set text(font: sans, weight: "bold", size: 0.97em)
#show raw: set text(font: mono, size: 1.25em, cjk-latin-spacing: none)
#show raw.where(block: false): set text(size: 0.84em)
#show heading: set text(font: sans, weight: "bold", fill: ink)
#show heading: set par(justify: false, leading: 0.6em)
#show heading.where(level: 1): set text(size: 21pt)
#show heading.where(level: 1): set block(above: 0pt, below: 4mm)
#show heading.where(level: 2): set text(size: 13.6pt)
#show heading.where(level: 2): set block(above: 1.65em, below: 0.95em, sticky: true)
#set page(paper: "a4", margin: (inside: 25mm, outside: 21mm, top: 23mm, bottom: 20mm), binding: left)

#page(margin: (x: 25mm, y: 30mm), header: none, footer: none)[
  #v(34mm)
  #text(font: sans, size: 12pt, fill: c1, weight: "medium", tracking: 1pt)[高管速览]
  #v(6mm)
  #text(font: sans, weight: "bold", size: 33pt, fill: ink)[vLLM 与 SGLang]
  #v(1mm)
  #text(font: sans, weight: "bold", size: 33pt, fill: ink)[推理系统全景]
  #v(8mm)
  #line(length: 100%, stroke: 1.5pt + ink)
  #v(5mm)
  #text(size: 13pt)[用一个下午，掌握大模型推理的原理、取舍与决策]
  #v(1fr)
  #set text(size: 9.5pt, fill: luma(70)); #set par(leading: 0.85em, justify: false)
  《vLLM 与 SGLang 技术知识库》精编本。各主题末尾注明全书的对应章节和页码。 \
  核对版本：vLLM 0.36.0，SGLang 1.0.1，2026 年 12 月 29 日。
]
#counter(page).update(1)
#set page(numbering: "1", header: context {
    let p = here().page()
    if query(heading.where(level: 1)).any(h => h.location().page() == p) { return }
    let ch = query(selector(heading.where(level: 1)).before(here()))
    if ch.len() == 0 { return }
    let c = ch.last()
    set text(font: sans, size: 8pt, fill: luma(100))
    if calc.even(p) { grid(columns: (auto, 1fr), [vLLM 与 SGLang 高管速览], align(right, c.body)) } else { grid(columns: (1fr, auto), c.body, []) }
    v(-0.65em); line(length: 100%, stroke: 0.4pt + luma(180))
  }, footer: context {
    set text(font: sans, size: 8.6pt, fill: luma(80))
    align(if calc.even(here().page()) { left } else { right }, counter(page).display("1"))
  })
#include "/ov0.typ"
#include "/ov1.typ"
#include "/ov2.typ"
#include "/ov3.typ"
#include "/ov4.typ"
#include "/ov5.typ"
