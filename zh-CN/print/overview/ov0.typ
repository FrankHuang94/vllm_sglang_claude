#import "/ovlib.typ": *
#let front(t) = { pagebreak(weak: true); heading(level: 1, outlined: false, bookmarked: true, t); v(1mm) }

#front[如何使用本册]
本册是《vLLM 与 SGLang 技术知识库》的精编本。全书 20 篇、约 300 页，写给动手的工程师。本册约 50 页，写给需要*理解原理、判断方案、提出正确问题*的人，读者只需具备一般的技术常识。

#tbl((auto, 1fr), table.header([你有多少时间], [怎么读]),
  [15 分钟], [“一页看懂”，以及“关键数字”一页],
  [1 小时], [每个主题开头的一句话结论、图和“向团队提问”],
  [一个下午], [通读全册，最后做自测题],
  [需要细节时], [每个主题末尾标明全书的章节与页码])

== 每个主题的结构

每个主题约两页：一句话结论，原理与图，取舍与关键数字，*向团队提问*，以及深入阅读的位置。各主题可以独立阅读，但第一部分的四个主题是其余部分的基础。

== 贯穿全册的例子

为便于比较，多数数字来自同一个例子：*Llama-3.3-70B，FP8 精度，运行在四块 H100 上*，租金每小时 12 美元；典型的聊天请求有 2,000 个输入 token 和 300 个输出 token。记住这台服务器，许多结论就有了具体的尺度。

== 数字从哪里来

- *规格*：厂商公布的参数，均按稠密算力计。
- *计算*：由公式得出，条件写在图下。
- *模拟*：用全书第 11 篇的模拟器或其扩展得出，图下标明“模拟”。
- *报道*：融资、估值等来自公开报道，未经核实。

本册不含在真实 GPU 集群上的实测数据。用于决策之前，请让团队用自己的模型和流量验证。引擎每周都在变化，选项与默认值以所用版本的文档为准。

== 几个基本词

*Token*：模型处理文字的最小单位，一个汉字约为 0.6 到 1 个 token，一个英文单词约 1.3 个。*权重*：模型的参数，运行期间不变。*引擎*：在 GPU 上运行模型、同时服务许多用户的软件，vLLM 和 SGLang 都是引擎。其余术语见书末的术语表。

// ---------- contents ----------
#front[目录]
#v(2mm)
#{
  set par(leading: 0.5em, justify: false)
  show outline.entry: it => block(above: 0.92em, below: 0.92em, link(it.element.location(), grid(columns: (52pt, 1fr, auto), column-gutter: 6pt,
    text(font: sans, size: 9.2pt, fill: c1, weight: "medium", if it.element.supplement != [] [主题 #it.element.supplement]),
    { text(font: sans, size: 10.4pt, fill: ink, weight: "medium", it.element.body); [ ]; box(width: 1fr, text(fill: luma(185), size: 8pt, repeat[.#h(2pt)])) }, text(font: sans, size: 9.6pt, it.page()))))
  outline(title: none, depth: 1)
}

// ---------- one page ----------
#pagebreak(weak: true)
#heading(level: 1, supplement: [], [一页看懂])
#block(above: 3mm, below: 5mm, width: 100%, fill: wash, radius: 2pt, inset: (x: 11pt, y: 9pt), text(font: sans, size: 10.6pt, weight: "medium", fill: ink)[大模型推理的核心，是用有限的显存带宽，让尽可能多的人共用同一次权重读取。])

#let concl(n, t, b) = grid(columns: (22pt, 1fr), column-gutter: 4pt, text(font: sans, size: 15pt, weight: "bold", fill: c1, str(n)), [*#t* #b])
#{
  set par(leading: 0.78em); set text(size: 10pt); set block(spacing: 0.95em)
  concl(1)[两个阶段，两种瓶颈。][预填充（读提示词）受算力限制，解码（写回答）受内存带宽限制。几乎所有技术都在处理这一矛盾。]
  concl(2)[KV 缓存是中心资源。][模型为每个 token 保存约 164 KB 的“记忆”（70B，FP8）。它决定并发、复用和搬运。]
  concl(3)[组批是经济性的来源。][单个用户只用到 H100 算力的 0.3%。约 300 个请求共用权重读取，GPU 才平衡。]
  concl(4)[前缀缓存回报最高。][命中率从零到 80%，同一台服务器的有效吞吐从 9.4 升到每秒 24 个请求以上，代价往往只是调整提示词的顺序。]
  concl(5)[每台服务器都有悬崖。][每秒 10 个请求时 95% 合格，13 个时只剩 12%。按有效吞吐规划，并及早拒绝多余的请求。]
  concl(6)[vLLM 与 SGLang 性能相近。][前者模型与硬件最广，后者在大型 MoE、智能体和强化学习上见长。按功能成熟度和团队经验选择。]
  concl(7)[投机解码几乎是白赚的速度。][好的草稿使每 token 时间缩短到一半以下，且不改变输出分布。]
  concl(8)[大型 MoE 越宽越便宜。][把专家分散到几十块 GPU，读取时间成倍下降，利用率成倍上升，前提是有机架级的高速互连。]
  concl(9)[PD 分离看要求有多严。][流畅度目标严格时，有效吞吐可接近翻倍；要求宽松时几乎没有收益。]
  concl(10)[成本由利用率和命中率决定。][硬件租金在 2026 年上涨，实付价格却下降约八成，靠的是缓存、开放模型和更好的软件。]
}

#v(3mm)
#fig([知识地图：各主题在系统中的位置], src: [数字为主题编号。], canvas(450, 196, {
  let row(y, h, name, items, f) = { node(0, y, 74, h, name, fill: f, stroke: none, size: 9pt); let n = items.len(); let w = (450 - 80 - (n - 1) * 5) / n; for (i, s) in items.enumerate() { node(80 + i * (w + 5), y, w, h, s, fill: white, stroke: 0.7pt + luma(190), size: 8.2pt, tfill: luma(40)) } }
  row(0, 32, [应用与市场], ([成本与市场 *19*], [趋势 *20*], [LoRA *17*]), luma(230))
  row(38, 32, [集群], ([PD 分离 *13*], [分布式、MoE *12*], [运维 *18*], [测量与容量 *15*]), c1.lighten(80%))
  row(76, 32, [引擎], ([调度 *6*], [内存与缓存 *5*], [vLLM *7*], [SGLang *8*], [选型 *9*]), c1.lighten(65%))
  row(114, 32, [加速], ([内核与量化 *10*], [投机解码 *11*], [长上下文、多模态 *14*]), c2.lighten(75%))
  row(152, 32, [基础], ([两个阶段 *1*], [KV 缓存 *2*], [步时间模型 *3*], [模型架构 *4*], [硬件 *16*]), c3.lighten(75%))
}))
