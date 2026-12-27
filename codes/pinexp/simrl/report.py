"""A static, self-contained Chinese report. Radio switches use CSS only."""
from __future__ import annotations


from .environment import BUDGETS, PRIORS, SCENARIOS, SHORT
from .experiment import LABELS


STYLE = """
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#1c343e;background:#eff3f2;font-size:16px}
*{box-sizing:border-box}
body{margin:0}main{max-width:1060px;margin:auto;padding:32px 24px 56px}
header{padding:28px 30px;background:#123746;color:white;border-radius:18px}
header p{color:#cedfdf;max-width:47em}header b{color:#75e0c4;letter-spacing:.12em;font-size:14px}
h1,h2,h3{line-height:1.35;margin:12px 0}h1{font-size:clamp(24px,4.1vw,38px)}
h2{font-size:23px}h3{font-size:18px}p,li{line-height:1.8}p{color:#46606a;margin:8px 0}
section{background:white;border-radius:14px;padding:20px 26px;margin-top:18px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:18px}
.cards div{background:white;border-radius:12px;padding:15px 20px}
.cards b{display:block;font-size:30px;color:#056555;font-variant-numeric:tabular-nums}
.cards small{color:#526b76}.table{overflow:auto}table{font-variant-numeric:tabular-nums;border-collapse:separate;border-spacing:0;width:100%;font-size:15px;margin:12px 0}
th,td{white-space:nowrap;text-align:right;padding:10px 9px;border-bottom:1px solid #e8eeec}
th{color:#536970;font-size:14px;background:#f3f7f6}th:first-child,td:first-child{text-align:left}
tbody tr:hover{background:#f0f8f6}
tr.main{font-weight:700;background:#eaf6f1}
i{display:inline-block;height:9px;min-width:3px;background:#598699;border-radius:5px}
.main i{background:#03725e}.bar{text-align:left;width:28%;min-width:84px}
.heatmap td{text-align:center;border:2px solid white;border-radius:7px}
.heatmap td:first-child{font-size:14px;background:#f3f7f6;text-align:left}
.heatmap td:nth-child(2){background:#f3f7f6}.heatmap th{text-align:center}
.heatmap small{font-size:12px;font-weight:400}
.focus{color:#715021;background:#fff5e1;padding:8px 14px;border-radius:9px}
label{display:inline-block;margin-right:10px;padding:6px 10px;cursor:pointer;border-radius:8px;font-size:14px}
input:checked + label{color:#fff;background:#126b60}
.switch .table{display:none}.switch input:nth-of-type(1):checked ~ .p1,
.switch input:nth-of-type(2):checked ~ .p2,.switch input:nth-of-type(3):checked ~ .p3,
.switch input:nth-of-type(4):checked ~ .p4{display:block}
details{margin:12px 0}summary{cursor:pointer;color:#056555;font-weight:700}
a{color:#105e78}footer{margin-top:20px;font-size:14px}
@media(max-width:650px){main{padding:10px}section,header{padding:15px}.cards{grid-template-columns:1fr}.cards div{padding:10px 14px}}
@media print{.switch .table{display:block!important}section{break-inside:avoid}*{print-color-adjust:exact}.bar{display:none}main{padding:0}}
"""


def table(headers, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in headers)
    return f'<div class="table {cls}"><table><thead><tr>{th}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def tr(*cells, main=False):
    return ('<tr class="main">' if main else '<tr>') + "".join(f"<td>{v}</td>" for v in cells) + "</tr>"


def results(data):
    def row(key):
        r = data[key]
        bar = f'<td class="bar"><i style="width:{r["success"]:.2%}"></i></td>'
        text = tr(LABELS[key], f'{r["success"]:.2%}', f'{r["utility"]:.4f}',
                  f'{r["check"]:.1%}', f'{r["elapsed"]:.2f}', main=key == "D")
        return text.replace("</td>", "</td>" + bar, 1)
    return table(["策略", "成功率", "限时成功", "效用", "主动检查", "耗时（秒）"],
                 (row(k) for k in sorted(data, key=lambda k: -data[k]["utility"])))


def differences(data):
    def row(name, r):
        a, b = name.split("-")
        return tr(f"{LABELS[a]} 与 {LABELS[b]}", f'{r["success"]["mean"] * 100:+.2f}',
                  f'{r["utility"]["mean"]:+.4f}',
                  f'{r["utility"]["lo"]:+.4f} 至 {r["utility"]["hi"]:+.4f}')
    return table(["前者减后者", "成功率差（百分点）", "效用差", "各随机种子的效用差范围"],
                 [row(k, v) for k, v in data.items()])


def surface(summary):
    cells = {(c["profile"], c["budget"], c["prior"]): c
             for part in summary.values() for c in part["surface"]}
    metrics = [
        ("C 对 A 效用差", "utility", "A"),
        ("C 对 A 成功率差", "success", "A"),
        ("C 对 B 成功率差", "success", "B"),
        ("D 检查率", "check", None),
    ]
    buttons = "".join(
        f'<input id="m{i}" type="radio" name="view" {"checked" if i==1 else ""}>'
        f'<label for="m{i}">{name}</label>' for i, (name, _, _) in enumerate(metrics, 1))
    panels = []
    for i, (name, metric, base) in enumerate(metrics, 1):
        rows = []
        for s in SCENARIOS:
            for b in BUDGETS:
                held = " · 留出" if b == SHORT and s.seal_short else ""
                line = f"<tr><td>{s.name}{held}</td><td>{b} 秒</td>"
                for p in PRIORS:
                    cell = cells[s.key, b, p]["arms"]
                    value = (cell["C"][metric] - cell[base][metric] if base else cell["D"]["check"])
                    if abs(value) < 1e-12:
                        value = 0.
                    tone = "9,152,123" if value >= 0 else "222,110,53"
                    alpha = min(.42, .04 + abs(value) * (1.25 if base else .38))
                    fmt = f"{value:+.3f}" if metric == "utility" else (
                        f"{value*100:+.1f}" if base else f"{value:.0%}")
                    line += f'<td style="background:rgba({tone},{alpha:.3f})">{fmt}</td>'
                rows.append(line + "</tr>")
        panels.append(table([name, "预算"] + [f"{p:.0%}" for p in PRIORS], rows, f"heatmap p{i}"))
    return '<div class="switch">' + buttons + "".join(panels) + "</div>"


def build_report(config, summary, training):
    common, heldout = summary["test"], summary["transfer"]
    cards = []
    for key, title in (("C-B", "反馈对动作选择的帮助"), ("C-A", "主动检查的总体影响"),
                       ("D-context", "条件计划与分工况阈值")):
        item = common["contrasts"][key]
        cards.append(f'<div>{title}<b>{item["success"]["mean"]*100:+.2f}</b>'
                     f'<small>{key} 成功率差，单位为百分点</small></div>')
    curves = []
    for step in training["learning"]:
        curves.append(tr(step["n_per_action"], f'{step["dev_utility"]:.4f}'))
    strata = []
    for label, part in (("同条件测试", common), ("留出组合", heldout)):
        for key, name in (("positive", "预计有利"), ("nonpositive", "其余")):
            entry = part["strata"][key]
            strata.append(tr(label, name, f'{entry["n"]:,}', f'{entry["predicted"]*100:+.2f}',
                             f'{entry["observed"]*100:+.2f}') if entry else tr(label, name, 0, "无数据", "无数据"))
    desc = table(["模拟工况", "反馈准确率", "已夹住时滑脱率", "检查成本"],
                 [tr(s.name, f"{s.accuracy:.0%}", f"{s.slip:.0%}", f"{s.cost:.2f}") for s in SCENARIOS])
    gap = common["stratum_difference"]
    delta = f"{gap*100:+.2f} 个百分点" if gap is not None else "无法估计"
    seeds = len(config["seeds"])
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>检查何时值得做？｜合成接触决策实验</title><style>{STYLE}</style></head>
<body><main>
<header><b>PINEXP　/　合成数据　·　仅供算法诊断</b>
<h1>看清以后能选得更好，是否就该先检查？</h1>
<p>模拟销钉仍在孔内的两种起点。机器人知道夹住的概率，可以直接继续或重抓，也可检查一次再选择。检查耗时一秒，有可能造成滑脱。以下所有概率和时长均为人为设定，未使用真机记录或 SFT 权重。</p></header>
<div class="cards">{''.join(cards)}</div>
<section><h2>同样的把握，不同的下一步</h2>
<p>每列是检查前持有概率。切换指标看检查何时有益。效用等于限时成功奖励扣除主动检查成本。成功率差用百分点表示。绿色为正，橙色为负。标有“留出”的一行仅用于单独复测。</p>
{surface(summary)}
<p>对照 50% 这一列的普通检查、高代价和紧张预算。多拿一条证据、改变下一步动作、提高限时成功率，是三个不同的问题。</p></section>
<section><h2>同条件新样本 · 13 种策略</h2>
<p>按平均效用排序。每种策略使用相同的 {common['overall']['D']['n']:,} 个测试世界，覆盖 {len(common['surface'])} 个等权条件与 {seeds} 个训练种子。各策略彼此配对，样本量不可跨策略相加。</p>
{results(common['overall'])}
<details open><summary>怎样理解这些对照</summary>
<p>A 直接选择收益较高的动作。B 检查前先决定后续。C 检查后可据反馈重选。D 比较 A 与 C 的预测效用，正好相同时直接行动。等待组被动观察一秒后也能重选。反应式规则在持有概率低于一半时重抓。</p>
<p>固定优选、置信度和信息增益的阈值由独立开发样本选择。分工况规则对每种条件和预算各调一个置信度阈值。开环评分先比较 A 与 B，若查则允许改选。表格 Q 学习用实际模拟奖励和下一步最大价值更新。</p>
<p class="focus">训练信息有差别。条件计划使用模拟器提供的训练状态标签。表格 Q 只读可见信息和奖励。模拟器预先给出了校准的持有概率，没有检验视觉融合、实际传感性能或真实检查技能。</p>
</details>
<details><summary>查看各策略的配对差值</summary>
{differences(common['contrasts'])}
<p>范围展示随机种子的最小值到最大值，仅反映此次重复模拟的波动。这里没有进行统计显著性检验。</p></details></section>
<section><h2>预测与复测 · C 相对 A</h2>
<p>先冻结预报，再在相同的模拟世界中分别执行两个方案。按预测的限时成功率差是否大于零分层。同条件测试中新样本的两层实际收益差为 {delta}。空层不能用于判断两层差异。</p>
{table(['样本','层','配对数','预测差（百分点）','模拟差（百分点）'], strata)}
<details open><summary>单独留出弱证据与 4 秒预算的组合</summary>
<p>该组合未进入训练或调参。条件计划使用弱证据下的事件表，按剩余时间重新计算价值。表格 Q 与分工况阈值原样沿用弱证据、6 秒预算下的策略。模拟器只改变符号反馈的准确率，未遮挡像素。</p>
{results(heldout['overall'])}</details></section>
<section><h2>学习进度与模拟假设</h2>
<p>表格 Q 在开发集的平均效用。横向比较使用最后一次更新后的模型，不挑最好的一轮。</p>
{table(['每个工况、先验、时限、首动作已采样次数','开发集 Q 策略效用'],curves)}
{desc}
<p>“重抓总占优”作为负对照。等待不引入滑脱，反馈准确率为 57%。动作本身耗时 2 秒或 4 秒，检查或等待另外占用 1 秒。超时计失败，耗时按时限截断。全部定义见配置。</p></section>
<footer>仅限仿真　·　<a href="config.json">参数与版本</a>　·　<a href="cells.csv">逐格结果</a>　·　<a href="summary.json">汇总数据</a>　·　<a href="training.json">调参与训练记录</a></footer>
</main></body></html>"""
