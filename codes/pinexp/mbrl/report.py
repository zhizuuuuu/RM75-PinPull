"""Self-contained, offline report for the constrained contact simulator."""
from __future__ import annotations

import html
import json
import math


METHODS = {
    "learned": ("分轮学习", "#027564", ""),
    "uniform": ("均匀探索", "#7255ae", "7 4"),
    "frozen": ("初始规划", "#376799", "3 4"),
    "rule": ("固定规则", "#b35715", "11 5"),
}


def _rate(value):
    return f"{value:.2%}"


def _gap(a, b):
    points = round((a - b) * 100, 2)
    return f"{points:+.2f}" if points else "0.00"


def _table(headers, rows, caption):
    th = "".join(f'<th scope="col">{v}</th>' for v in headers)
    tr = "".join(
        f'<tr><th scope="row">{name}</th>' + "".join(f"<td>{v}</td>" for v in values) + "</tr>"
        for name, *values in rows
    )
    return (f'<div class="scroll"><table aria-label="{caption}"><thead><tr>{th}</tr></thead>'
            f'<tbody>{tr}</tbody></table></div>')


def _diagnostics(summary):
    rows = summary.get("paired_test")
    if not rows:
        return ""
    changes = []
    for key in ("rule", "frozen", "uniform"):
        diffs = [x["learned"] - x[key] for x in rows]
        changes.append([METHODS[key][0], sum(d > 0 for d in diffs), diffs.count(0),
                        sum(d < 0 for d in diffs),
                        f"{_gap(min(diffs), 0)} 至 {_gap(max(diffs), 0)}"])
    table = _table(["对照", "更高", "相同", "更低", "差值范围（百分点）"], changes,
                   "各随机种子中分轮学习的成功率与对照比较")
    return f"""<details><summary>换一个随机种子，差值还一样吗？</summary>
<p>逐个种子配对比较，统计分轮学习的成功率比各组更高、相同或更低的次数。</p>
{table}<p class="note">范围显示最小到最大差值。这里只描述模拟波动，未作显著性检验。</p></details>"""


def _chart(curves):
    """Render the development series independently of the terminal test results."""
    values = [row["metrics"][k]["success"] for row in curves for k in METHODS]
    low, high = min(values), max(values)
    if not 0 <= low <= high <= 1:
        raise ValueError("expected probabilities in development curves")
    step = next(s for s in (.005, .01, .025, .05, .1, .2, .25) if high - low <= 4 * s)
    lower = max(0., math.floor(low / step) * step)
    upper = min(1., max(lower + step * 3, math.ceil(high / step) * step))
    lower = min(lower, upper - 3 * step)

    def x(i):
        return i / (len(curves) - 1) if len(curves) > 1 else .5

    def y(value):
        return (upper - value) / (upper - lower)

    ticks, paths, labels, dots, legend = [], [], [], [], []
    for i in range(1 + round((upper - lower) / step)):
        v = lower + step * i
        ticks.append(f'<div class="tick" style="top:{y(v):.5%}"><span>{v:.1%}</span></div>')
    for i, row in enumerate(curves):
        if i % max(1, math.ceil((len(curves) - 1) / 5)) == 0 or i == len(curves) - 1:
            labels.append(f'<span class="round-id" style="left:{x(i):.5%}">{int(row["round"])}</span>')
    for key, (title, color, dash) in METHODS.items():
        coordinates = [(x(i), y(c["metrics"][key]["success"])) for i, c in enumerate(curves)]
        points = " ".join(f"{u*1000:.4f},{v*220:.4f}" for u, v in coordinates)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        paths.append(f'<polyline stroke="{color}" points="{points}" stroke-width="{3 if not dash else 2}"'
                     f' vector-effect="non-scaling-stroke"{dash_attr}/>')
        for i, (u, v) in enumerate(coordinates):
            dots.append(f'<i class="point" data-i="{i}" style="left:{u:.5%};top:{v:.5%};'
                        f'background:{color}"></i>')
        legend.append(f'<div><span><i class="swatch" style="background:{color}"></i>{title}</span>'
                      f'<b id="dev-{key}">{_rate(curves[-1]["metrics"][key]["success"])}</b></div>')
    return f"""
<div class="chart-wrap">
  <div class="chart" aria-hidden="true">
    {''.join(ticks)}{''.join(labels)}
    <svg viewBox="0 0 1000 220" preserveAspectRatio="none" fill="none">{''.join(paths)}</svg>
    <div id="cursor"></div>{''.join(dots)}
  </div>
  <div class="legend">
    <small id="selection">末轮 · 开发集限时成功率</small>{''.join(legend)}
    <p id="count"></p>
  </div>
</div>"""


STYLE = """
:root{color-scheme:light;--ink:#143746;--muted:#496470;--line:#dbe6e7;--green:#027564}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;color:var(--ink);background:#edf3f3;font:16px/1.64 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;padding:24px;margin:auto}
header{border-radius:20px;background:#123342;color:white;padding:30px 34px}
header p{color:#cce2e7;margin-bottom:0}
header small{color:#8de7d1;font-weight:650;letter-spacing:.06em}
h1,h2,h3{margin:0;line-height:1.4}h1{font-size:clamp(25px,4.4vw,37px);margin:12px 0 5px}
h2{font-size:clamp(20px,3.3vw,25px)}h3{font-size:17px;margin:0 0 10px}h1,h2{text-wrap:balance}
p{margin:8px 0 14px;color:var(--muted)}small,.note{font-size:14px;color:var(--muted)}
section{margin-top:16px;border:1px solid var(--line);background:white;border-radius:18px;padding:24px 28px}
.eyebrow{display:block;font-size:13px;font-weight:700;color:var(--green);letter-spacing:.06em;margin-bottom:5px}
.controls{display:grid;gap:12px;grid-template-columns:1.4fr 1fr 1fr 1fr;margin:16px 0}
label{display:block;color:var(--muted);font-size:14px;min-width:0}
select{display:block;width:100%;font:inherit;color:var(--ink);font-size:16px;border-radius:9px;border:1px solid #a5bdc2;background:#f9fbfc;padding:9px 6px;margin-top:4px;min-height:44px;cursor:pointer}
select:disabled{opacity:1;background:#eef3f4;cursor:default}
:focus-visible{outline:3px solid #ae6619;outline-offset:3px}
.pair,.chart-wrap{display:grid;grid-template-columns:1.12fr 1fr;gap:18px}
.choice{background:#eff8f5;padding:18px 20px;border-radius:12px}
.choice h3{color:#0b6355;font-size:22px}
.choice p,.branch p,.legend p{font-size:14px;margin:13px 0 0}
.between,.legend div{display:flex;align-items:center;justify-content:space-between;gap:8px}
.between{font-size:15px;margin-top:11px}
meter{height:10px;width:100%;display:block;margin-top:4px;appearance:none;border:none;background:#d7e6e3;border-radius:8px}
meter::-webkit-meter-bar{border:none;background:#d7e6e3}
meter::-webkit-meter-optimum-value{background:var(--green);border-radius:8px}
meter::-moz-meter-bar{background:var(--green);border-radius:8px}
.branch{border:1px solid var(--line);border-radius:12px;padding:18px 20px}
.signal{border-bottom:1px solid var(--line);padding:7px 0;display:grid;grid-template-columns:1fr auto;gap:8px}
.signal b{color:var(--green)}.signal span{font-size:15px}
.chart-wrap{grid-template-columns:minmax(0,1fr) 232px;gap:32px;align-items:center;margin:22px 0}
.chart{position:relative;height:220px;margin:14px 15px 34px 59px}
.chart svg{position:absolute;display:block;width:100%;height:100%;inset:0;overflow:visible}
.tick,.round-id{position:absolute;font-size:13px;color:var(--muted)}
.tick{left:0;right:0;border-top:1px solid var(--line)}
.tick span{position:absolute;top:0;right:calc(100% + 9px);transform:translateY(-50%)}
.round-id{top:calc(100% + 10px);transform:translateX(-50%)}
.point{position:absolute;width:5px;height:5px;border-radius:50%;transform:translate(-50%,-50%)}
.point.active{width:10px;height:10px;border:1.5px solid white}
#cursor{position:absolute;top:0;bottom:0;width:1px;background:#779498}
.legend{border-radius:12px;background:#f3f7f8;padding:14px 18px}
.legend div{margin:7px 0}
.swatch{display:inline-block;margin-right:7px;border-radius:50%;height:10px;width:10px}
.slider{display:flex;align-items:center;gap:13px;max-width:620px;margin-bottom:16px}
input[type=range]{min-width:0;flex:1;accent-color:var(--green);height:28px;cursor:pointer}
output{min-width:54px;font-weight:bold}
.scroll{overflow:auto}table{border-spacing:0;width:100%;font-size:15px}
details th:first-child{position:sticky;left:0;background:#f4f8f8}
details tbody th:first-child{background:white}
th,td{text-align:right;white-space:nowrap;padding:12px 10px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}thead th{font-size:14px;background:#f4f8f8;color:var(--muted)}
tbody th{font-weight:500}.test tbody tr:first-child{background:#eff8f5;color:#04594b;font-weight:700}
.test tbody tr:first-child th{font-weight:700}
details{margin-top:14px}summary{color:var(--green);font-weight:650;cursor:pointer}
.method{display:grid;grid-template-columns:1fr 1fr;gap:9px 24px}
.method p{margin:0;font-size:15px}.method b{color:var(--ink)}
.callout{background:#fffaef;color:#75501d;font-size:15px;padding:13px 16px;border-radius:10px;margin-bottom:0}
footer{padding:16px 0;color:var(--muted);font-size:13px}
@media(max-width:760px){
main{padding:12px}section,header{padding:18px}section{margin-top:12px}
.controls{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.pair,.chart-wrap,.method{grid-template-columns:minmax(0,1fr);gap:12px}
.chart{height:180px;margin-left:53px}.chart-wrap{margin-bottom:8px}
.choice,.branch{padding:14px}.legend{display:grid;grid-template-columns:1fr 1fr;gap:0 14px;font-size:14px;padding:12px}
.legend small,.legend p{grid-column:1/-1}.legend p{margin-top:1px}
.legend div{flex-wrap:wrap;gap:2px;margin:4px 0}
th,td{padding:10px 6px}th:first-child{padding-left:2px}table,thead th{font-size:13px}
}
@media(max-width:450px){.test th{white-space:normal}.test th[scope=row]{white-space:nowrap}.swatch{margin-right:4px}header small{letter-spacing:0;font-size:12px}details .scroll:before{content:'表格可左右滑动';font-size:12px;color:var(--muted)}}
@media print{body{background:white}main{padding:0}section,header{break-inside:avoid}header,header small,header p{background:white;color:#173a47}*{print-color-adjust:exact}.slider{display:none}}
"""


SCRIPT = r"""
'use strict';
const $ = id => document.getElementById(id);
const {curves, examples, profiles} = JSON.parse($('data').textContent);
const names = {advance:'继续拔', regrasp:'重新抓', check:'先检查', help:'证据不足，求助'};
const fmt = n => n == null ? '缺少数据' : (n*100).toFixed(2)+'%';
const methods = ['learned','uniform','frozen','rule'];
function options(id, values, title, selected) {
  const el = $(id);
  el.replaceChildren(...values.map(v => new Option(title(v), String(v))));
  if (values.includes(selected)) el.value = String(selected);
  else el.selectedIndex = values.length - 1;
  el.disabled = values.length < 2;
}
function profileChanged() {
  const subset = examples.filter(e=>e.profile===$('profile').value);
  const unique = field => [...new Set(subset.map(e=>e[field]))].sort((a,b)=>a-b);
  options('budget',unique('budget'),v=>v+' 秒',Number($('budget').value||6));
  options('prior',unique('p'),v=>Math.round(v*100)+'%',Number($('prior').value||.5));
  update();
}
function update() {
  const i = $('round').selectedIndex, row = curves[i];
  const example = examples.find(e => e.profile===$('profile').value &&
    e.round===row.round && e.budget===Number($('budget').value) && e.p===Number($('prior').value));
  $('slider').value = i;
  $('roundLabel').textContent = '第 '+row.round+' 轮';
  $('selection').textContent = '第 '+row.round+' 轮 · 开发集限时成功率';
  $('count').textContent = '每条学习路线累计 '+row.n_train.toLocaleString('zh-CN')+' 次模拟训练交互';
  $('cursor').style.left = (curves.length===1 ? 50 : 100*i/(curves.length-1))+'%';
  document.querySelectorAll('.point').forEach(dot=>dot.classList.toggle('active',Number(dot.dataset.i)===i));
  for (const k of methods) $('dev-'+k).textContent = fmt(row.metrics[k].success);
  $('comparison').hidden = !example;
  $('missing').hidden = !!example;
  if (!example) return;
  $('decision').textContent = '分轮策略建议'+names[example.first];
  $('rule').textContent = names[example.rule];
  for (const key of ['direct','check']) {
    $(key).textContent = fmt(example[key]);
    $(key+'Bar').value = example[key] ?? 0;
  }
  const diff = (example.check - example.direct)*100;
  $('explain').textContent = example.direct==null || example.check==null
    ? '样本不足，暂时不能比较两条路线。'
    : Math.abs(diff)<.005 ? '两条路线的预测成功率差小于 0.005 个百分点。'
    : '先检查的预测成功率比直接行动'+(diff>0?'高 ':'低 ')+Math.abs(diff).toFixed(2)+' 个百分点。';
  $('branchTitle').textContent = example.first==='check' ? '检查后按反馈重选' : '假如先检查，接下来会怎样？';
  for (let k=0;k<2;k++) {
    const action = example.branches?.[k];
    $('branch'+k).textContent = action === 'help' ? '未覆盖' : names[action] ?? '未覆盖';
  }
}
options('round', curves.map(c=>c.round), v=>'第 '+v+' 轮', curves[curves.length-1].round);
options('profile', profiles.filter(p=>examples.some(e=>e.profile===p.key)).map(p=>p.key),
        k=>profiles.find(p=>p.key===k).name, 'normal');
$('slider').max = curves.length-1;
$('slider').disabled = curves.length===1;
$('slider').oninput = () => { $('round').selectedIndex=Number($('slider').value); update(); };
$('profile').onchange = profileChanged;
for (const id of ['prior','budget','round']) $(id).onchange = update;
profileChanged();
"""


def render(summary: dict) -> str:
    """Build one portable page. Keep raw episode logs and any local paths out."""
    if summary.get("synthetic") is not True:
        raise ValueError("This report is for synthetic runs only")
    curves, profiles, test = summary["curves"], summary["profiles"], summary["test"]
    seed = int(summary["seeds"][0])
    exported = dict(curves=curves, examples=summary["examples"],
                    profiles=[dict(key=p["key"], name=p["name"]) for p in profiles])
    data = json.dumps(exported, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("<", r"\u003c")
    development = _table(
        ["轮次", "累计交互", *(v[0] for v in METHODS.values())],
        ([int(c["round"]), int(c["n_train"]), *(_rate(c["metrics"][k]["success"]) for k in METHODS)]
         for c in curves), "按轮次列出的开发集限时成功率")
    overall = _table(
        ["策略", "限时成功率", "检查率", "分轮学习减本组<br>（百分点）"],
        ([name, _rate(test[k]["success"]), _rate(test[k]["check"]),
          "—" if k == "learned" else _gap(test["learned"]["success"], test[k]["success"])]
         for k, (name, _, _) in METHODS.items()), "独立测试结果")
    by_profile = _table(
        ["情景", *(v[0] for v in METHODS.values()), "分轮检查率"],
        ([html.escape(p["name"]), *(_rate(p["metrics"][k]["success"]) for k in METHODS),
          _rate(p["metrics"]["learned"]["check"])] for p in profiles), "独立测试按情景汇总")
    learned = test["learned"]
    sensitivity = summary["sensitivity_without_same"]
    reduced_gap = _gap(sensitivity["learned"]["success"], sensitivity["rule"]["success"])
    resource_table = _table(
        ["收集方式", "训练回合", "检查次数", "高层动作次数", "模拟用时（秒）"],
        ([METHODS[k][0], f"{r['episodes']:,}", f"{r['checks']:,}", f"{r['actions']:,}",
          f"{r['seconds']:,.0f}"] for k, r in summary["training_resources"].items()),
        "各随机种子合计的训练资源")
    coverage = ""
    if {"n", "changed_plan", "abstentions"} <= learned.keys():
        coverage = (f'<p class="note">每组在相同的 {int(learned["n"]):,} 个模拟测试样本上评测。'
                    f'对比初始规划，分轮学习在 {_rate(learned["changed_plan"])} 的决策情形中改变了首动作或后续分支，'
                    f'另有 {int(learned["abstentions"]):,} 次求助。改变选择不保证提高成功率。</p>')
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>RM75 · 分轮学习与固定规则对照</title><style>{STYLE}</style></head>
<body><main><header>
<small>RM75　·　合成模拟　·　{len(summary['seeds'])} 个随机种子</small>
<h1>销钉还没拔出，下一步怎么选？</h1>
<p>机器人知道销钉还在孔里，只能估计自己有没有夹住。它可以继续拔、重抓，或先花 1 秒检查。检查可能让销钉滑脱。只有在时限内成功才得 1 分，检查不另扣分。</p>
</header>
<section><span class="eyebrow">01　/　单次决策 · 种子 {seed}</span>
<h2>先检查，还是直接行动？</h2>
<p><strong>4 秒与 6 秒只用于模拟接触后的剩余时间。</strong>现场一次完整拔取预计约 1 至 2 分钟，实际耗时和时限待周五核实。</p>
<p class="note">改变剩余时间或夹住的概率，看看推荐动作会不会变。切换轮次可比较同一情景下学习前后的选择。</p>
<noscript>交互算例需要在本地浏览器启用 JavaScript。下方数据表仍可阅读。</noscript>
<div class="controls">
<label>模拟情景<select id="profile"></select></label><label>剩余时间<select id="budget"></select></label>
<label>夹住的概率<select id="prior"></select></label><label>学习轮次<select id="round"></select></label>
</div>
<p id="missing" hidden>此组合没有保存的算例。请更换情景或轮次。</p>
<div class="pair" id="comparison" aria-live="polite" hidden>
<div class="choice"><h3 id="decision"></h3>
<div class="between">直接行动的成功估计<b id="direct"></b></div><meter id="directBar" aria-label="直接行动" min="0" max="1"></meter>
<div class="between">先检查的成功估计<b id="check"></b></div><meter id="checkBar" aria-label="先检查" min="0" max="1"></meter>
<p id="explain"></p></div>
<div class="branch"><h3 id="branchTitle"></h3>
<div class="signal"><span>反馈 0 · 更像没夹住</span><b id="branch0"></b></div>
<div class="signal"><span>反馈 1 · 更像已夹住</span><b id="branch1"></b></div>
<p>同样的起点，固定规则会<b id="rule"></b>。如果它选择检查，看到 0 就重抓，看到 1 就继续拔。</p>
</div></div>
<p class="note">“直接行动”取继续拔与重抓中估计较好的一项。两项估计都只针对当前算例。反馈可能有误，预测也可能和独立测试结果不同。</p>
</section>
<section><span class="eyebrow">02　/　开发集 · 全部种子与情景</span>
<h2>学了几轮，限时成功率怎么变？</h2>
<p>每轮结束后冻结版本，在开发样本上比较。横轴是轮次，纵轴按数据范围缩放。上方情景只影响单次算例。</p>
{_chart(curves)}
<label class="slider">查看轮次<input type="range" min="0" id="slider" step="1"><output id="roundLabel" for="slider"></output></label>
<details><summary>逐轮成功率和累计交互数</summary>{development}</details>
<div class="method"><p><b>分轮学习</b>　用上一轮的判断选动作，也留出机会探索。每轮结束再更新。</p>
<p><b>均匀探索</b>　同样多的训练机会，均匀尝试首动作，再用相同方法更新。</p>
<p><b>初始规划</b>　保留两条学习路线共同的起始版本，后续不更新。</p>
<p><b>固定规则</b>　夹住的概率大于 0.35 且小于 0.65 时才检查。低于或等于下界时重抓，达到上界就继续拔。</p></div>
</section>
<section><span class="eyebrow">03　/　独立模拟测试 · 各方法使用冻结版本</span>
<h2>分轮学习能否胜过对照？</h2>
<p>每个种子下，两条学习路线各用 {int(summary['train_per_seed']):,} 次训练交互，包含共同的初始数据。最右列为成功率差，正值表示分轮学习更高。</p>
<div class="test">{overall}</div>
{coverage}
<p>与固定规则比较，看整套方法是否有用。与初始规划比较，看增加交互并更新带来多少变化。与均匀探索比较，看选择哪种动作来收集经验是否有帮助。</p>
<details open><summary>按情景看限时成功率与分轮策略的检查率</summary>{by_profile}</details>
<p class="note">留意两个负对照。随机反馈无法可靠区分夹持状态。重抓总占优时，知道是否夹住也很难改变最优选择。可以据此检查策略是否仍频繁检查。</p>
<p><b>哪些情景影响了总分？</b> 保留上表全部结果。另做一项事后核对，去掉“重抓总占优”后，分轮学习相对固定规则的差值为 {reduced_gap} 个百分点。各情景分别拟合规划器，固定规则共用一组阈值。两者之差还包含适应工况和训练资料的影响。</p>
<details><summary>两种收集方式花了多少资源？</summary>{resource_table}
<p>合计所有随机种子，每条路线计入相同的初始数据。训练回合数相同。检查会多花一个动作和一段时间，按实际模拟时长统计，未计入复位。</p></details>
{_diagnostics(summary)}
<p class="callout">全部结果来自模拟器。夹持概率由模拟器给出，未加载 π0.5 权重，未连接机械臂。这里没有测量视觉识别、力传感器或真实抓拔技能。表中的差值不能用于推断真机增益。</p>
</section><footer>RM75 拔销研究　·　高层决策模拟　·　离线报告</footer>
</main><script type="application/json" id="data">{data}</script><script>{SCRIPT}</script></body></html>"""
