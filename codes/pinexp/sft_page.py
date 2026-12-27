"""Static Chinese report, file:// compatible, no telemetry or external assets."""
from html import escape

from .sft_frames import LABEL


def text(x, precision=2):
    if x is None or x=='':
        return '—'
    if isinstance(x,float):
        return f'{x:.{precision}f}'.rstrip('0').rstrip('.')
    return escape(str(x))


def _pictures(items):
    html='<div class="photos">'
    for filename,caption in items:
        if filename:
            html+=f'<a href="{escape(filename)}" target="_blank" rel="noopener"><img loading="lazy" src="{escape(filename)}" alt="{escape(caption)}">{escape(caption)}</a>'
        else:
            html+=f'<div class="blank">画面不可用<br>{escape(caption)}</div>'
    return html+'</div>'


def _graph(trace,start,stop,key):
    """Do not draw lines through masked data or across long feedback gaps."""
    points=[]
    if key=="opening":
        extra=[(r['visited_at_s'],r['predicted']) for r in trace['steps'] if r['visited'] is True]
        calls=[(r['returned_at_s'],r['sent']) for r in trace['calls'] if r['ack_status']=='returned']
    else:
        extra,calls=[],[]
    for r in trace['feedback']:
        points.append((r['time_s'],r[key] if key=="opening" or r['wrench_valid'] else None))
    valid = [v for t,v in points+extra+calls if t is not None and v is not None and start<=t<=stop]
    if not valid:
        return '<p>本通道没有可用读数</p>'
    lo,hi=min(0,min(valid)),max(0,max(valid))
    if hi==lo:hi+=1
    def x(t):return 68+902*(t-start)/max(.001,stop-start)
    def y(v):return 149-133*(v-lo)/(hi-lo)
    parts=['<svg viewBox="0 0 1000 183" role="img" aria-label="主机时间与反馈曲线">']
    for k in range(4):
        v=lo+(hi-lo)*k/3
        parts.append(f'<path d="M68 {y(v):.2f}H970" stroke="#dfe6e8"/><text x="61" text-anchor="end" y="{y(v)+4:.2f}">{v:.2f}</text>')
    for k in range(6):
        t=start+(stop-start)*k/5
        parts.append(f'<text x="{x(t):.2f}" y="172" text-anchor="middle">{t-start:.1f}s</text>')
    for data,color in ((extra,'#cc7b19'),(points,'#087b71')):
        prev=None
        line=[]
        for t,v in data:
            if t is None or v is None or not start<=t<=stop:
                prev=None
                continue
            cmd='L' if prev is not None and 0<t-prev<=.05 else 'M'
            line.append(f'{cmd}{x(t):.2f},{y(v):.2f}')
            if data is extra:
                parts.append(f'<circle cx="{x(t):.2f}" cy="{y(v):.2f}" r="1.5" fill="{color}"/>')
            prev=t
        if line:
            parts.append(f'<path d="{"".join(line)}" stroke="{color}" fill="none" stroke-width="2"/>')
    for t,v in calls:
        if t is not None and v is not None and start<=t<=stop:
            parts.append(f'<circle cx="{x(t):.2f}" cy="{y(v):.2f}" r="4" fill="#5c43a0"><title>{t-start:.4f} s · {v:g}</title></circle>')
    return ''.join(parts)+'</svg>'


def _call_table(calls,base):
    if not calls:
        return '<p>未找到夹爪调用。请结合记录完整性判断。</p>'
    def rel(v):
        return text(v-base,5) if v is not None and base is not None else '—'
    status={'returned':'有返回','cancelled':'调用前取消','no_return':'未见返回','error':'异常',
            'invalid_timing':'时间异常','event_only':'只有事件记录'}
    s='<div class="scroll"><table><tr>'+''.join(f'<th>{h}</th>' for h in
            ['编号','请求值','进入时刻','返回时刻','耗时(ms)','发出值','记录状态','回执时刻','到位时刻','确认开度','随后读数范围','反馈条数'])+'</tr>'
    for a in calls:
        span='—' if a.get('after_min') is None else f"{text(a['after_min'])} 至 {text(a['after_max'])}"
        cells=[text(a['call_id']),text(a['requested']),rel(a['entered_at_s']),rel(a['returned_at_s']),
               text(1000*(a['returned_at_s']-a['entered_at_s'])) if None not in (a['returned_at_s'],a['entered_at_s']) else '—',
               text(a['sent']),text(status.get(a['ack_status'],a['ack_status'])),rel(a['ack_s']),rel(a['settled_s']),
               text(a['actual']),span,text(a.get('after_count'))]
        s+='<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>'
    return s+'</table></div>'


CSS="""
*{box-sizing:border-box}body{margin:0;color:#1a3749;background:#eff4f5;font:16px/1.62 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1160px;margin:auto;padding:24px}header,section{margin:0 0 16px;padding:22px 28px;border-radius:14px;background:white;border:1px solid #d7e1e4}
header{background:#112e43;color:#fff}header p,header small{color:#daf2f0}h1,h2,p{margin:0 0 9px}h1{font-size:28px}h2{font-size:21px}
p,small,h1,summary,strong{overflow-wrap:anywhere}a{color:#006c63;text-decoration:none;font-weight:600}a:hover{text-decoration:underline}nav{display:flex;gap:16px;flex-wrap:wrap}
nav a{color:#9fede3}small{color:#4a6273}summary{cursor:pointer;color:#075f63;font-weight:600;padding:10px 0}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.metrics div{padding:12px 15px;background:#edf6f4;border-radius:8px}.metrics strong{font-size:24px;display:block}
svg{width:100%;min-width:590px;display:block}svg text{font:14px sans-serif;fill:#486174}
.photos{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:10px 0 16px}.photos img,.blank{aspect-ratio:16/9;width:100%;background:#142837;display:block;border-radius:7px;object-fit:contain;margin-bottom:7px}.photos a,.blank{font-size:14px}
.blank{background:#edf1f3;padding:20px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
th,td{text-align:right;border-bottom:1px solid #e2e8ea;padding:8px}th{background:#f0f6f7}
details{border-top:1px solid #dae5e7}li{overflow-wrap:anywhere}.note{border-left:4px solid #bf7a23;background:#fff8ed;padding:9px 14px;margin:14px 0;overflow-wrap:anywhere}
@media(max-width:700px){main{padding:10px}section,header{padding:15px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.photos{grid-template-columns:1fr}h1{font-size:23px}}
"""


def render(result,trace,inputs,marks,has_form):
    s,info=result['summary'],result['identity']
    base=s['first_feedback_s']
    h=[f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:; base-uri 'none'">
    <title>首次夹持复盘 · {text(info["trial_id"])}</title><style>{CSS}</style>
    <main><header><small>PINEXP　 /　单次 SFT　 /　离线证据</small>
    <h1>从模型预测到夹爪实际开合</h1>
    <p>{text(info["trial_id"])}　·　{ text(info["target"]) }　·　权重 {text(info["version"])} 步</p>
    <p>复位批次 {text(info["reset_batch"])}　·　朝向 {text(info["orientation"])}　·　来源 {text(info["source"])}</p>
    <nav><a href="#timing">调用与反馈</a><a href="#input">模型看到什么</a><a href="#end">实测与末段</a><a href="#rate">复核记录</a></nav></header>
    <section><h2>本轮执行到哪一步</h2><div class="metrics">''']
    for label,value in [('走到的点 / 全部预测',f"{s['visited_points']} / {s['predicted_points']}"),
                        ('已走到的预测峰值',s['visited_peak']),('实际请求峰值',s['sent_peak']),
                        ('反馈峰值',s['feedback_peak'])]:
        h.append(f'<div><small>{label}</small><strong>{text(value)}</strong></div>')
    h.append(f'''</div><div class="note">结束记录　{text(s["stop_reason"])}</div>
    <p>未执行 {s["unvisited_points"]} 点，执行情况未知 {s["unknown_points"]} 点。共 {s["feedback_count"]} 条反馈。程序正常退出或夹爪到位都不能独立证明夹住了销钉。</p>
    <p>状态核对通过 {s["state_matches"]} / {len(inputs)} 块，模型输入与录像配对 {s["linked_camera_inputs"]} / {3*len(inputs)} 张。</p>''')
    h.append(f'''<p>另有 {text(s["joint_returns"])} 条关节指令返回记录，其中 {text(s["joint_linked"])} 条可关联当时引用的反馈。一个模型点可对应多条指令。接口返回不能证明关节已经到位。</p>''')
    if result['issues']:
        h.append('<details open><summary>记录缺口与核对提示</summary><ul>')
        h.extend(f'<li>{text(issue)}</li>' for issue in result['issues'])
        h.append('</ul></details>')
    h.append('''<a href="summary.json">摘要</a>　<a href="steps.csv">逐点预测与执行</a>　<a href="joint_commands.csv">关节指令与状态序号</a>　<a href="feedback.csv">实测角度与开度</a>
    </section><section id="timing"><h2>夹爪调用与实测开度</h2>
    <p>曲线与表格按首条有效反馈后的秒数显示，CSV 保留原主机时刻。橙色为执行器走到的模型目标，紫点为接口返回时记录的请求值，绿色为开度读数。单位沿用设备原值。</p>''')
    if base is not None:
        graph=lambda k:'<div class="scroll">'+_graph(trace,base,s['last_feedback_s'],k)+'</div>'
        h.append(graph("opening"))
        h.append('''<details><summary>查看腕部六维力与力矩</summary><p>按传感器原值绘制，坐标与零点未重新标定。全零或缺失的力样本不连线。任一曲线相邻时刻超过 50 毫秒断开显示，仅用于可视化。</p>''')
        for name in ('fx','fy','fz','mx','my','mz'):
            h.append(f'<b>{name.upper()}</b>'+graph(name))
        h.append('</details>')
    h.append(_call_table(trace['calls'],base))
    h.append('''<p><small>“进入”和“返回”为软件调用时刻。单个位置目标的到位以已保存的控制器记录为准，留空代表缺少证据。返回后的反馈范围只描述相邻时段，不能单独用于归因。</small></p>
    <a href="calls.csv">查看调用、回执和反馈序号</a></section>
    <section id="input"><h2>从最后一块回看实际输入</h2>
    <p>按块展开，点图看原尺寸。输入来自已保存的 224 × 224 数组，高清录像按采集编号和接收时间核对。日志前画面只用于事后观察。两帧差值不代表相机延时。</p>''')
    for j,r in enumerate(reversed(inputs)):
        h.append(f'<details {"open" if j==0 else ""}><summary>第 {r["block"]} 块　·　状态序号 {text(r["state_seq"])}　·　两张腕图相隔 {text(r["view_delta_ms"])} 毫秒</summary>')
        h.append(_pictures([(r["hand_input"],"腕部模型输入"),
                            (r["hand_image"],f"对应录像　#{text(r['hand_frame'])}"),
                            (r["log_hand_image"],f"冻结日志前　#{text(r['log_hand_frame'])}")]))
        h.append('<details><summary>左右两侧输入和对应录像</summary>')
        for role in ('left','right'):
            h.append(_pictures([(r[role+'_input'],LABEL[role]+'模型输入'),
                                (r[role+'_image'],LABEL[role]+f"录像　#{text(r[role+'_frame'])}")]))
        h.append('</details></details>')
    h.append('''<a href="inputs.csv">三路时序索引</a></section>
    <section id="end"><h2>实测开度和末段三路画面</h2>
    <p>仅作找片。下穿开度 20 不能标记真实闭合或夹住。图片显示距离对应反馈时刻的时间差，缺失不补。</p>''')
    for m in marks:
        h.append(f'<b>{m["marker"]}　·　#{m["seq"]}　·　开度 {text(m["opening"])}　·　夹爪状态 {text(m["dof_state"])}</b>')
        h.append(_pictures([(m[r+'_image'],f"{LABEL[r]}　#{text(m[r+'_frame'])}　早 {text(m[r+'_age_ms'])} 毫秒") for r in LABEL]))
    h.append('''<a href="markers.csv">实测时刻索引</a></section>
    <section id="rate"><h2>首次夹持，待人工复核</h2>
    <p>先分清有没有实际收拢、目标是否进入两指之间，再核对首次持有、滑脱和离孔。证据不足留未知。保留本人现场说明和事后复看来源。</p>
    <p><a href="first_grasp_review.csv" download>下载本轮预填表</a>''')
    if has_form:
        h.append('　<a href="first_grasp_review.html">打开本地复核表单</a>　导入预填 CSV 后补记。')
    h.append('''</p><p>整次闭合结束与下一技能开始需另有证据。补记时刻请使用 feedback.csv 中的 time_s 原值。SFT 记录不自动产生高层选择或训练行。</p><a href="decision_boundary.json">选择时刻核查</a>''')
    if result['boundary']['human_marks']:
        h.append('　<a href="submitted_review.csv">另存的人工复核记录</a>')
        review=result['boundary']['human_marks']
        h.append(f"<p>人工补记的主机时刻（秒）　整次闭合结束 {text(review['closure_s'],6)}　·　下一技能开始 {text(review['next_skill_s'],6)}</p>")
    return ''.join(h)+'</section></main></html>'
