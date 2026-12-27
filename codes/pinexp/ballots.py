"""Paired, offline E0 visibility pilot. No video access or paper labels."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
from random import Random
import tempfile

from . import evidence as e


REVIEWERS = {"A": "r01", "B": "r02"}
DIRECTIONS = {f"Pull out the pin from the {row} {col}.": x + y
              for row, y in [("lower", "下"), ("upper", "上")]
              for col, x in [("left", "左"), ("right", "右")]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _output(path, source):
    dest = Path(path).resolve()
    require(not dest.exists() and not dest.is_relative_to(Path(source).resolve()),
            "choose a fresh output directory outside the source")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def _private_pack(folder, meta, answers):
    """A separate, minimal pinexp-e0-1 pack with zero physical labels."""
    folder.mkdir()
    (folder / "index.json").write_text(e._dump(meta), encoding="utf-8")
    e._write_csv(folder / "labels.csv", e.LABELS, ({"sample_id": s["sample_id"]}
                                                for s in meta["samples"]))
    e._write_csv(folder / "predictions.csv", e.PREDICTIONS,
                 (dict(sample_id=s["sample_id"], mode=m) for s in meta["samples"] for m in e.MODES))
    for reviewer, rows in answers.items():
        dest = folder / "blind" / reviewer
        dest.mkdir(parents=True)
        e._write_csv(dest / "ballot.csv", e.BALLOT, rows)
    return e.score(folder)["blind"]


def _sheet(pack, sample, mode, by_id):
    ids = sample["history"]
    require(len(ids) == 3 and ids[-1] == sample["sample_id"], "expected three causal observations")
    for j, sid in enumerate(ids):
        row = by_id[sid]
        require(row["run_id"] == sample["run_id"] and row["index"] == sample["index"] + j - 2
                and row["target"] == sample["target"]
                and row["observed_at_s"] <= sample["observed_at_s"],
                "noncausal or inconsistent history")
        from PIL import Image
        with Image.open(pack / "frames" / (sid + ".png")) as frame:
            require(frame.size == (672, 224) and sha256(frame.tobytes()).hexdigest() == row["frame_sha256"],
                    "changed input frame")
    sheet = e._sheet(sample, mode, "hand", pack / "frames")
    data = io.BytesIO()
    sheet.save(data, "PNG")
    return base64.b64encode(data.getvalue()).decode("ascii")


def make(pack, out, seed=121518):
    src, dest = Path(pack), _output(out, pack)
    meta = e._read(src / "index.json")
    require(meta["schema"] == "pinexp-e0-1" and meta["camera"] == "hand" and meta["history"] == 3,
            "requires the wrist-based E0 archive")
    samples = {s["sample_id"]: s for s in meta["samples"]}
    ids = sorted({sid for mapping in meta["ballots"].values() for sid, _ in mapping.values()})
    require(len(ids) == 9 and len({samples[sid]["run_id"] for sid in ids}) == 9,
            "need nine existing anchors from distinct runs")
    require(all(samples[sid].get("split") not in ("test", "exclude") for sid in ids),
            "skip test and excluded runs")
    rng = Random(seed)
    rng.shuffle(ids)
    assignment = dict(zip(ids, e.MODES * 3))
    images = {sid: _sheet(src, samples[sid], mode, samples) for sid, mode in assignment.items()}
    reviewer_rows, mappings, pages = {}, {}, {}
    orders = []
    for name, reviewer in REVIEWERS.items():
        order = list(ids)
        rng.shuffle(order)
        if orders and order == orders[0]:
            order.reverse()
        orders.append(order)
        rows, mapping, public = [], {}, []
        for sid in order:
            item = "b" + format(rng.getrandbits(96), "024x")
            target = samples[sid]["target"]
            require(target in DIRECTIONS, "unknown four-task prompt")
            rows.append(dict(item=item, target=target, evidence=""))
            mapping[item] = [sid, assignment[sid]]
            public.append(dict(item=item, target=target, direction=DIRECTIONS[target], image=images[sid]))
        reviewer_rows[reviewer], mappings[reviewer] = rows, mapping
        items = json.dumps(public, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
        pages[name] = HTML.replace("@@NAME@@", name).replace("@@ITEMS@@", items)
    minimal = dict(schema="pinexp-e0-1", exploratory_only=True, camera="hand", history=3,
                   seed=seed, samples=[samples[s] for s in ids], ballots=mappings,
                   counters=dict(runs=9, samples=9, blind_anchors=9, comparable_prefixes=9,
                                 reviewers=2), source_index_sha256=sha256((src / "index.json").read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "pack"
        folder.mkdir()
        for name, page in pages.items():
            (folder / f"E0-{name}.html").write_text(page, encoding="utf-8")
        _private_pack(folder / "private", minimal, reviewer_rows)
        folder.rename(dest)
    return dict(reviewers=2, items_each=9, by_mode=dict(Counter(assignment.values())), seed=seed)


def _votes(votes):
    submitted = [x for x in votes if x]
    readable = [x for x in submitted if x != "4"]
    return dict(submitted=len(submitted), missing=len(votes) - len(submitted),
                no_evidence=submitted.count("4"), decidable=len(readable),
                decidable_rate=e._rate(len(readable), len(submitted)))


def collect(package, out, a=None, b=None):
    dest = _output(out, package)
    require(a is not None or b is not None, "provide --a or --b")
    source = Path(package) / "private"
    meta = e._read(source / "index.json")
    require(set(meta["ballots"]) == set(REVIEWERS.values()), "use the paired E0 pilot only")
    identities = {tuple(pair) for pair in meta["ballots"]["r01"].values()}
    require(len(identities) == 9 and identities == {tuple(p) for p in meta["ballots"]["r02"].values()}
            and Counter(m for _, m in identities) == Counter({m: 3 for m in e.MODES}),
            "mismatched paired design")
    responses, paired = {}, {pair: [] for pair in identities}
    individual = {}
    for name, csv_path in [("A", a), ("B", b)]:
        reviewer = REVIEWERS[name]
        mapping = meta["ballots"][reviewer]
        path = Path(csv_path) if csv_path else source / "blind" / reviewer / "ballot.csv"
        rows = e._read_csv(path, e.BALLOT, ("item",), [(item,) for item in mapping])
        responses[reviewer] = list(rows.values())
        votes = {}
        for item, pair in mapping.items():
            answer = rows[item,]["evidence"]
            e._class(answer, 5)
            votes[tuple(pair)] = answer
            paired[tuple(pair)].append(answer)
        individual[name] = _votes(list(votes.values())) | {
            "by_mode": {m: _votes([v for (_, mode), v in votes.items() if m == mode]) for m in e.MODES}}
    pairs = [x for x in paired.values() if all(x)]
    readable = [x for x in pairs if "4" not in x]
    summary = dict(exploratory_only=True, physical_accuracy=None,
                   limitation="不同输入条件使用不同片段，仅作双人可见性初筛。",
                   individual=individual, pairs=len(pairs),
                   disagreement=e._rate(sum(x != y for x, y in pairs), len(pairs)),
                   decidable_pairs=len(readable),
                   decidable_disagreement=e._rate(sum(x != y for x, y in readable), len(readable)))
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        # PinExp validates every item, original target and evidence code.
        summary["by_mode"] = _private_pack(folder / "private", meta, responses)
        (folder / "summary.json").write_text(e._dump(summary), encoding="utf-8")
        folder.rename(dest)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make")
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--seed", type=int, default=121518)
    p.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("collect")
    c.add_argument("--package", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--a", type=Path)
    c.add_argument("--b", type=Path)
    args = parser.parse_args()
    result = make(args.pack, args.out, args.seed) if args.cmd == "make" else collect(
        args.package, args.out, args.a, args.b)
    print(e._dump(result), end="")


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>E0 · 画面判读 @@NAME@@</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#17343d;font:16px/1.5 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1080px;margin:auto;padding:16px 22px 30px}header,.nav,.spread,footer{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.spread,footer{justify-content:space-between}header{padding:6px 0 16px;border-bottom:1px solid #ccd9dd}
mark{background:#103944;color:white;padding:5px 11px;border-radius:6px;font-weight:bold}h1{font-size:24px;margin:4px 0}
h2{font-size:19px;margin:4px 0 8px}p{margin:6px 0 12px}.muted{font-size:14px;color:#45626b}
button{cursor:pointer;border:1px solid #b8cbd1;color:inherit;border-radius:9px;background:white;font:inherit;padding:9px 14px;min-height:43px}
button:hover{border-color:#007563}button:focus-visible{outline:3px solid #ba7200;outline-offset:2px}
button:disabled{opacity:.45;cursor:default}.main{color:white;background:#086759;border-color:transparent;font-weight:600}
.nav{margin:12px 0;gap:5px}.nav button{padding:5px;min-width:38px;min-height:36px}
.nav .done{background:#d2f0e8;color:#005448;border-color:#71baa8}.nav [aria-current=step]{box-shadow:0 0 0 2px #174d5d inset;font-weight:bold}
.layout{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(305px,1fr);align-items:start;gap:18px}
.panel{background:white;border-radius:14px;border:1px solid #d9e3e6;padding:18px}
figure{margin:0;text-align:center}figcaption{font-size:14px;margin-bottom:9px;color:#45626b}
.photo{background:#18303a;display:flex;align-items:center;justify-content:center;min-height:280px;padding:5px;border-radius:10px}
#photo{max-width:100%;max-height:max(300px,calc(100vh - 280px));height:auto;width:auto;object-fit:contain;cursor:zoom-in}
#photo.single{width:min(100%,448px);max-height:none}
#photo:focus-visible{outline:3px solid #e5ad44}
#choices button{display:flex;width:100%;text-align:left;gap:13px;align-items:center;margin:8px 0;font-size:16px}
#choices button span{display:grid;place-items:center;width:26px;height:26px;background:#e4ecef;border-radius:5px}
#choices [aria-pressed=true]{background:#daf4ec;border:2px solid #00705d;font-weight:bold;padding:8px 13px}
#choices [aria-pressed=true] span{background:#006855;color:white}
footer{margin-top:14px}.focus #photo{max-height:none;width:100%}
.focus .layout{grid-template-columns:1fr}.focus figure{max-width:820px;margin:auto}
.focus .photo.narrow #photo:not(.single){max-width:448px}
#info{color:#00594d;font-weight:bold;font-size:14px}small{font-size:14px}.aux{background:transparent;padding:6px 10px;font-size:14px}
@media(max-width:780px){main{padding:12px}.layout{grid-template-columns:1fr;gap:9px}.panel{padding:12px}
.nav{gap:4px}.nav button{flex:1;min-width:24px}h1{font-size:21px}.photo{min-height:0}
#photo{max-height:62vh}.muted{margin-bottom:6px}header{padding-bottom:10px}}
body:has(#viewer[open]){overflow:hidden}
#viewer{width:100%;height:100%;height:100dvh;max-width:none;max-height:none;margin:0;padding:0;border:0;background:#10242d;color:white}
#viewer[open]{display:flex;flex-direction:column}
#viewer header{padding:10px 14px;border:0;background:#193843}
#viewer .tools{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
#viewer button{background:#244b57;border-color:#59818b;min-width:42px;padding:6px 11px}
#viewer button:hover{background:#346475}
#viewer #dismiss{background:#b7f3dd;color:#104335}
#scale{min-width:56px;text-align:center;font-variant-numeric:tabular-nums}
#stage{display:flex;flex:1;min-height:0;overflow:auto;overscroll-behavior:contain;cursor:grab}
#stage.drag{cursor:grabbing}
#detail{display:block;flex:none;margin:auto;user-select:none;-webkit-user-drag:none}
#viewer small{padding:8px 14px;color:#c2dce2;text-align:center}
@media(max-width:600px){#viewer header{gap:6px;padding:8px}#viewer button{padding:5px 8px}#viewer .tools{gap:4px}#viewer small{font-size:12px}}
</style></head><body><main>
<header><div><mark> E0 · @@NAME@@ </mark>　<strong>接触状态判读</strong></div><strong id="count"></strong></header>
<nav class="nav" aria-label="选择题号" id="nav"></nav>
<div class="spread"><h1 id="heading"></h1><button class="aux" id="zoom">放大画面</button></div>
<p class="muted">只判断指定销钉在最后一行的状态。多行画面从上到下按时间排列。独立作答，无法确认时可以选“看不清”。</p>
<div class="layout"><figure class="panel"><figcaption id="caption"></figcaption>
<div class="photo" id="canvas"><img alt="本题观测画面，点击放大" id="photo" role="button" tabindex="0" aria-haspopup="dialog"></div>
<div class="muted" style="margin-top:8px">点击任一小图放大，拖动查看细节</div></figure>
<section class="panel"><h2>最后一行支持哪种判断？</h2>
<p class="muted">“仍受约束”含部分拔出。“已脱离”指完全离开孔座。看不清夹持或脱离中的任一项，请选 4。</p>
<div id="choices" role="group" aria-label="状态选项"></div>
<div class="spread"><small aria-live="polite" id="info"></small><button class="aux" id="clear">取消本题选择</button></div>
<footer><button id="prev">上一题</button><button id="next" class="main">下一题</button></footer>
</section></div>
<footer><span class="muted">浅绿表示已答。答卷仅在本页中暂存，关闭或刷新前请导出。未答题将留空。</span>
<button id="export" class="main">导出答卷 CSV</button></footer><p class="muted" id="note" role="status"></p>
<noscript>请在支持 JavaScript 的浏览器中打开本地 HTML 文件。</noscript>
</main>
<dialog id="viewer" aria-labelledby="viewerTitle">
<header><strong id="viewerTitle"></strong>
<div class="tools">
<button id="smaller" aria-label="缩小">−</button><output id="scale"></output><button id="bigger" aria-label="放大">＋</button>
<button id="fit">看全图</button><button id="dismiss" autofocus>关闭</button>
</div></header>
<div id="stage" tabindex="0" aria-label="放大画面，可滚动查看"><img id="detail" draggable="false" alt="本题放大画面"></div>
<small id="viewerHint"></small>
</dialog>
<script>
const rows=@@ITEMS@@;
const $=id=>document.getElementById(id);
const choices=['未夹住，仍受约束','已夹住，仍受约束','已夹住，已经脱离','未夹住，已经脱离','看不清，证据不足'];
const answers=rows.map(()=>'');let pos=0,dirty=false;
function jump(i){pos=i;document.body.classList.remove('focus');$('zoom').textContent='放大画面';render()}
function set(v){answers[pos]=v;dirty=true;$('note').textContent='';render()}
rows.forEach((r,i)=>{let b=document.createElement('button');b.onclick=()=>jump(i);$('nav').append(b)});
choices.forEach((label,i)=>{let b=document.createElement('button'),n=document.createElement('span');n.textContent=i;b.append(n,label);b.onclick=()=>set(String(i));$('choices').append(b)});
function render(){
 const r=rows[pos],done=answers.filter(a=>a!=='').length;
 $('heading').textContent='第 '+(pos+1)+' 题　目标 · '+r.direction+'销钉';
 $('count').textContent='已答 '+done+' / '+rows.length;
 $('photo').src='data:image/png;base64,'+r.image;
 $('info').textContent=answers[pos]===''?'本题未答':'已选 '+answers[pos];
 $('prev').disabled=pos===0;$('clear').disabled=answers[pos]==='';
 $('next').textContent=pos<rows.length-1?'下一题':done===rows.length?'导出答卷':'回到未答';
 [...$('nav').children].forEach((b,i)=>{b.textContent=i+1;b.className=answers[i]===''?'':'done';b.setAttribute('aria-current',i===pos?'step':'false');b.setAttribute('aria-label','第 '+(i+1)+' 题'+(answers[i]===''?' 未答':' 已答'))});
 [...$('choices').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(answers[pos]===String(i))));
}
$('photo').onload=()=>{let w=$('photo').naturalWidth,h=$('photo').naturalHeight;
 $('photo').classList.toggle('single',h===224);
 $('canvas').classList.toggle('narrow',w===224); $('caption').textContent=w===672?'左相机 · 腕部相机 · 右相机　｜　底行是当前时刻':h===224?'腕部相机 · 当前时刻':'腕部相机 · 底行是当前时刻'};
$('prev').onclick=()=>jump(Math.max(0,pos-1));$('clear').onclick=()=>set('');
$('next').onclick=()=>{if(pos<rows.length-1)jump(pos+1);else if(answers.includes(''))jump(answers.indexOf(''));else download()};
$('zoom').onclick=()=>{$('zoom').textContent=document.body.classList.toggle('focus')?'恢复大小':'放大画面'};
const photo=$('photo'),viewer=$('viewer'),stage=$('stage'),detail=$('detail');
let scale=1,drag=null;
function fitScale(){
 return Math.min(stage.clientWidth/photo.naturalWidth,stage.clientHeight/photo.naturalHeight);
}
function resizeDetail(requested,x=stage.clientWidth/2,y=stage.clientHeight/2,focus=null){
 const min=fitScale(),max=Math.max(8,min*2);
 const u=focus?.u??(stage.scrollLeft+x-Math.max(0,(stage.clientWidth-detail.width)/2))/detail.width;
 const v=focus?.v??(stage.scrollTop+y-Math.max(0,(stage.clientHeight-detail.height)/2))/detail.height;
 scale=Math.max(min,Math.min(max,requested));
 detail.width=Math.round(photo.naturalWidth*scale);
 detail.height=Math.round(photo.naturalHeight*scale);
 stage.scrollLeft=u*detail.width-x;stage.scrollTop=v*detail.height-y;
 $('scale').textContent=Math.round(scale*100)+'%';
 $('smaller').disabled=scale<=min;$('bigger').disabled=scale>=max;
}
function inspect(event){
 if(!photo.complete||!photo.naturalWidth||viewer.open)return;
 const box=photo.getBoundingClientRect(),cols=photo.naturalWidth/224,rows=photo.naturalHeight/224;
 const cell=(frac,count)=>count===1?frac:(Math.max(0,Math.min(count-1,Math.floor(frac*count)))+.5)/count;
 const u=event.detail?cell((event.clientX-box.left)/box.width,cols):.5;
 const v=event.detail?cell((event.clientY-box.top)/box.height,rows):1-.5/rows;
 $('viewerTitle').textContent=$('heading').textContent;
 $('viewerHint').textContent=$('caption').textContent+'　·　拖动或滑动查看，用滚轮或加减按钮缩放';
 detail.src=photo.src;viewer.showModal();
 const side=Math.max(Math.min(stage.clientWidth,stage.clientHeight),1.5*box.width/cols);
 resizeDetail(side/224,stage.clientWidth/2,stage.clientHeight/2,{u,v});
}
photo.onclick=inspect;
photo.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();inspect(e)}};
$('dismiss').onclick=()=>viewer.close();
$('fit').onclick=()=>resizeDetail(fitScale());
$('bigger').onclick=()=>resizeDetail(scale*1.35);
$('smaller').onclick=()=>resizeDetail(scale/1.35);
stage.onwheel=e=>{
 if(!e.deltaY||e.ctrlKey)return;
 e.preventDefault();const r=stage.getBoundingClientRect();
 resizeDetail(scale*(e.deltaY<0?1.18:1/1.18),e.clientX-r.left,e.clientY-r.top);
};
stage.onpointerdown=e=>{
 if(e.pointerType!=='mouse'||e.button!==0)return;
 drag={x:stage.scrollLeft+e.clientX,y:stage.scrollTop+e.clientY};
 stage.setPointerCapture(e.pointerId);stage.classList.add('drag');
};
stage.onpointermove=e=>{if(drag){stage.scrollLeft=drag.x-e.clientX;stage.scrollTop=drag.y-e.clientY}};
stage.onlostpointercapture=viewer.onclose=()=>{drag=null;stage.classList.remove('drag')};
window.addEventListener('resize',()=>{if(viewer.open)resizeDetail(scale)});
function download(){
 const missing=answers.filter(a=>a==='').length;
 if(missing&&!confirm('还有 '+missing+' 题未答。仍要导出空缺答卷吗？'))return;
 const lines=['item,target,evidence',...rows.map((r,i)=>[r.item,r.target,answers[i]].join(','))];
 const url=URL.createObjectURL(new Blob(['\ufeff'+lines.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download='E0-@@NAME@@.csv';document.body.append(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(url),30000);dirty=false;$('note').textContent='请确认下载目录中已保存 E0-@@NAME@@.csv，然后只交回答卷文件。';
}
$('export').onclick=download;
window.addEventListener('beforeunload',ev=>{if(dirty){ev.preventDefault();ev.returnValue=''}});
render();
</script></body></html>'''


if __name__ == "__main__":
    main()
