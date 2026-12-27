'use strict';
const $=id=>document.getElementById(id), dialog=document.querySelector('dialog');
const statusLine=text=>$('message').textContent=text;
async function main(){
 const data=await (await fetch('/info')).json();
 const labels={left_camera:'左侧',hand_camera:'腕部',right_camera:'右侧'};
 $('identity').textContent=(data.synthetic?'模拟演练':'台架复看')+'　/　'+data.episode;
 const pairs=[], now=[0,0], shown=[-1,-1];
 let busy=false, saved=false;
 function buttons(){
   $('add').disabled=busy||shown.some((v,i)=>v!==now[i]);
   $('back').disabled=busy||!pairs.length;
   $('save').disabled=busy||pairs.length<2||saved;
 }
 data.times.forEach((times,side)=>{
   const tile=$('screen').content.cloneNode(true), pick=s=>tile.querySelector(s);
   const img=pick('img'), bar=pick('[type=range]'), input=pick('[type=number]'), note=pick('output');
   const label=side?'固定手机':labels[data.camera]+'相机';
   pick('h2').textContent=label+'　·　'+times.length+' 帧';
   bar.max=input.max=times.length-1;
   let timer, request=0;
   function show(index,delay=0){
     const i=Math.min(times.length-1,Math.max(0,Math.round(Number(index)||0)));
     now[side]=i; bar.value=input.value=i; shown[side]=-1;buttons();
     const id=++request;
     clearTimeout(timer);note.textContent='正在取帧…';
     timer=setTimeout(()=>{
       const im=new Image();
       im.onload=()=>{
         if(id!==request)return;
         img.src=im.src;img.alt=label+'第 '+i+' 帧';shown[side]=i;
         note.textContent=(side?'原片时间 ':'相对首帧 ')+(times[i]-(side?0:times[0])).toFixed(4)+' 秒';buttons();
       };
       im.onerror=()=>{if(id===request)note.textContent='该帧读取失败，请换帧或检查原片';};
       im.src='/frame?key='+data.key+'&side='+side+'&index='+i;
     },delay);
   }
   bar.oninput=()=>show(bar.value,100); input.onchange=()=>show(input.value);
   pick('.prev').onclick=()=>show(now[side]-1);pick('.next').onclick=()=>show(now[side]+1);
   pick('.picture').onclick=()=>{if(shown[side]===now[side]){dialog.querySelector('img').src=img.src;dialog.showModal();}};
   $('pair').append(tile);show(0);
 });
 function render(){
   saved=false;buttons();statusLine('');
   $('pairs').replaceChildren(...pairs.map(([a,b])=>{
     const item=document.createElement('li');item.textContent='参考帧 '+a+'　↔　手机帧 '+b+'　·　原片 '+data.times[1][b].toFixed(4)+' 秒';return item;
   }));
 }
 $('add').onclick=()=>{
   if(pairs.length&&now.some((n,i)=>n<=pairs.at(-1)[i]))return statusLine('两边都要选比上一组更晚的画面。');
   pairs.push([...now]);render();
 };
 $('back').onclick=()=>{pairs.pop();render();};
 $('save').onclick=async()=>{
   busy=true; buttons();
   try{
     const res=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json','X-Session':data.key},body:JSON.stringify(pairs)});
     const reply=await res.json(); if(!res.ok)throw Error(reply.error||'请刷新并核对试次');
     saved=true;
     statusLine('已存入 '+reply.saved+' 。手机与相机首尾跨度相差 '+Math.abs(reply.elapsed_diff*1000).toFixed(1)+' 毫秒。'+(reply.residual.length?'中间各标记偏差（毫秒） '+reply.residual.map(t=>(t*1000).toFixed(1)).join('、'):'只有两点，中间误差未知。')+' 请复核事件是否对应。保存完可在终端按 Ctrl+C 结束。');
   }catch(e){statusLine('保存失败，'+e.message);}finally{busy=false;buttons();}
 };
}
main().catch(e=>statusLine('无法读入试次，'+e.message));
