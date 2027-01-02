(()=>{
const shadow=document.getElementById('phi-component').attachShadow({mode:'open'});
shadow.append(document.getElementById('phi-template').content.cloneNode(true));

const data=[{"m":1,"x":10.6567,"y":17.8169},{"m":11,"x":83.4003,"y":10.5743},{"m":21,"x":147.8038,"y":9.8236},{"m":31,"x":261.3208,"y":8.0634},{"m":41,"x":384.5679,"y":7.4219},{"m":51,"x":478.6248,"y":7.0197},{"m":61,"x":575.9251,"y":6.6048},{"m":71,"x":691.2955,"y":6.4474},{"m":81,"x":832.1492,"y":6.5716},{"m":91,"x":999.8764,"y":6.7127},{"m":101,"x":1164.3603,"y":6.8074},{"m":111,"x":1346.4509,"y":6.7818},{"m":121,"x":1605.9183,"y":6.9423},{"m":131,"x":1866.7758,"y":7.2089},{"m":141,"x":2113.7332,"y":7.3946},{"m":151,"x":2387.1008,"y":7.4302},{"m":161,"x":2746.1852,"y":7.7415},{"m":171,"x":3246.5868,"y":8.1205},{"m":181,"x":3694.6315,"y":8.5157},{"m":191,"x":4398.9004,"y":9.0548},{"m":201,"x":4920.6153,"y":9.5576},{"m":211,"x":5499.7838,"y":10.0324},{"m":221,"x":6288.3796,"y":10.6497},{"m":231,"x":7063.5386,"y":11.3085},{"m":241,"x":7854.4511,"y":11.933},{"m":251,"x":8555.4766,"y":12.4635},{"m":261,"x":9262.5255,"y":12.8587},{"m":271,"x":10065.0213,"y":13.2346},{"m":281,"x":10746.5868,"y":13.5645},{"m":291,"x":11048.681,"y":13.5445},{"m":301,"x":11186.7548,"y":13.3003},{"m":311,"x":11044.511,"y":12.9369},{"m":321,"x":10876.7838,"y":12.6021},{"m":331,"x":10636.7764,"y":12.2861},{"m":341,"x":10435.2258,"y":11.8445},{"m":351,"x":10129.4248,"y":11.378},{"m":361,"x":9762.4637,"y":10.8752},{"m":371,"x":9351.4858,"y":10.372},{"m":381,"x":9044.2948,"y":9.9259},{"m":391,"x":8816.7974,"y":9.5521},{"m":401,"x":8576.3267,"y":9.2098},{"m":411,"x":8328.4426,"y":8.8864},{"m":421,"x":8076.3885,"y":8.5697},{"m":431,"x":7782.6342,"y":8.2657},{"m":441,"x":7615.8337,"y":8.0413},{"m":451,"x":7404.0897,"y":7.8148},{"m":461,"x":7204.8557,"y":7.573},{"m":471,"x":7003.7684,"y":7.3742},{"m":481,"x":6855.5013,"y":7.1965},{"m":491,"x":6701.6742,"y":7.0287},{"m":501,"x":6509.3902,"y":6.8254},{"m":511,"x":6406.0666,"y":6.6656},{"m":521,"x":6277.7229,"y":6.5315},{"m":531,"x":6143.8191,"y":6.4046},{"m":541,"x":6055.7855,"y":6.2984},{"m":551,"x":5983.9686,"y":6.2047},{"m":561,"x":5885.7416,"y":6.1113},{"m":571,"x":5802.3414,"y":6.029},{"m":581,"x":5734.6945,"y":5.9426},{"m":591,"x":5672.6076,"y":5.863},{"m":601,"x":5572.064,"y":5.7627},{"m":611,"x":5507.6605,"y":5.6749},{"m":621,"x":5460.4003,"y":5.6092},{"m":631,"x":5408.0435,"y":5.5487},{"m":641,"x":5339.4699,"y":5.4626},{"m":651,"x":5240.3163,"y":5.3951},{"m":661,"x":5191.2028,"y":5.3419},{"m":671,"x":5126.7993,"y":5.272},{"m":681,"x":5050.8124,"y":5.1946},{"m":691,"x":5008.6489,"y":5.1724},{"m":701,"x":4966.4855,"y":5.1213},{"m":711,"x":4926.6386,"y":5.076},{"m":721,"x":4883.0852,"y":5.0376},{"m":731,"x":4846.0184,"y":4.9871},{"m":741,"x":4797.3683,"y":4.9456},{"m":751,"x":4770.0315,"y":4.9082},{"m":761,"x":4739.9147,"y":4.8768},{"m":771,"x":4706.0913,"y":4.8391},{"m":781,"x":4677.3646,"y":4.8073},{"m":791,"x":4636.1277,"y":4.7703},{"m":801,"x":4607.8643,"y":4.7488},{"m":811,"x":4559.2142,"y":4.7077},{"m":821,"x":4526.7807,"y":4.6772},{"m":831,"x":4494.3473,"y":4.6496},{"m":841,"x":4474.8873,"y":4.6243},{"m":851,"x":4453.1105,"y":4.6057},{"m":861,"x":4428.5538,"y":4.5846},{"m":871,"x":4389.6337,"y":4.54},{"m":881,"x":4371.1003,"y":4.5178},{"m":891,"x":4343.7635,"y":4.4836},{"m":901,"x":4322.4501,"y":4.4698},{"m":911,"x":4296.5034,"y":4.4352},{"m":921,"x":4274.7266,"y":4.4034},{"m":931,"x":4257.5832,"y":4.3823},{"m":941,"x":4235.3432,"y":4.3667},{"m":951,"x":4208.4697,"y":4.3408},{"m":961,"x":4178.353,"y":4.3207},{"m":971,"x":4173.2563,"y":4.3048},{"m":981,"x":4165.843,"y":4.2903},{"m":991,"x":4156.1129,"y":4.2751},{"m":1001,"x":4126.9228,"y":4.2585},{"m":1011,"x":4093.0994,"y":4.2308},{"m":1021,"x":4079.1994,"y":4.2108},{"m":1031,"x":4070.8593,"y":4.1945},{"m":1041,"x":4042.1326,"y":4.1641},{"m":1051,"x":4036.1092,"y":4.145},{"m":1061,"x":4024.5259,"y":4.1333},{"m":1071,"x":4015.7225,"y":4.1157},{"m":1081,"x":3993.9458,"y":4.097},{"m":1091,"x":3976.8024,"y":4.0707},{"m":1101,"x":3960.1223,"y":4.0596},{"m":1111,"x":3942.0523,"y":4.0482},{"m":1121,"x":3925.3722,"y":4.0306},{"m":1131,"x":3899.8888,"y":4.0088},{"m":1141,"x":3884.5987,"y":3.995},{"m":1151,"x":3872.0887,"y":3.978},{"m":1161,"x":3847.532,"y":3.9559},{"m":1171,"x":3839.1919,"y":3.9421},{"m":1181,"x":3812.3185,"y":3.9071},{"m":1191,"x":3802.5885,"y":3.9006}],N=300,topY=214,bt=532,lower=702;
const blue='#185d99',orange='#be5713',ink='#182431';
const flat=x=>[x].flat(8).join('\n');
const path=(d,c=axis,sw=3,dash='',ext='')=>'<path d="'+d+'" stroke="'+c+'" stroke-width="'+sw+'" stroke-linecap="round" stroke-linejoin="round" fill="none" '+(dash?'stroke-dasharray="'+dash+'" ':'')+ext+'/>';
const circ=(x,y,r,c,sw=3,brd='white')=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="'+brd+'" stroke-width="'+sw+'"/>';
const axis='#405464';
function X(m){return 116+838*Math.sqrt(m/1200)}
function C(u){return 116+838*(u+300)/12600}
function Y(r){return 318*(20-r)/19}
function value(m){
 const j=Math.max(0,Math.min(118,Math.floor((m-1)/10))),u=(X(m)-X(data[j].m))/(X(data[j+1].m)-X(data[j].m));
 const interp=k=>data[j][k]*(1-u)+data[j+1][k]*u;
 return {m,x:interp('x'),y:interp('y')}
}
function marker(m,comparison=false){
 const item=value(m),x=X(m),yc=Y(item.y),xx=C(item.x),c=m<N?blue:orange;
 const ring=(ax,ay)=>[circ(ax,ay,18,'white',7),circ(ax,ay,18,'white',4,comparison?c:ink),circ(ax,ay,10,c,0)];
 return flat([path('M'+x+' '+(topY+yc)+'V'+bt,c,3.2,'6 9'),ring(x,topY+yc),ring(xx,lower+yc),
 !comparison?['<g transform="translate('+x+' '+bt+')">',circ(0,0,21,c,5),path('M-4 -7l-7 7 7 7M4 -7l7 7 -7 7','white',3.4),'</g>']:'']);
}
const $=id=>shadow.getElementById(id),root=shadow.querySelector('.phiRoot'),L=(e,z)=>zh?z:e,chart=$('chart'),params=new URLSearchParams(location.search),presets=[...shadow.querySelectorAll('[data-tpp]')];
const limit=x=>Math.max(1,Math.min(1191,x)),positions=data.map(d=>[C(d.x),lower+Y(d.y)]);
let zh=!(params.get('lang')||'zh').toLowerCase().startsWith('en'),m=+params.get('tpp')>0?limit(N/Number(params.get('tpp'))):11,frame=0,compare=false,drag=null,dir=1;
const precision=x=>String(+x.toPrecision(4));
const atPoint=m=>Math.abs((m-1)/10-Math.round((m-1)/10))<0.00001;
const ratio=m=>Number.isInteger(N/m)&&m<N?'1/'+Math.round(N/m):precision(m/N);
const samples=[...data.map(v=>v.m),3,7.5,15,30,75,150,300,600].sort((a,b)=>a-b);
function stop(){cancelAnimationFrame(frame);frame=0;$('play').setAttribute('aria-pressed','false');$('play').textContent=L('Play','播放')}
function load(){
 stop();root.lang=zh?'zh-CN':'en';
 $('lang').textContent=L('中文','English');$('lang').lang=zh?'en':'zh-CN';chart.querySelector('svg')?.remove();chart.prepend($(zh?'zh':'en').content.cloneNode(true));
 $('slider').setAttribute('aria-label',L('Double descent · feature count','双下降 · 随机特征数'));$('phiControl').setAttribute('aria-label',L('φ curve · feature count','φ 曲线 · 随机特征数'));
 $('choices').setAttribute('aria-label',L('LLM ratio analogy','LLM 比例类比'));
 $('toData').title=L('Move toward more data per parameter','向每个参数对应更多数据的方向播放');$('toWidth').title=L('Move toward a larger model','向模型占比增大的方向播放');
 for(const id of ['toData','toWidth'])$(id).setAttribute('aria-label',$(id).title);
 draw()
}
function draw(){
 const vals=(compare?[201,711]:[m]).map(value),elm=vals[0],col=m<N?blue:orange;
 root.style.setProperty('--accent',compare?'#62397c':col);
 let gfx=compare?path('M'+C(vals[0].x)+' '+(lower+Y(vals[0].y))+'L'+C(vals[1].x)+' '+(lower+Y(vals[1].y)),'#79598e',3,'6 7'):'';
 $('markers').innerHTML=gfx+vals.map(a=>marker(a.m,compare)).join('');
 const names=[compare||atPoint(m)?L('Features','特征数'):L('Feature interval','特征数区间'),L('Squared norm','范数平方'),L('Test risk','测试风险')];
 $('values').innerHTML=names.map((k,index)=>'<div><small>'+k+'</small>'+vals.map((a)=>'<b class="'+(a.m<N?'blue':'orange')+'">'+[atPoint(a.m)?precision(a.m):(1+Math.floor((a.m-1)/10)*10)+'–'+(11+Math.floor((a.m-1)/10)*10),'≈ '+Math.round(a.x).toLocaleString('en-US'),'≈ '+a.y.toFixed(2)][index]+'</b>').join('')+'</div>').join('');
 const t=N/m,near=atPoint(m),label=near?L('Data','实验'):L('Interpolated','插值');
 const ratioSign=ratio(m).includes('/')||Math.abs(Number(ratio(m))-m/N)<1e-7?' = ':' ≈ ';
 $('readout').innerHTML=compare?'<span>'+L('Two branches at nearly the same norm','范数接近，测试风险不同')+'</span>':'<span><i>m/n</i>'+ratioSign+ratio(m)+'</span><span>'+label+'</span><b>'+L('TPP analogy','类比 TPP')+(Math.abs(+precision(t)-t)<1e-8?' = ':' ≈ ')+precision(t)+'</b>';
 $('compare').setAttribute('aria-pressed',String(compare));$('compare').textContent=compare?L('Back to one model','返回单点'):L('Compare similar norms','对比相近范数');
 $('controls').hidden=compare;
 for(const b of presets)b.setAttribute('aria-pressed',String(!compare&&Math.abs(t-Number(b.dataset.tpp))<.0001));
 for(const b of [$('slider'),$('phiControl')]){
 b.setAttribute('aria-valuenow',String(m));b.setAttribute('aria-valuetext',compare?L('Comparing models with 201 and 711 features','对比 201 和 711 个特征的模型'):L((near?precision(m)+' features':'Interpolated')+', squared norm '+Math.round(elm.x)+', test risk '+elm.y.toFixed(2),(near?precision(m)+' 个特征':'插值')+'，范数平方 '+Math.round(elm.x)+'，测试风险 '+elm.y.toFixed(2)))}
}
function set(k){m=limit(k);compare=false;draw()}
function pick(e,which,snap=true){
 const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(chart.querySelector('svg').getScreenCTM().inverse());
 if(which==='slider'){
 let q=limit(1200*(Math.max(0,(p.x-116)/838)**2));
 if(snap){
 const near=samples.reduce((a,b)=>Math.abs(X(b)-p.x)<Math.abs(X(a)-p.x)?b:a);
 if(Math.abs(X(near)-p.x)<6)q=near;
 }
 set(q)
 }else{
 let best=Infinity,a=m;
 for(let j=0;j<positions.length-1;j++){
 const [x,y]=positions[j],dx=positions[j+1][0]-x,dy=positions[j+1][1]-y;
 const u=Math.min(1,Math.max(0,((p.x-x)*dx+(p.y-y)*dy)/(dx*dx+dy*dy)));
 const err=Math.hypot(x+u*dx-p.x,y+u*dy-p.y);
 if(err<best){
 const x0=X(data[j].m),x1=X(data[j+1].m),px=x0+(x1-x0)*u;
 best=err;a=1200*((px-116)/838)**2;
 if(snap&&Math.min(u,1-u)*Math.hypot(dx,dy)<6)a=data[j+Math.round(u)].m
 }}
 set(a)
 }
}
for(const handle of [$('slider'),$('phiControl')]){
 handle.addEventListener('pointerdown',e=>{if(e.button!==0||!e.isPrimary)return;e.preventDefault();stop();drag=e.pointerId;handle.setPointerCapture(drag);handle.focus({preventScroll:true});pick(e,handle.id)});
 handle.addEventListener('pointermove',e=>{if(e.pointerId===drag)pick(e,handle.id,false);else if(!frame&&!compare&&e.pointerType==='mouse'&&e.buttons===0){const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(chart.querySelector('svg').getScreenCTM().inverse()); const first=handle.id==='slider';const r=data.map(d=>Math.hypot((first?X(d.m):C(d.x))-p.x,(first?topY:lower)+Y(d.y)-p.y));const j=r.indexOf(Math.min(...r));if(r[j]<14)set(data[j].m)}});
 handle.addEventListener('pointerup',e=>{if(e.pointerId!==drag)return;pick(e,handle.id);drag=null;dir=m>600?-1:1});
 for(const type of ['lostpointercapture','pointercancel'])handle.addEventListener(type,e=>{if(e.pointerId===drag)drag=null});
 handle.addEventListener('keydown',e=>{if(!['ArrowRight','ArrowUp','ArrowLeft','ArrowDown','Home','End',' '].includes(e.key))return;e.preventDefault();if(e.key===' '){$('play').click();return}
 stop();const forward=e.key==='ArrowRight'||e.key==='ArrowUp';set(e.key==='Home'?1:e.key==='End'?1191:forward?(samples.find(q=>q>m+.00001)??1191):([...samples].reverse().find(q=>q<m-.00001)??1))})
}
function play(direction){
 stop();compare=false;dir=direction;
 const end=dir===1?1191:1;
 if(Math.abs(m-end)<.1)m=dir===1?1:1191;
 const startx=X(m),endx=X(end),start=performance.now(),duration=Math.max(1400,11000*Math.abs(endx-startx)/(X(1191)-X(1)));
 $('play').setAttribute('aria-pressed','true');$('play').textContent=L('Pause','暂停');
 function tick(time){const u=Math.max(0,Math.min(1,(time-start)/duration));const x=startx+u*(endx-startx);set(u===1?end:1200*((x-116)/838)**2);
 if(u>=1){stop();dir=-dir}else frame=requestAnimationFrame(tick)}
 frame=requestAnimationFrame(tick)
}
$('theory').onchange=()=>chart.classList.toggle('theory',$('theory').checked);
$('compare').onclick=()=>{stop();compare=!compare;draw()};
$('play').onclick=()=>{if(frame)stop();else play(dir)};
$('lang').onclick=()=>{zh=!zh;load()};
$('toData').onclick=()=>{if(frame&&dir<0)stop();else{if(m<=1.1)m=1191;play(-1)}};
$('toWidth').onclick=()=>{if(frame&&dir>0)stop();else{if(m>=1190)m=1;play(1)}};
for(const b of presets)b.onclick=()=>{stop();dir=1;set(N/Number(b.dataset.tpp))};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
function updateLang(){zh=document.documentElement.lang.startsWith('zh');load()}
new MutationObserver(updateLang).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
updateLang();

})();
(()=>{
const root=document.documentElement, dialog=document.getElementById("enlarged"), trigger=document.getElementById("zoom"), img=trigger.querySelector('img');
function localize(){
 const zh=root.lang.startsWith('zh');
 trigger.title=zh?'放大查看函数空间图':'Enlarge the function space diagram';
 trigger.setAttribute('aria-label',trigger.title);
 img.alt=zh?'从 RKHS 到 Sobolev 空间的统计效率与计算效率':'Statistical and computational efficiency from RKHS to Sobolev spaces';
 dialog.querySelector('button').setAttribute('aria-label',zh?'关闭':'Close');
 dialog.querySelector('img').alt=img.alt;

}
localize();
trigger.onclick=()=>{dialog.querySelector('img').src=img.src;dialog.showModal()};
dialog.onclick=e=>{if(e.target===dialog)dialog.close()};
new MutationObserver(()=>{
 localize();
 const prev=document.querySelector('[data-lang="'+(root.lang==='zh'?'en':'zh')+'"]');
 const next=document.querySelector('[data-lang="'+root.lang+'"]');
 if(!prev||!next)return;
 const source=prev.querySelector('input'),target=next.querySelector('input');
 if(!source||!target)return;
 source.dispatchEvent(new Event('input'));
 target.value=source.value;target.dispatchEvent(new Event('input'));
}).observe(root,{attributes:true,attributeFilter:['lang']});
})();
