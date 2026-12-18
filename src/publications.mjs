import {initSync,parse} from '@retorquere/bibtex-parser'
import fs from 'node:fs'
initSync({module:fs.readFileSync('node_modules/@retorquere/bibtex-parser/dist/bibtex_parser_bg.wasm')})
const data=parse(fs.readFileSync('content/publications.bib','utf8'))
if(data.errors?.length) throw Error(JSON.stringify(data.errors))
const escape=s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const clean=s=>escape(s?.replace(/[{}]/g,''))
const {labels,papers:assignments}=JSON.parse(fs.readFileSync('content/topics.json','utf8'))
const seen=new Set()
export const papers=data.entries.map(({key,fields:f,verbatim:v,input})=>{
 if(seen.has(key)||!v.title||!f.author?.length)throw Error('Check BibTeX entry '+key)
 seen.add(key)
 const names=f.author.map((a,i)=>{
 const n=escape([a.firstName,a.prefix,a.lastName,a.suffix].filter(Boolean).join(' ')||a.name)
 return (/^(Fanghui|Fang-Hui|F\.) Liu$/.test(n)?'<strong>'+n+'</strong>':n)+((v.equal||'').split(',').includes(String(i+1))?'*':'')
 }).join(', ')
 const pre=v.preprint==='true'||(v.eprint&&!v.journal&&!v.booktitle)
 const year=v.year||'—'
 const venue=clean(pre?'Preprint':v.journal||v.booktitle||v.publisher||'')+', '+escape(year)
 const links={Paper:v.paper||v.pdf||v.url,arXiv:v.arxiv||v.eprint,DOI:v.doi,Code:v.code,Project:v.project||v.website,Blog:v.blog,Slides:v.slides,Poster:v.poster,GIF:v.gif,Data:v.data,Video:v.video,Workshop:v.workshop}
 let resources=''
 for(let [label,url] of Object.entries(links)){
 if(!url)continue
 if(label==='arXiv'&&!url.startsWith('http'))url='https://arxiv.org/abs/'+url
 if(label==='DOI'&&!url.startsWith('http'))url='https://doi.org/'+url
 if(!/^(https?:|files\/|\/)/.test(url))continue
 resources+='<a href="'+escape(url)+'">'+label+'</a>'
 }
 const bib=input.split('\n').filter(l=>!/^\s*(topics?|selected|tldr|preprint|distinction|equal|gif|code|project|blog|slides|poster|workshop|paper)\s*=/i.test(l)).join('\n').replace(/,\s*}$/,'\n}')
 const topics=(v.topic||v.topics||assignments[key]||'').split(/[,;]+/).map(x=>x.trim()).filter(Boolean)
 return {key,year,pre,topics,selected:v.selected==='true',html:'<article data-topics="'+escape(JSON.stringify(topics))+'" id="'+escape(key)+'"><b>'+clean(v.title)+'</b><div>'+names+'</div><i>'+venue+'</i> '+(v.distinction?'<strong>'+escape(v.distinction)+'</strong>':'')+'<div class="resources">'+resources+'<button data-toggle="bib">BibTeX</button>'+(v.tldr?'<button data-toggle="note">TL;DR</button>':'')+'</div><pre class="bib" hidden>'+escape(bib)+'</pre><p class="note" hidden>'+escape(v.tldr)+'</p></article>'}
}).sort((a,b)=>Number(!!b.pre)-Number(!!a.pre)||Number(b.year)-Number(a.year))

const used=new Set(papers.flatMap(p=>p.topics))
export const topicTabs=[...new Set([...Object.keys(labels),...used])].filter(t=>used.has(t)).map(topic=>{
 const [en,zh]=Object.hasOwn(labels,topic)?labels[topic]:[topic,topic]
 return `<a href="#topic-${encodeURIComponent(topic)}" data-topic="${escape(topic)}"><span class="en">${escape(en)}</span><span class="zh">${escape(zh)}</span></a>`
}).join('')
