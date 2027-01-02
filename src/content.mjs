import fs from 'node:fs'
import {Marked} from 'marked'
import math from 'marked-katex-extension'
import {papers} from './publications.mjs'
const md=new Marked(math({throwOnError:false,nonStandard:true}))
const read=f=>fs.readFileSync('content/'+f,'utf8')
const file=f=>read(f+'.html')
const markdown=name=>md.parse(read(name+'.md'))
// Prefer Markdown for courses that have already been migrated.
const course=name=>localized(fs.existsSync('content/'+name+'.md') ? markdown(name) : file(name))
export const tr=(en,zh)=>'<span class="en">'+en+'</span><span class="zh">'+zh+'</span>'
const bi=(en,zh)=>'<div class="en">'+en+'</div><div class="zh">'+zh+'</div>'
const head=(en,zh,id='')=>'<h2 id="'+id+'">'+tr(en,zh)+'</h2>'
const scholar='<a class="scholar" href="https://scholar.google.com/citations?user=AKxBgssAAAAJ">Google Scholar</a>'
const mail = `<div style="line-height:1.45;margin:10px 0">
  <b>${tr('Email','邮箱')}</b> x@y<br>
  x = <span style="color:#99233b">fanghui.liu</span><br>
  y = <span style="color:#174e80">outlook.com</span>
  <small>${tr('(preferred)','（首选）')}</small><br>
  y = <span style="color:#174e80">sjtu.edu.cn/warwick.ac.uk</span>
</div>`
const news=JSON.parse(read('news.json')).map(([date,en,zh])=>'<div class="news"><time>'+date+'</time><div>'+tr(md.parseInline(en),md.parseInline(zh))+'</div></div>').join('')
const localized=(s)=>s.replace(/PhD Students|Undergraduate Students|Former Students and Mentees|Visiting Students|Shanghai Jiao Tong University \(SJTU\)|University of Warwick|Teaching assistant|Course page|course page|Lecture notes|Workshop organizer|Guest editor|Area Chair|Funding reviewers|Program Committee Member\/Conference Reviewers|Journal Reviewers|Optimisation methods|Discrete Mathematics and Its Applications 2|Mathematics of data|EPFL and KU Leuven/g,k=>tr(k,{'PhD Students':'博士生','Undergraduate Students':'本科生','Former Students and Mentees':'往届学生与指导经历','Visiting Students':'访问学生','Shanghai Jiao Tong University (SJTU)':'上海交通大学','University of Warwick':'华威大学','Teaching assistant':'助教','course page':'课程主页','Course page':'课程主页','Lecture notes':'讲义','Workshop organizer':'研讨会组织','Guest editor':'客座编辑','Area Chair':'领域主席','Funding reviewers':'基金评审','Program Committee Member/Conference Reviewers':'程序委员会及会议评审','Journal Reviewers':'期刊评审','Optimisation methods':'优化方法','Discrete Mathematics and Its Applications 2':'离散数学及其应用 2','Mathematics of data':'数据数学','EPFL and KU Leuven':'洛桑联邦理工学院与鲁汶大学'}[k]))

const posts=fs.readdirSync('content/blog').filter(n=>/^[\w-]+\.md$/.test(n)).sort().reverse().map(f=>{
const [title,...body]=read('blog/'+f).trim().split('\n')
return {slug:'post-'+f.slice(0,-3),title:title.replace(/^# /,''),body:md.parse(body.join('\n'))}
})
export const nav={index:['Home','首页'],research:['Research','研究'],publications:['Publications','论文'],talks:['Talks','学术报告'],teaching:['Teaching','教学'],flint:['FLINT Lab','FLINT 研究组'],blog:['Blog','博客']}
const jumps=(links)=>'<div class="pages">'+links.map(([id,e,z])=>'<a href="#'+id+'">'+tr(e,z)+'</a>').join('')+'</div>'
let prev=''
const records=papers.map(p=>{
const group=p.pre?'Preprints':p.year
const prefix=group!==prev?head(group,p.pre?'预印本':group,'year-'+group):''
prev=group
return prefix+p.html.replace('<article ','<article data-selected="'+p.selected+'" ')
}).join('')
// The first three ### sections are the columns. In each of them the first
// paragraph is the question. The optional text before #### is the caption.
function researchSections() {
  const sections = lang => read('research.' + lang + '.md').trim().split(/(?=^### )/m)
  const en = sections('en'), zh = sections('zh')
  if (en.length !== zh.length || en.length < 6) {
    throw new Error('Check the ### headings in research.en.md and research.zh.md')
  }

  const column = text => {
    const [body, works] = text.trim().split(/(?=^#### )/m)
    const [title, question, ...caption] = body.trim().split(/\r?\n\s*\r?\n/)
    if (!question || !works) throw new Error('Missing question or #### heading in ' + title)
    return {
      title: md.parseInline(title.replace(/^### +/, '')),
      question: md.parseInline(question.trim()),
      caption: md.parse(caption.join('\n\n')),
      works: md.parse(works)
    }
  }
  const clock = lang => '<div data-training-clock data-lang="' + lang + '">' +
    '<a href="https://yichenblue.github.io/power-laws/#training-clock-animation">' +
    (lang === 'zh' ? '查看交互图' : 'View the interactive figure') + '</a></div>'
  const plots = [
    ['foundations', '<button type="button" id="zoom" aria-haspopup="dialog">' +
      '<img src="function-spaces-vertical.svg" width="1000" height="1200" ' +
      'alt="Statistical and computational efficiency across function spaces"></button>'],
    ['scaling', fs.readFileSync('src/research-phi.html', 'utf8')],
    ['technical-science', bi(clock('en'), clock('zh'))]
  ]
  const columns = plots.map(([id, figure], i) => {
    const a = column(en[i]), b = column(zh[i])
    return '<section class="topic" id="' + id + '">' +
      '<h3>' + tr(a.title, b.title) + '</h3>' +
      '<p class="question">' + tr(a.question, b.question) + '</p>' +
      '<div class="picture">' + figure + bi(a.caption, b.caption) + '</div>' +
      '<div class="works">' + bi(a.works, b.works) + '</div></section>'
  })
  const remaining = en.slice(plots.length).map((section, i) => {
    const id = ['modeling', 'earlier', 'projects'][i] || 'topic-' + (i + plots.length)
    return '<section id="' + id + '" style="scroll-margin-top:20px">' +
      bi(md.parse(section), md.parse(zh[i + plots.length])) + '</section>'
  })
  return '<link rel="stylesheet" href="research-columns.css">' +
    '<div class="topics">' + columns.join('') + '</div>' +
    '<dialog id="enlarged"><form method="dialog"><button aria-label="Close">×</button></form><img alt=""></dialog>' +
    remaining.join('') +
    '<script defer src="research-figures.js"></script><script defer src="training-clock.js"></script>'
}
export const pages={
index:`<div class="grid"><aside class="profile"><img src="images/me.jpg" alt="Fanghui Liu"><div><div class="role">${tr('Associate Professor','长聘教轨副教授')}</div>${tr('Institute of Natural Sciences<br>School of Mathematical Sciences<br>Shanghai Jiao Tong University','上海交通大学<br>自然科学研究院<br>数学科学学院')}<div class="links">${mail}${scholar}<a href="flint.html">FLINT Lab</a></div></div></aside><div class="bodycopy">${md.parse(read('home.en.md')).replaceAll('<h2>','<h2 class="en">').replaceAll('<p>','<p class="en">')}${md.parse(read('home.zh.md')).replaceAll('<h2>','<h2 class="zh">').replaceAll('<p>','<p class="zh">')}</div></div>
<section class="wide">${head('Recent News','近期动态','news')}${news}</section>
<details open id="genealogy"><summary style="font-size:23px;font-weight:600;color:#202936;margin-bottom:12px">${tr('Academic Genealogy <small style="color:#888;font-weight:400">(Easter Egg)</small>',
   '学术谱系 <small style="color:#888;font-weight:400">（彩蛋）</small>')}</summary>${file('genealogy')}</details>
<div id="visitors">${head('Visitors','访客','visitor-heading')}<div class="map"><script id="mapmyvisitors" async src="${read('visitor.txt')}"></script></div></div>`,
research:head('Research','研究','overview')
  +jumps([['foundations','Function spaces','函数空间理论'],['scaling','Scaling of generalization','尺度泛化理论'],['technical-science','LLM pre-training','大模型预训练'],['earlier','Earlier work','此前的研究'],['projects','Projects & Funding','科研项目与资助'],['honors','Honors & Awards','荣誉与奖励']])
  +researchSections()
  +head('Honors & Awards','荣誉与奖励','honors')+markdown('awards'),
talks:head('Talks','学术报告','talks')
  +jumps([['slides','Talk slides','报告幻灯片'],['tutorials','Tutorials','专题教程'],['service','Academic Service','学术服务']])
  +'<div id="slides">'+markdown('talks')+'</div>'
  +head('Tutorials','专题教程','tutorials')+markdown('tutorials')
  +head('Academic Service','学术服务','service')+localized(markdown('services')),
publications:head('Publications','论文')+'<div class="pages"><a href="#selected" id="selected">'+tr('Selected','代表论文')+'</a><a href="#full" id="full">'+tr('By year','按年份')+'</a>'+scholar+'</div><small>'+tr('* Equal contribution','* 同等贡献')+'</small>'+records,
teaching:head('Teaching','教学')+jumps([['sjtu','SJTU','上海交通大学'],['warwick','Warwick','华威大学'],['epfl','EPFL','洛桑联邦理工学院']])+head('Shanghai Jiao Tong University','上海交通大学','sjtu')+bi(md.parse(read('sjtu.en.md')),md.parse(read('sjtu.zh.md')))+head('University of Warwick','华威大学','warwick')+course('warwick')+head('EPFL · Teaching Assistant','洛桑联邦理工学院 · 助教','epfl')+course('epfl'),
flint:head('FLINT Lab','FLINT 研究组')+jumps([['people','People','成员'],['positions','Positions','招生信息']])+'<div class="lab">'+head('People','成员与指导经历','people')+'<div class="people">'+bi(markdown('people.en'),markdown('people.zh'))+'</div>'+head('Positions','招生信息','positions')+bi(md.parse(read('positions.en.md')),markdown('positions.zh'))+'</div>',
blog:head('Blog','博客')+(posts.length?posts.map(p=>'<p><a href="'+p.slug+'.html">'+p.title+'</a></p>').join(''):tr('No posts yet.','暂无文章。')),

workshop:file('workshop'),FAIS:head('Warwick Foundation of AI Seminar','华威大学人工智能基础研讨会')+file('FAIS'),StatsMLlib:head('StatsMLlib','StatsMLlib')+file('StatsMLlib')}
for(const p of posts)pages[p.slug]='<div class="article"><h2>'+p.title+'</h2>'+p.body+'</div>'
