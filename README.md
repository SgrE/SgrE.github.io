# 刘方辉个人主页 · B2

此包是独立的 Astro 静态站点。上传的原站内容已迁移。保留 www.lfhsgre.org 和原来常用的 .html 路径。不要把此源码直接覆盖到当前线上目录。

## 第一次使用

1. 把旧站整个 files 文件夹复制到 public/files，检查 public/files/CS147/lecture-1.pdf 这一级路径，避免多套一层 files。files-needed.txt 列出了站内引用的 45 个相对路径。旧站可能还有来自外部的下载链接，故请保留完整目录。
2. 使用 Node.js 24，在本目录依次运行 npm ci 和 npm run build。生成的 dist/ 是静态网站。npm run preview 可在本机查看。平时修改内容后重新构建即可。
3. 如使用 GitHub Pages，把本目录内的文件（含 .github）放在仓库根目录，Pages 选择 GitHub Actions，主分支为 main。先放回附件再推送。已附自动构建工作流，尚未连接你的仓库。保留原域名设置。普通静态主机只上传 dist/ 内的文件，并保留服务器 files/。
4. 单独下载的 Static 包是本次构建结果，使用它只需把 files/ 放在 index.html 同级，无需安装 Node。Preview.html 仅用于本地比较，访客统计停用，附件引用现有域名。

## 日常维护

- content/news.json 按从新到旧排列，每行由时间、英文内容、中文内容组成，链接用 Markdown。复制一行并留意逗号。
- content/home.en.md 和 home.zh.md 维护个人介绍、研究方向、招生摘要。详细招生见 positions-zh.html 和 positions.en.md，更新时同步修改摘要。
- content/publications.bib 是唯一论文库，直接粘贴 BibTeX。author 用 and 分隔，支持 Liu, Fanghui 和 Fanghui Liu。selected = {true} 进入代表作，preprint = {true} 进入预印本。使用 pdf、paper、code、project、slides、poster、blog、arxiv、doi、tldr 字段。equal = {1,2} 标记共同一作，distinction = {Oral} 标记荣誉。更改论文 key 时同步更新 news.json 的锚点。迁移自原主页的条目不是出版商的完整元数据，引用前可补卷页和 DOI。
- content/research.en.md、research.zh.md 和 talks.html 对应研究与报告。content/sjtu.en.md、sjtu.zh.md、warwick.html、epfl.html、tutorials.html 对应教学。
- content/flint.html、flint-cn.html 和 people.html 对应研究组介绍与成员。成员及部分历史记录沿用原文。其余同名 HTML 为存档内容片段。
- 在 content/blog 复制 example.md.sample，改名如 2026-12-17-scaling-laws.md。首行写 # 标题，正文写 Markdown，支持 $...$ 和独占一行的双美元公式。文件名用日期、英文、数字、短横线。示例本身不发布。单篇文章以撰写语言显示。
- src/style.css 控制外观，src/pages/[...page].astro 控制通用导航、页脚、语言和论文切换。content/visitor.txt 保留原 MapMyVisitors 脚本地址，正式版需联网。图片及 CNAME 在 public/。
