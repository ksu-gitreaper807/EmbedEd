"use strict";
const make = (id, title, group, detail, completed, total, pdf=true) => ({id,title,group,detail,completed,total,pdf});
const paper = "Paper", common = "Common probe", early = "Earlier probe";
const shared = "The reconstructed s′ probe uses the same 414 fragments across models.";
const earlierBcb = "Earlier BigCloneBench probe. Colours indicate positive-anchor neighbourhoods.";
const figures = [
  make("historical","Historical s′ reference",paper,"The original C0–C6 board, preserved in full. Stars mark the historical held-out functionalities.",7,7,false),
  make("eligibility","Original vs. labelled-only",paper,"Random, BM25 and Semantic before and after restricting negatives to labelled non-clones. Shared s′ probe.",6,6),
  make("java-native","Java250 native comparison",paper,"Untuned GraphCodeBERT and the three Java250 seed-13 models. Colours are problem IDs. Stars mark held-out problems.",4,4),
  make("paper-sprime","Historical s′ · manuscript layout",paper,"Paper typesetting of the historical seven-model figure.",7,7),
  make("paper-eligibility","Negative eligibility · manuscript layout",paper,"Paper layout of the six-panel eligibility comparison.",6,6),
  make("paper-java","Java250 · manuscript layout",paper,"Paper layout of the four native Java250 projections.",4,4),
  make("common-original_1","Original C0–C6 on common s′",common,shared,7,7),
  make("common-labelled_1","Labelled-only models on common s′",common,shared,3,3),
  ...[["contamination",2,12,7,"Contamination"],["sweep",4,27,7,"Filter sweep"],["java250",1,4,7,"Java250 on common s′"]].flatMap(([id,n,total,per,title]) => Array.from({length:n},(_,i)=>make("common-"+id+"_"+(i+1),title+(n>1?" · board "+(i+1):""),common,"Archived layout for the common s′ probe.",0,Math.min(per,total-per*i)))),
  make("early-original_1","Original C0–C6 on the earlier probe",early,earlierBcb,7,7),
  make("early-labelled_1","Labelled-only on the earlier probe",early,earlierBcb,3,3),
  make("early-contamination_1","Contamination on the earlier probe · board 1",early,earlierBcb+" This board also retains unfinished slots.",6,9),
  make("early-contamination_2","Contamination on the earlier probe · board 2",early,earlierBcb,0,3),
  ...[1,2,3].map(n=>make("early-sweep_"+n,"Filter sweep on the earlier probe · board "+n,early,earlierBcb,0,9)),
  make("early-java250_1","Earlier Java250 probe layout",early,"The later native Java250 comparison contains the completed projections.",0,4)
];
const grid = document.querySelector("#figure-grid");
const count = document.querySelector("#count");
const search = document.querySelector("input[type=search]");
const pending = document.querySelector("#include-pending");
const dialog = document.querySelector("#viewer");
const tabs = [...document.querySelectorAll("[data-group]")];
let selected="all";
function el(tag,text,className) {
  const element=document.createElement(tag);
  if(text) element.textContent=text;
  if(className) element.className=className;
  return element;
}
function imagePath(f, ext="png") { return "figures/"+f.id+"."+ext; }
function links(target,f) {
  for(const [ext,label] of [["png","Full-size PNG"],["pdf","PDF"]]) {
    if(ext==="pdf"&&!f.pdf) continue;
    const a=el("a",label);
    a.href=imagePath(f,ext);
    a.target="_blank";
    a.rel="noopener";
    target.append(a);
  }
}
function openFigure(f) {
  document.querySelector("#viewer-kind").textContent=f.group;
  document.querySelector("#viewer-title").textContent=f.title;
  document.querySelector("#viewer-detail").textContent=f.detail;
  const img=document.querySelector("#viewer-image");
  img.alt=f.title+" UMAP board";
  img.src=imagePath(f);
  const actions=document.querySelector("#viewer-actions");
  actions.replaceChildren();
  links(actions,f);
  dialog.showModal();
}
function render() {
  const terms=search.value.trim().toLowerCase().split(/\s+/);
  const visible=figures.filter(f=>(selected==="all"||f.group===selected)&&(pending.checked||f.completed)
    &&terms.every(t=>(f.title+" "+f.group+" "+f.detail).toLowerCase().includes(t)));
  count.textContent=visible.length+" "+(visible.length===1?"board":"boards");
  grid.replaceChildren();
  if(!visible.length) grid.append(el("p","No boards match these filters."));
  for(const f of visible) {
    const card=el("article",null,"card"), thumb=el("button",null,"thumb"), img=el("img");
    thumb.type="button";
    thumb.setAttribute("aria-label","Enlarge "+f.title);
    thumb.addEventListener("click",()=>openFigure(f));
    img.alt=f.title+" UMAP board"; img.src=imagePath(f); img.loading="lazy"; img.decoding="async";
    thumb.append(img);
    const body=el("div",null,"card-body"), meta=el("div",null,"card-meta"), actions=el("div",null,"card-links");
    const label=f.completed===f.total?f.total+" panels":f.completed?f.completed+"/"+f.total+" complete":"Layout only";
    meta.append(el("span",f.group),el("span",label));
    links(actions,f);
    body.append(meta,el("h3",f.title),el("p",f.detail),actions);
    card.append(thumb,body);
    grid.append(card);
  }
}
for(const button of tabs) button.addEventListener("click",()=>{
  selected=button.dataset.group;
  for(const tab of tabs) tab.setAttribute("aria-pressed",String(tab===button));
  render();
});
search.addEventListener("input",render);
pending.addEventListener("change",render);
document.querySelector("#hero-open").addEventListener("click",()=>openFigure(figures[0]));
dialog.addEventListener("click",event=>{
  if(event.target!==dialog) return;
  const box=dialog.getBoundingClientRect();
  if(event.clientX<box.left||event.clientX>box.right||event.clientY<box.top||event.clientY>box.bottom) dialog.close();
});
render();
