const featureNames = ['avgWordLength','sentenceLength','commaRate','semicolonRate','questionRate','exclamationRate','longWordRate','uniqueWordRate','contractionRate','firstPersonRate','digitRate','uppercaseRate'];
export const ARCHETYPES = Object.freeze({
  A: Object.freeze({label:'A · clipped', target:[4.7,3,0,0,0,0,0.12,1,0,0.05,0,0]}),
  B: Object.freeze({label:'B · balanced', target:[4.85,14,0.07,0,0,0,0.16,0.86,0,0,0.01,0.03]}),
  C: Object.freeze({label:'C · ornate', target:[6.1,14,0.07,0,0,0,0.50,0.93,0,0,0.01,0.02]}),
  D: Object.freeze({label:'D · conversational', target:[3.85,12,0.08,0,0.17,0,0.08,0.93,0.07,0.08,0,0]}),
  E: Object.freeze({label:'E · emphatic', target:[4.3,4.5,0,0,0,1,0.11,0.97,0.03,0.05,0,0.12]}),
  F: Object.freeze({label:'F · technical', target:[7.15,19,0.06,0.04,0,0,0.52,0.96,0,0,0.03,0.04]})
});
const wordsOf = text => String(text ?? '').match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu) ?? [];
export function extractFeatures(text) {
 const s=String(text??''), words=wordsOf(s), lower=words.map(w=>w.toLocaleLowerCase());
 const sentences=(s.match(/[.!?]+(?=\s|$)/gu)||[]).length || (words.length?1:0), count=(re)=> (s.match(re)||[]).length;
 const contractions=count(/[\p{L}]['’](?:t|re|ve|ll|d|m|s)\b/giu), first=lower.filter(w=>['i','we','me','us','my','our'].includes(w)).length;
 const uniq=new Set(lower).size, n=words.length, letters=(s.match(/[\p{L}]/gu)||[]).length, digits=count(/\p{N}/gu);
 const values=[n?words.reduce((a,w)=>a+w.length,0)/n:0,n/Math.max(1,sentences),count(/,/g)/Math.max(1,n),count(/;/g)/Math.max(1,n),count(/\?/g)/Math.max(1,sentences),count(/!/g)/Math.max(1,sentences),n?words.filter(w=>w.length>=7).length/n:0,n?uniq/n:0,contractions/Math.max(1,n),first/Math.max(1,n),digits/Math.max(1,letters+digits),letters?count(/[A-Z]/g)/letters:0];
 return Object.fromEntries(featureNames.map((k,i)=>[k,values[i]]));
}
// Scales express meaningful variation in each unitless or count-based feature.
const scale=[1.1,8,.04,.02,.03,.04,.13,.12,.05,.04,.02,.08];
export function buildSyntheticCentroids() {
 const centers=Object.fromEntries(Object.entries(ARCHETYPES).map(([k,v])=>[k,Array(featureNames.length).fill(0)]));
 const rngFor=seed=>()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
 for(const [label,{target}] of Object.entries(ARCHETYPES)) {const rand=rngFor(label.charCodeAt(0)*991+73), sum=centers[label]; for(let i=0;i<240;i++){const sample=syntheticVector(target,rand);sample.forEach((x,j)=>sum[j]+=x);} sum.forEach((x,j)=>sum[j]=x/240);}
 return centers;
}
function syntheticVector(t,r){return t.map((x,i)=>Math.max(0,x+(r()-.5)*scale[i]*.7));}
const centroids=buildSyntheticCentroids();
const MAX_NORMALIZED_DISTANCE=5.5;
export function classify(text) {
 const features=extractFeatures(text), words=wordsOf(text).length;
 const vector=featureNames.map(k=>features[k]);
 const distances=Object.entries(centroids).map(([label,c])=>[label,Math.sqrt(c.reduce((sum,x,i)=>sum+((vector[i]-x)/scale[i])**2,0))]).sort((a,b)=>a[1]-b[1]);
 const logits=distances.map(([label,d])=>[label,-d*d/2]);
 const max=Math.max(...logits.map(x=>x[1])), exps=logits.map(([label,x])=>[label,Math.exp(x-max)]), total=exps.reduce((a,x)=>a+x[1],0);
 const ranked=exps.map(([key,p])=>({label:ARCHETYPES[key].label,prob:p/total,key})).sort((a,b)=>b.prob-a.prob).map(({label,prob,key})=>({label,prob,key}));
 const winner=ranked[0].key, top=centroids[winner];
 const explanations=featureNames.map((name,i)=>({feature:name,value:vector[i],top:top[i],direction:vector[i]>=top[i]?'above':'below',rangeMin:Math.min(...Object.values(centroids).map(c=>c[i])),rangeMax:Math.max(...Object.values(centroids).map(c=>c[i]))}));
 const distance=distances[0][1];
 const abstainReason=words<15?'too-short':distance>MAX_NORMALIZED_DISTANCE?'out-of-domain':ranked[0].prob<.45?'low-confidence':null;
 return {ranked:ranked.map(({key,...r})=>r),abstain:abstainReason!==null,abstainReason,words,features,explanations,distance};
}
export function balancedAccuracy(yTrue,yPred) {
 if(yTrue.length!==yPred.length) throw new RangeError('Input lengths must match');
 if(!yTrue.length) return 0;
 const labels=[...new Set(yTrue)], recalls=labels.map(label=>{const ix=yTrue.map((y,i)=>y===label?i:-1).filter(i=>i>=0);return ix.filter(i=>yPred[i]===label).length/ix.length;});
 return recalls.reduce((a,b)=>a+b,0)/recalls.length;
}
const vocab={
 A:['The gate closed. Rain tapped glass. Nobody moved. We waited. The clock stopped. A door opened. Someone looked back. Footsteps crossed the hall. The light went out. Silence returned. Nobody spoke again.','A light blinked. The hall stayed empty. Footsteps stopped. No one spoke.'],
 B:['The river followed its familiar course through the valley, carrying leaves beneath the old stone bridge. In the afternoon, the water reflected the low hills and the quiet houses nearby.','The town kept its usual rhythm, though the market was busier than expected. By noon, vendors had packed away their crates and swept the square.'],
 C:['Beneath the elaborate canopy, luminous droplets descended in delicate, silvered curtains across the garden. Their crystalline shimmer softened the surrounding shadows, transforming the ordinary path into a scene of quiet radiance.','Across the weathered courtyard, intricate carvings emerged from beneath layers of pale mineral dust. Each graceful figure seemed to preserve a fragment of forgotten ceremony.'],
 D:["I think we should take the earlier path, you know, because it feels much easier to follow. We can stop by the shop, and if you're ready, we'll head home together. What do you think?","I'm not sure this is the best time, but we could try the shorter route. What do you think? We can turn back if it doesn't feel right."],
 E:['This is the moment! We can finish it now! Every detail matters! Stay focused and keep moving!','What a brilliant result! We made it happen! This is only the beginning! Let’s make the next step count!'],
 F:['The system applies a stable transform to each input vector; parameters remain fixed during inference. The resulting representation supports deterministic evaluation, while validation detects numerical drift across repeated measurements.','Each protocol serializes the input matrix, normalizes feature dimensions, and computes a bounded score; the resulting coefficients remain reproducible across independent execution environments.']
};
export function fixedPassageSyntheticSelfCheck(){const yTrue=[],yPred=[];for(const [key,passages] of Object.entries(vocab)){for(const passage of passages){const result=classify(passage);yTrue.push(key);yPred.push(Object.keys(ARCHETYPES).find(k=>ARCHETYPES[k].label===result.ranked[0].label));}}return {balancedAccuracy:balancedAccuracy(yTrue,yPred),yTrue,yPred,passages:yTrue.length,kind:'fixed-passage synthetic self-check'};}
export const FEATURE_NAMES=featureNames;
export const SYNTHETIC_EXAMPLES=Object.freeze(Object.fromEntries(Object.entries(vocab).map(([k,v])=>[k,v[0]])));
