import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {extractFeatures,classify,balancedAccuracy,fixedPassageSyntheticSelfCheck,buildSyntheticCentroids,ARCHETYPES,SYNTHETIC_EXAMPLES,FEATURE_NAMES} from '../src/core.js';

const sample='The careful analyst studies each sentence, records the evidence, and compares its structure with other passages. This method is clear, repeatable, and useful for examining patterns.';

test('extractFeatures returns named finite measurements without redundant or length-skew features',()=>{
  const features=extractFeatures(sample);
  assert.equal(Object.keys(features).length,FEATURE_NAMES.length);
  assert.ok(Object.values(features).every(Number.isFinite));
  assert.ok('uniqueWordRate' in features);
  assert.ok('digitRate' in features);
  assert.ok(!('lexicalVariation' in features));
  assert.ok(!('paragraphLength' in features));
});
test('paragraph breaks do not change measured feature values',()=>assert.deepEqual(extractFeatures(sample),extractFeatures(sample.replace(' This method','\n\nThis method'))));
test('digit rate is distinct and reflects numeric content',()=>assert.ok(extractFeatures('There are 42 examples.').digitRate>extractFeatures('There are many examples.').digitRate));
test('empty and null input produce finite zero features',()=>{for(const text of ['',null])assert.ok(Object.values(extractFeatures(text)).every(Number.isFinite));});
test('feature extraction is deterministic',()=>assert.deepEqual(extractFeatures(sample),extractFeatures(sample)));
test('classifier abstains for short text',()=>assert.equal(classify('few tiny words').abstain,true));
test('classifier abstains for empty text',()=>assert.equal(classify('').abstain,true));
test('classifier abstains for long out-of-domain repetition',()=>assert.equal(classify('banana '.repeat(60)).abstain,true));
test('classifier returns a specific abstention reason or null',()=>{
  assert.equal(classify('few tiny words').abstainReason,'too-short');
  assert.equal(classify('banana '.repeat(60)).abstainReason,'out-of-domain');
  assert.equal(classify(`${SYNTHETIC_EXAMPLES.A} ${SYNTHETIC_EXAMPLES.F}`).abstainReason,'low-confidence');
  assert.equal(classify(sample).abstainReason,null);
});
test('classifier returns all six ranked classes',()=>assert.equal(classify(sample).ranked.length,6));
test('ranked probabilities sum to one',()=>assert.ok(Math.abs(classify(sample).ranked.reduce((sum,item)=>sum+item.prob,0)-1)<1e-10));
test('rankings are monotonically ordered',()=>{const ranked=classify(sample).ranked;for(let i=1;i<ranked.length;i++)assert.ok(ranked[i-1].prob>=ranked[i].prob);});
test('classifier exposes top-centroid directions and archetype ranges',()=>{
  const result=classify(sample);
  assert.equal(result.explanations.length,FEATURE_NAMES.length);
  for(const item of result.explanations){assert.ok(['above','below'].includes(item.direction));assert.ok(item.rangeMin<=item.rangeMax);assert.ok(item.top>=item.rangeMin&&item.top<=item.rangeMax);}
});
test('balanced accuracy perfect known values',()=>assert.equal(balancedAccuracy(['a','a','b','b'],['a','a','b','b']),1));
test('balanced accuracy macro-averages class recall',()=>assert.ok(Math.abs(balancedAccuracy(['a','a','a','b'],['a','a','b','b'])-5/6)<1e-12));
test('balanced accuracy empty input is zero',()=>assert.equal(balancedAccuracy([],[]),0));
test('balanced accuracy rejects mismatched arrays',()=>assert.throws(()=>balancedAccuracy(['a'],[]),RangeError));
test('fixed-passage synthetic self-check is deterministic and in range',()=>{
  const first=fixedPassageSyntheticSelfCheck(),second=fixedPassageSyntheticSelfCheck();
  assert.equal(first.balancedAccuracy,second.balancedAccuracy);
  assert.ok(first.balancedAccuracy>=0&&first.balancedAccuracy<=1);
  assert.equal(first.kind,'fixed-passage synthetic self-check');
  assert.equal(first.passages,12);
});
test('fixed-passage synthetic self-check exceeds chance',()=>assert.ok(fixedPassageSyntheticSelfCheck().balancedAccuracy>0.5));
test('Style A synthetic example has enough words for a verdict',()=>{
  const result=classify(SYNTHETIC_EXAMPLES.A);
  assert.ok(result.words>=25);
  assert.equal(result.abstain,false);
  assert.equal(result.ranked[0].label,ARCHETYPES.A.label);
});
test('synthetic examples match their key or honestly abstain',()=>{
  for(const [key,text] of Object.entries(SYNTHETIC_EXAMPLES)){
    const result=classify(text);
    if(result.abstain)assert.ok(result.words<15||result.distance>5.5||result.ranked[0].prob<0.45,`${key} abstention reason`);
    else assert.equal(result.ranked[0].label,ARCHETYPES[key].label,`${key} top label`);
  }
});
test('synthetic centroids are deterministic and six archetypes are present',()=>{assert.deepEqual(buildSyntheticCentroids(),buildSyntheticCentroids());assert.equal(Object.keys(ARCHETYPES).length,6);});
test('punctuation and unicode do not produce invalid scores',()=>{const result=classify('Café déjà vu — 東京. “Yes!” ¿Por qué? '.repeat(5));assert.ok(result.ranked.every(item=>Number.isFinite(item.prob)));assert.ok(Object.values(result.features).every(Number.isFinite));});
test('punctuation only input gracefully abstains',()=>assert.equal(classify('!?…., — '.repeat(5)).abstain,true));

test('notebook requires the configured group column and never falls back to row-wise CV',async()=>{
  const source=await readFile(new URL('../notebook/name-that-llm-pipeline.py',import.meta.url),'utf8');
  assert.match(source,/GROUP_COL\s*=\s*'prompt_id'/);
  assert.match(source,/if GROUP_COL not in train\.columns:/);
  assert.match(source,/groups=train\[GROUP_COL\]/);
  assert.doesNotMatch(source,/StratifiedKFold/);
});
test('README specifies HTTP serving and accurate hand-set synthetic targets',async()=>{
  const readme=await readFile(new URL('../README.md',import.meta.url),'utf8');
  assert.match(readme,/python3 -m http\.server/);
  assert.match(readme,/file:\/\//);
  assert.match(readme,/hand-set feature targets/);
  assert.match(readme,/does not train on passages/i);
  assert.match(readme,/fixed-passage synthetic self-check/);
  assert.doesNotMatch(readme,/grouped holdout/i);
});
test('interface labels the self-check honestly and describes normalized feature signals',async()=>{
  const page=await readFile(new URL('../index.html',import.meta.url),'utf8');
  assert.match(page,/Fixed-passage self-check/);
  assert.match(page,/Range and direction vs top archetype/);
  assert.match(page,/detail\.rangeMax-detail\.rangeMin/);
});
test('synthetic example controls are a named group and abstention status uses plain words',async()=>{
  const page=await readFile(new URL('../index.html',import.meta.url),'utf8');
  assert.match(page,/<div class="actions exbuttons" id="examples" role="group" aria-label="Load synthetic example passages">/);
  assert.match(page,/abstainLabels=\{'too-short':'Too short','out-of-domain':'Out of domain','low-confidence':'Low confidence'\}/);
  assert.match(page,/abstainLabels\[result\.abstainReason\]/);
});
