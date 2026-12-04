import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { metadata, predictProfile } from '../predict.mjs';
import { createStudentServer } from '../index.mjs';

const rows = JSON.parse(readFileSync(new URL('../../artifacts/predictions.json', import.meta.url)));
const example = { course: 9119, enrolled: 6, passed: 4, evaluations: 8, grade: 12.5 };
test('Both models match all Python holdout scores and outcomes', () => {
  assert.equal(rows.length, 840);
  const confusion = Object.fromEntries(['logistic', 'boosting'].map(k => [k, Array.from({length:3}, () => [0,0,0])]));
  for (const row of rows) {
    const { labels, scores } = predictProfile(row.profile);
    for (const name of Object.keys(scores)) {
      scores[name].forEach((v,i) => assert.ok(Math.abs(v-row.scores[name][i]) < 1e-10));
      confusion[name][labels.indexOf(row.outcome)][scores[name].indexOf(Math.max(...scores[name]))]++;
    }
  }
  for (const key of Object.keys(confusion)) assert.deepEqual(confusion[key], metadata.models[key].matrix);
});
test('New profiles work with named or unspecified program and have normalized scores', () => {
  for (const course of [null, 9119, 9500]) {
    const result = predictProfile({...example,course});
    assert.equal(result.programAverage, course === null);
    for (const values of Object.values(result.scores)) assert.ok(Math.abs(values.reduce((a,b)=>a+b,0)-1) < 1e-12);
  }
  assert.doesNotThrow(()=>predictProfile({course:null,enrolled:0,passed:0,evaluations:0,grade:0}));
});
test('Reject inconsistent counts, invalid grades and personal identifiers', () => {
  for (const patch of [{passed:8},{evaluations:2},{grade:21},{grade:-1},{grade:0},{passed:0},{course:99999},{name:'Example'},{enrolled:3.7}]) {
    assert.throws(()=>predictProfile({...example,...patch}));
  }
});
test('HTTP service supports historical and custom input without persisting requests', async t => {
  const app = createStudentServer();
  await new Promise(ok=>app.listen(0,'127.0.0.1',ok));
  t.after(()=>new Promise(ok=>app.close(ok)));
  const url='http://127.0.0.1:'+app.address().port;
  const meta=await (await fetch(url+'/api/meta')).json();
  assert.equal(meta.examples.length,4);
  const send = body => fetch(url+'/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  for (const input of [example,...meta.examples.map(e=>e.profile)]) {
    const response=await send(input);
    assert.equal(response.status,200);
    assert.equal(response.headers.get('cache-control'),'no-store');
    assert.deepEqual(await response.json(),predictProfile(input));
  }
  const bad=await send({...example,passed:8});
  assert.equal(bad.status,400);
  assert.match((await bad.json()).error,/cannot exceed/);
});
