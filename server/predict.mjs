import { readFileSync } from 'node:fs';

function artifact(name) {
  return JSON.parse(readFileSync(new URL('../artifacts/' + name + '.json', import.meta.url), 'utf8'));
}
export const metadata = artifact('metrics');
const models = artifact('model');
export class InvalidProfileError extends Error {}

function validate(profile) {
  const fields = ['course', 'enrolled', 'passed', 'evaluations', 'grade'];
  if (!profile || typeof profile !== 'object' || Array.isArray(profile) ||
      Object.keys(profile).some(k => !fields.includes(k))) {
    throw new InvalidProfileError('Enter only the five academic fields.');
  }
  if (profile.course !== null && !metadata.programs.some(p => p.id === profile.course)) {
    throw new InvalidProfileError('Choose a program or select the program average.');
  }
  for (const [field, max] of Object.entries({ enrolled: 26, passed: 26, evaluations: 45 })) {
    if (!Number.isInteger(profile[field]) || profile[field] < 0 || profile[field] > max) {
      throw new InvalidProfileError('Enter a whole number between 0 and ' + max + ' for ' + field + '.');
    }
  }
  const { grade, passed, enrolled, evaluations } = profile;
  if (!Number.isFinite(grade) || grade < 0 || grade > 20) {
    throw new InvalidProfileError('Enter the average grade on a 0–20 scale.');
  }
  if (passed > enrolled || passed > evaluations) {
    throw new InvalidProfileError('Units passed cannot exceed units taken or evaluations.');
  }
  if ((passed === 0) !== (grade === 0)) {
    throw new InvalidProfileError('Use a zero grade when no units were passed and a positive grade otherwise.');
  }
}

function softmax(values) {
  const peak = Math.max(...values);
  const exp = values.map(v => Math.exp(v - peak));
  const total = exp.reduce((sum, v) => sum + v, 0);
  return exp.map(v => v / total);
}

function leaf(tree, x) {
  let node = tree[0];
  while (node.v === undefined) node = tree[x[node.f] <= node.t ? node.l : node.r];
  return node.v;
}

function infer(model, profile, program) {
  const { enrolled, passed, evaluations, grade } = profile;
  const numeric = [enrolled, passed, evaluations, grade, enrolled ? passed / enrolled : 0];
  const x = numeric.map((v, i) => (v - model.mean[i]) / model.scale[i])
    .concat(model.courses.map(id => Number(id === program)));
  const logits = [...model.bias];
  if (model.weights) {
    model.weights.forEach((weights, c) => {
      weights.forEach((w, i) => { logits[c] += w * x[i]; });
    });
  } else {
    for (const round of model.rounds) {
      round.forEach((tree, c) => { logits[c] += leaf(tree, x); });
    }
  }
  return softmax(logits);
}

export function predictProfile(profile) {
  validate(profile);
  const scores = {};
  for (const [name, model] of Object.entries(models)) {
    if (profile.course !== null) {
      scores[name] = infer(model, profile, profile.course);
    } else {
      // Average the estimates over the training program mix for an unspecified program.
      scores[name] = metadata.labels.map(() => 0);
      for (const program of metadata.programs) {
        infer(model, profile, program.id).forEach((value, i) => {
          scores[name][i] += value * program.trainCount / metadata.trainCount;
        });
      }
    }
  }
  return { labels: metadata.labels, scores, selected: metadata.selected, programAverage: profile.course === null };
}
