import { useEffect, useRef, useState } from 'react';
import { BookOpen, ChevronDown, Database, RotateCcw, ChartNoAxesColumn } from 'lucide-react';
import './styles.css';

const initial = { course: '9119', enrolled: '6', passed: '4', evaluations: '8', grade: '12.5' };
const blank = { course: '', enrolled: '', passed: '', evaluations: '', grade: '' };
const meaning = { Dropout: 'Left the program', Enrolled: 'Still studying', Graduate: 'Completed the program' };
const titles = { boosting: 'Gradient boosting', logistic: 'Logistic regression' };
const pct = (n, digits = 1) => (n * 100).toFixed(digits) + '%';
const source = 'https://doi.org/10.24432/C5MC89';

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Unable to calculate the scores.');
  return data;
}

function Select({ label, children, ...props }) {
  return <label className="field"><span>{label}</span>
    <span className="select-wrap"><select {...props}>{children}</select><ChevronDown size={17} aria-hidden="true" /></span>
  </label>;
}

function Outcome({ result, model, setModel, observed, pending, error, resultRef }) {
  const labels = result?.labels || [];
  const scores = result?.scores[model] || [];
  const leading = labels[scores.indexOf(Math.max(...scores))];
  return <section className="estimate" aria-labelledby="estimate-title" tabIndex={-1} ref={resultRef}>
    <h2 id="estimate-title">Outcome estimates</h2>
    <p className="muted">Status at the end of the normal program duration.</p>
    <div className="switch models" role="group" aria-label="Model to display">
      {Object.entries(titles).map(([key,title]) =>
        <button key={key} aria-pressed={model === key} onClick={() => setModel(key)}>{title}</button>)}
    </div>
    <div className="result-body" aria-live="polite" aria-busy={pending}>
      {error ? <p role="alert" className="error">{error}</p> :
        result ? <>
          <div className="lead"><span>Highest score</span><strong>{leading}</strong></div>
          <ul className="scores">
            {labels.map((label,i) => <li key={label} className={label.toLowerCase()}>
              <div className="score-text"><span>{label} <small>{meaning[label]}</small></span><b>{pct(scores[i])}</b></div>
              <div className="bar" aria-hidden="true"><i style={{width:pct(scores[i],4)}} /></div>
            </li>)}
          </ul>
          {result.programAverage && <p className="small">Scores are averaged across 17 programs using their shares in the training set.</p>}
          {observed && <div className="observed"><b>Recorded outcomes for this profile</b>
            <p>{Object.values(observed).reduce((a,b)=>a+b,0)} test records share these inputs.</p>
            <div>{labels.map(label=><span key={label}>{label} <b>{observed[label]}</b></span>)}</div>
          </div>}
        </> : <div className="placeholder"><ChartNoAxesColumn size={32} aria-hidden="true" />
          <p>{pending ? 'Calculating both models…' : 'Run the profile to compare all three outcomes.'}</p></div>}
    </div>
    <p className="disclaimer">These scores are uncalibrated estimates from one Portuguese institution. Use them for exploration only.</p>
  </section>;
}

function Results({ meta }) {
  return <section className="results" id="results">
    <div className="wrap">
      <h2>How the models performed</h2>
      <p>Both models were tested on {meta.testCount} records. Identical academic profiles stayed in the same split.</p>
      <div className="result-grid">
        <table>
          <caption className="sr-only">Performance on the held-out records</caption>
          <thead><tr><th>Method</th><th>Accuracy</th><th>Macro F1</th><th>Dropout recall</th></tr></thead>
          <tbody>{[['benchmark',meta.benchmark], ...Object.entries(meta.models)].map(([key,m]) =>
            <tr key={key} className={key===meta.selected?'best':''}>
              <th scope="row">{titles[key] || 'Always predict Graduate'}</th>
              <td>{pct(m.accuracy,2)}</td><td>{pct(m.macroF1,2)}</td><td>{pct(m.classes.Dropout.recall,2)}</td>
            </tr>)}</tbody>
        </table>
        <aside>
          <h3>Reading the scores</h3>
          <p>Macro F1 gives each class equal weight. Gradient boosting led in grouped validation and identified {meta.models.boosting.matrix[0][0]} of {meta.testLabels.Dropout} recorded dropouts in the test set.</p>
          <p>Continued enrollment was the hardest outcome to classify. Other institutions and grading systems need separate validation.</p>
        </aside>
      </div>
    </div>
  </section>;
}

const fields = [
  ['enrolled','Units taken',26,'Courses registered this semester'],
  ['passed','Units passed',26,'Courses successfully completed'],
  ['evaluations','Evaluations',45,'Total assessments recorded'],
  ['grade','Average grade',20,'Use 0–20, or 0 if none passed'],
];

export default function App() {
  const [meta,setMeta] = useState(null);
  const [values,setValues] = useState(initial);
  const [example,setExample] = useState(null);
  const [model,setModel] = useState('boosting');
  const [result,setResult] = useState(null);
  const [error,setError] = useState('');
  const [pending,setPending] = useState(false);
  const ticket = useRef(0);
  const resultRef = useRef(null);

  function clearResult() {
    ticket.current++;
    setPending(false);
    setResult(null);
    setError('');
  }

  async function calculate(form, focus = false) {
    const current = ++ticket.current;
    setPending(true);
    setError('');
    setResult(null);
    const body = Object.fromEntries(Object.entries(form).map(([k,v])=>[k,k==='course' && v==='' ? null : Number(v)]));
    try {
      const output = await request('/api/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      if (current === ticket.current) setResult(output);
    } catch (err) {
      if (current === ticket.current) setError(err.message);
    } finally {
      if (current === ticket.current) {
        setPending(false);
        if (focus && window.matchMedia('(max-width: 760px)').matches) resultRef.current?.focus();
      }
    }
  }

  useEffect(() => {
    let live = true;
    request('/api/meta').then(data => {
      if (!live) return;
      setMeta(data);
      if (ticket.current <= 1) calculate(initial);
    }).catch(() => {if (live) setError('The local API is unavailable. Start the server and reload.');});
    return () => { live=false; ticket.current++; };
  }, []);

  const historical = example !== null;
  const programs = meta?.programs || [];
  function change(key,value) {
    clearResult();
    setValues(prev=>({...prev,[key]:value}));
  }
  function chooseExample(index) {
    const next = Object.fromEntries(Object.entries(meta.examples[index].profile).map(([k,v])=>[k,String(v)]));
    setExample(index);
    setValues(next);
    calculate(next);
  }
  function custom(keep = false) {
    setExample(null);
    if (!keep) setValues(blank);
    clearResult();
  }
  return <>
    <a className="skip" href="#explore">Skip to profile</a>
    <header><div className="wrap nav">
      <a className="brand" href="#top"><BookOpen aria-hidden="true" size={24}/>Student Outcomes</a>
      <nav aria-label="Main"><a href="#explore">Explore</a><a href="#results">Results</a>
        <a href={source} target="_blank" rel="noreferrer"><Database size={15} aria-hidden="true"/>Dataset</a>
      </nav>
    </div></header>
    <main id="top">
      <section className="hero"><div className="wrap"><h1>After the first semester</h1>
        <p>Explore how grades and course progress relate to dropout, continued enrollment, and graduation.</p>
      </div></section>
      <div className="wrap workbench" id="explore">
        <section className="entry" aria-labelledby="profile-title">
          <div className="heading"><h2 id="profile-title">Academic profile</h2>
            <button type="button" className="quiet" onClick={()=>custom()}><RotateCcw size={15} aria-hidden="true"/>Clear</button>
          </div>
          <div className="switch" role="group" aria-label="Profile source">
            <button aria-pressed={!historical} onClick={()=>{if(historical) custom(true);}}>Custom input</button>
            <button aria-pressed={historical} disabled={!meta} onClick={()=>chooseExample(0)}>Historical profiles</button>
          </div>
          <form onSubmit={event=>{event.preventDefault();calculate(values,true);}}>
            {historical && <Select label="Test profile" value={example} onChange={event=>chooseExample(Number(event.target.value))}>
              {meta.examples.map(({profile},i)=><option value={i} key={i}>{programs.find(p=>p.id===profile.course)?.name} · {profile.passed}/{profile.enrolled} passed · grade {Number(profile.grade.toFixed(2))}</option>)}
            </Select>}
            <Select label="Study program" value={values.course} disabled={historical || !meta} onChange={e=>change('course',e.target.value)}>
              <option value="">Other or unspecified · program average</option>
              {programs.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}
            </Select>
            <div className="fields">
              {fields.map(([key,title,max,hint])=><label className="field" key={key}>
                <span>{title}</span>
                <input type="number" name={key} value={values[key]} min={0} max={max}
                  step={key==='grade'?'any':1} required inputMode={key==='grade'?'decimal':'numeric'}
                  readOnly={historical} placeholder={key==='grade'?'0–20':'0–'+max}
                  onChange={e=>change(key,e.target.value)}/>
                <small>{hint}</small>
              </label>)}
            </div>
            {historical ? <button type="button" className="primary" onClick={()=>custom(true)}>Edit as a new profile</button> :
              <button type="submit" className="primary" disabled={pending||!meta}>{pending?'Calculating…':'Compare outcomes'}</button>}
            <p className="hint">{historical?'Recorded outcomes are shown for matching test profiles.':'Try a fictional profile. The local app does not store your entries.'}</p>
          </form>
        </section>
        <Outcome {...{result,model,setModel,pending,error,resultRef}} observed={historical ? meta.examples[example].observed : null}/>
      </div>
      {meta && <Results meta={meta} />}
    </main>
    <footer><div className="wrap footer"><span>Student Outcomes</span>
      <a href={source}>Realinho et al. · UCI Machine Learning Repository</a>
      <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
    </div></footer>
  </>;
}
