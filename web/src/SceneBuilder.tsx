import {PageActions, Badge} from './Studio';
import {Telemetry,robotName} from './Telemetry';
import {useEffect,useRef,useState} from 'react';
import {Save as SaveIcon,Activity,ArrowDown,ArrowUp,Box,Camera,Check,ChevronDown,Code2,Copy,Download,GitBranch,History,Layers3,Loader2,MessageSquare,MousePointer2,Paperclip,Pause,Play,Plus,RotateCcw,Settings2,Sparkles,Square,Upload,X} from 'lucide-react';
import Viewport from './Viewport';
import {PhotoCamera,TaskEditor} from './SceneDialogs';
import SceneSettings from './author/SceneSettings';
import ObjectInspector from './author/ObjectInspector';
import {activeScene,useSceneStudio} from './author/useSceneStudio';
import {api,type AuthoredScene,type Demo,type TaskSpec} from './types';
import './scene-builder.css';
import './author/agent-studio.css';

const dateLabel=(date:string)=>new Date(date).toLocaleString(undefined,{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'});
const starter='Use this photo to build a conveyor workstation. Add a robot that picks up each box and places it in the tray. The conveyor is 40 cm wide.';
const providerLabel=(provider?:string)=>provider==='claude'?'Claude Opus 5.5 · high':provider==='codex'?'Codex subscription':'OpenAI API';
const assistantByline=(source?:string)=>source==='claude'?'Claude Opus 5.5':source==='astra'?'GPT-6 Astra':'Studio';

export default function SceneBuilder({onDemoCreated}:{onDemoCreated:(demo:Demo)=>Promise<void>}){
  const s=useSceneStudio();
  const feed=useRef<HTMLCanvasElement>(null);
  const [readings,setReadings]=useState(true);
  const [settings,setSettings]=useState(false);
  const [history,setHistory]=useState(false);
  const [cameraOpen,setCameraOpen]=useState(false);
  const [editingTask,setEditingTask]=useState<TaskSpec>();
  const [mobilePane,setMobilePane]=useState<'conversation'|'scene'>('scene');
  const [sceneTab,setSceneTab]=useState<'simulation'|'code'|'details'>('simulation');
  const [showObjects,setShowObjects]=useState(false);
  const [recordName,setRecordName]=useState('');
  const [recordOpen,setRecordOpen]=useState(false);
  const [source,setSource]=useState('');
  const [codeDraft,setCodeDraft]=useState('');
  const [historyFilter,setHistoryFilter]=useState('');
  const [dragging,setDragging]=useState(false);
  const photoInput=useRef<HTMLInputElement>(null);
  const cameraInput=useRef<HTMLInputElement>(null);
  const packageInput=useRef<HTMLInputElement>(null);
  const composer=useRef<HTMLTextAreaElement>(null);
  const chatEnd=useRef<HTMLDivElement>(null);
  const chatScroll=useRef<HTMLDivElement>(null);
  const nearBottom=useRef(true);
  useEffect(()=>{setRecordName(s.current?.spec?.name??s.config.name);setSource(s.current?.spec?JSON.stringify(s.current.spec,null,2):'');setCodeDraft(s.current?.spec?.code??'');setRecordOpen(false);},[s.current?.id,s.current?.status]);
  useEffect(()=>{if(nearBottom.current)chatEnd.current?.scrollIntoView({block:'end',behavior:'instant'});},[s.conversation,s.current?.progress.length]);
  useEffect(()=>{if(composer.current){composer.current.style.height='auto';composer.current.style.height=Math.min(190,Math.max(84,composer.current.scrollHeight))+'px';}},[s.prompt]);
  const photos=s.config.imageIds.map(id=>s.references.find(photo=>photo.id===id)).filter(photo=>!!photo);
  const displayedTurns=s.conversation.filter(turn=>turn.status!=='draft');
  const frame=s.artifact?.frames[s.editing?0:s.frameIndex];
  const ready=!!s.ready;
  useEffect(()=>{if(!s.loading&&!s.current)setMobilePane('conversation');},[s.loading,s.current?.id]);
  const promptTooShort=s.prompt.trim().length<3;
  const sendDisabled=s.blocked||promptTooShort||!s.connection?.configured;
  const sendTitle=!s.connection?.configured?'Selected author provider is not connected':promptTooShort?'Type at least 3 characters to send':'Send · Enter';
  function takePhoto(){if(typeof navigator.mediaDevices?.getUserMedia==='function')setCameraOpen(true);else cameraInput.current?.click();}
  function askSelected(){setMobilePane('conversation');setSettings(false);composer.current?.focus();}
  async function send(){nearBottom.current=true;await s.send();}
  async function openRevision(scene:AuthoredScene){await s.perform('open',()=>s.selectScene(scene));setHistory(false);setMobilePane('scene');setSceneTab('simulation');}

  return <div className={'agent-studio mobile-'+mobilePane}>
    <PageActions>
      <div className="agent-scene-title"><Box size={17}/><button title={s.current?.name??s.config.name} disabled={s.blocked} onClick={()=>setHistory(!history)} aria-expanded={history}><span>{s.current?.name??s.config.name}</span><ChevronDown size={13}/></button>{s.current&&<span className="agent-revision"><GitBranch size={12}/>{s.conversation.length}</span>}</div>
      <div className="agent-toolbar-actions"><button className="icon-button" aria-label="Scene history" title="Scene history" onClick={()=>setHistory(!history)}><History size={16}/></button><button className="icon-button" disabled={s.blocked} aria-label="Import scene package" title="Import scene package" onClick={()=>packageInput.current?.click()}><Upload size={16}/></button><button className="button" disabled={s.blocked} aria-label="New scene" title="New scene" onClick={()=>{s.newScene();setMobilePane('conversation');setSettings(false);setHistory(false);}}><Plus size={15}/>New scene</button></div>
    <button className="button primary" disabled={!ready||s.blocked} onClick={()=>setRecordOpen(!recordOpen)}><SaveIcon size={14}/>Save demonstration</button>
    </PageActions>
    {history&&<section className="agent-history" aria-label="Scene history"><header><strong>Scenes & revisions</strong><button className="agent-icon" aria-label="Close scene history" onClick={()=>setHistory(false)}><X size={15}/></button></header><input aria-label="Find a scene" placeholder="Find a scene…" value={historyFilter} onChange={e=>setHistoryFilter(e.target.value)}/><div>{s.scenes.filter(scene=>scene.name.toLowerCase().includes(historyFilter.toLowerCase())).map(scene=><button key={scene.id} disabled={s.blocked} aria-current={scene.id===s.current?.id?'true':undefined} onClick={()=>openRevision(scene)}><GitBranch size={14}/><span>{scene.name}<small>{scene.parent_id?'Revision':'Original'} · {dateLabel(scene.created_at)}</small></span><span className={'agent-state '+scene.status}>{scene.status}</span></button>)}{!s.scenes.length&&<p>Your scenes will appear here.</p>}</div></section>}
    <div className="agent-mobile-tabs"><button className={mobilePane==='conversation'?'active':''} onClick={()=>setMobilePane('conversation')}><MessageSquare size={14}/>Agent</button><button className={mobilePane==='scene'?'active':''} onClick={()=>setMobilePane('scene')}><Box size={14}/>Scene{ready&&<span className="agent-dot"/>}</button></div>
    {(s.error||s.notice)&&<div className={'agent-banner '+(s.error?'error':'')} role={s.error?'alert':'status'}><span>{s.error||s.notice}</span><button className="agent-icon" aria-label="Dismiss message" onClick={()=>{s.setError('');s.setNotice('');}}><X size={14}/></button></div>}
    <div className={'agent-workspace '+(sceneTab==='simulation'&&readings&&frame?'with-readouts':'')}>
      <section className="agent-conversation" aria-label="Scene author conversation">
        <div className="agent-pane-heading"><span><Sparkles size={14}/>Scene author</span><button className={'agent-icon '+(settings?'active':'')} title="Scene settings" aria-label="Scene settings" onClick={()=>setSettings(!settings)}><Settings2 size={15}/></button></div>
        {settings?<SceneSettings studio={s} onClose={()=>setSettings(false)} onEditTask={setEditingTask} onCamera={takePhoto}/>:<>
          <div className="agent-messages" ref={chatScroll} onScroll={()=>{const el=chatScroll.current;if(el)nearBottom.current=el.scrollHeight-el.scrollTop-el.clientHeight<110;}}>
            {s.loading?<div className="agent-loading"><Loader2 className="spin" size={18}/>Loading your workspace…</div>:!displayedTurns.length?<div className="agent-welcome"><div className="agent-welcome-icon"><Code2 size={28} strokeWidth={1.4}/></div><h1>Start a scene</h1><p>Describe a task, attach reference photos or open an example. You can edit the generated Python and MuJoCo model before saving a demonstration.</p><div className="agent-starters"><button disabled={s.blocked} onClick={()=>s.template(true,'franka-freeform-v1')}><Play size={15}/><span>Franka pick and place<small>IK arm grasps a cube by finger contact and places it in a bin (editable code)</small></span></button><button disabled={s.blocked} onClick={()=>s.template(true,'unitree-g1-humanoid-v1')}><Play size={15}/><span>Unitree G1 humanoid: wave and push a crate<small>Humanoid waves, then pushes a crate along a bench by contact</small></span></button><button disabled={s.blocked} onClick={()=>s.template(true,'unitree-go2-quadruped-v1')}><Play size={15}/><span>Unitree Go2 quadruped arena<small>12-DoF torque-controlled quadruped bow &amp; trot</small></span></button></div></div>:displayedTurns.map((turn,index)=><div className="agent-turn" key={turn.id}>
              <div className="agent-user-message"><div className="agent-message-byline"><span>{turn.source==='manual'?'You · code/scene edit':turn.source==='template'?'Code example':turn.source==='imported'?'Imported scene':'You'}</span><time>{dateLabel(turn.created_at)}</time></div>{!!turn.image_ids?.length&&<div className="agent-message-photos">{turn.image_ids.map(id=>s.references.find(photo=>photo.id===id)).filter(photo=>!!photo).map(photo=><img key={photo.id} src={photo.url} alt={photo.name}/>)}</div>}<p>{turn.prompt}</p></div>
              <div className="agent-assistant-message"><div className="agent-message-byline"><span><Sparkles size={13}/>{assistantByline(turn.source)}</span><span>{activeScene(turn)?'Working':turn.status==='ready'?'Completed':turn.status}</span></div>
                {activeScene(turn)?<div className="agent-working"><Loader2 size={15} className="spin"/><p>{turn.progress.at(-1)?.message??'Writing & simulating MuJoCo code…'}</p></div>:<p>{turn.error??turn.summary??(turn.status==='ready'?'Simulation built and recorded in MuJoCo.':'This request has not completed.')}</p>}
                {!!turn.progress.length&&<details className="agent-activity"><summary>{activeScene(turn)?'Live activity':`${turn.progress.length} ${turn.progress.length===1?"step":"steps"}`}</summary><ol>{turn.progress.map((entry,i)=><li key={i}><span>{String(i+1).padStart(2,'0')}</span>{entry.message}</li>)}</ol></details>}
                {turn.status==='ready'&&<button className={'agent-scene-card '+(turn.id===s.current?.id?'current':'')} disabled={s.blocked} onClick={()=>{if(turn.id!==s.current?.id)openRevision(turn);setMobilePane('scene');}}><Box size={17}/><span>{turn.name}<small>Revision {index+1} · {turn.builder==='code'?'Code → MuJoCo':'MuJoCo'}{turn.verification?' · '+turn.verification.status:''}</small></span>{turn.id===s.current?.id?<Check size={15}/>:<ArrowDown size={15}/>}</button>}
              </div>
            </div>)}
            <div ref={chatEnd}/>
          </div>
          <div className="agent-composer-area">
            {s.selected&&<div className="agent-context-chip"><MousePointer2 size={12}/><span>Selected: {s.selected.label}</span><button className="agent-icon" aria-label="Remove selected object context" onClick={()=>s.setSelectedId(null)}><X size={12}/></button></div>}
            <div className={'agent-composer '+(dragging?'dragging':'')} onDragOver={e=>{e.preventDefault();if(!s.blocked)setDragging(true);}} onDragLeave={()=>setDragging(false)} onDrop={e=>{e.preventDefault();setDragging(false);if(!s.blocked)s.upload(Array.from(e.dataTransfer.files));}}>
              {!!photos.length&&<div className="agent-attachments">{photos.map(photo=><div key={photo.id}><img src={photo.url} alt={photo.name}/><span>{photo.name}</span><button className="agent-icon" aria-label={'Remove '+photo.name} disabled={s.blocked} onClick={()=>s.patchConfig({imageIds:s.config.imageIds.filter(id=>id!==photo.id)})}><X size={12}/></button></div>)}</div>}
              <textarea ref={composer} aria-label="Message scene author" placeholder={s.current?'Ask the model to change the physics, robot, objects, or controller code…':'Describe any 3D robot simulation — e.g. humanoid opening a door, arm zipping a bag, quadruped climbing stairs…'} value={s.prompt} maxLength={8000} disabled={s.blocked} onChange={e=>s.setPrompt(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();if(!sendDisabled)send();}}}/>
              <div className="agent-composer-bottom"><div className="agent-composer-controls"><button className="agent-icon" aria-label="Attach photos" title="Attach photos" disabled={s.blocked||photos.length>=4} onClick={()=>photoInput.current?.click()}><Paperclip size={16}/></button><button className="agent-icon" aria-label="Take photo" title="Take photo" disabled={s.blocked||photos.length>=4} onClick={takePhoto}><Camera size={16}/></button><select className="agent-inline-select" aria-label="Author model" disabled={s.blocked} value={s.config.provider} onChange={e=>s.patchConfig({provider:e.target.value as typeof s.config.provider})}><option value="claude">Claude Opus 5.5 · high</option><option value="codex">GPT-6 Astra · Codex</option><option value="openai">GPT-6 Astra · API</option></select><select className="agent-inline-select" aria-label="Robot hint" disabled={s.blocked} value={s.config.embodiment} onChange={e=>s.patchConfig({embodiment:e.target.value as typeof s.config.embodiment,builder:'code'})}><option value="code-world-v1">Any Robot (Code)</option><option value="unitree-g1-humanoid-v1">Unitree G1 Humanoid</option><option value="unitree-go2-quadruped-v1">Unitree Go2 Quadruped</option><option value="franka-freeform-v1">Franka Panda Arm</option></select></div>{s.running?<button className="agent-send stopping" aria-label="Stop generation" onClick={s.cancel}><Square size={13} fill="currentColor"/></button>:<button className="agent-send" disabled={sendDisabled} aria-label="Send to scene author" title={sendTitle} onClick={send}>{s.busy?<Loader2 size={16} className="spin"/>:<ArrowUp size={18}/>}</button>}</div>
            </div>
            <div className="agent-composer-meta"><span><i className={'agent-dot '+(s.connection?.configured?'':'offline')}/>{providerLabel(s.config.provider)}</span><span className="agent-enter-hint">Enter to send</span></div>
            {s.author&&!s.connection?.configured&&<button className="agent-connection-hint" onClick={()=>setSettings(true)}>Selected provider is offline. Switch to Claude Opus 5.5 or check settings.</button>}
            {s.connection?.configured&&s.prompt.trim().length>0&&s.prompt.trim().length<3&&<div className="agent-connection-hint">Type at least 3 characters to send your scene brief.</div>}
          </div>
        </>}
      </section>
      <section className="agent-scene-pane" aria-label="Simulation and code editor">
        <div className="agent-scene-tabs"><div role="group" aria-label="Scene views">{(['simulation','code','details'] as const).map(tab=><button key={tab} aria-pressed={sceneTab===tab} className={sceneTab===tab?'active':''} onClick={()=>setSceneTab(tab)}>{tab==='simulation'?'Simulator':tab==='code'?'Code':'Details'}</button>)}</div><div>{sceneTab==='simulation'&&frame&&<button className={'agent-icon '+(readings?'active':'')} aria-label="Toggle live readings" aria-pressed={readings} title="Frame readings" onClick={()=>setReadings(!readings)}><Activity size={16}/></button>}
          <button className={'agent-icon '+(showObjects?'active':'')} aria-label="Toggle object inspector" title="Object inspector" onClick={()=>{setSceneTab('simulation');setShowObjects(!showObjects);}}><Layers3 size={15}/></button></div></div>
        <div className="agent-scene-content">
          {sceneTab==='simulation'?<>
            <div className="agent-simulation-toolbar"><div><button className={!s.editing?'active':''} disabled={!ready||s.blocked} onClick={()=>{s.setEditing(false);}}><Play size={12}/>Replay</button>{!!s.objects.length&&<button className={s.editing?'active':''} disabled={!ready||s.blocked} onClick={s.startEditing}><MousePointer2 size={13}/>Edit objects</button>}</div><span>{s.running?'Building…':frame?robotName(frame.embodiment):'No recording'}</span></div>
            <div className="agent-view-area"><Viewport frame={frame} frames={s.artifact?.frames} cameraRef={feed} meshLibrary={s.artifact?.mesh_library} sceneKey={s.current?.id} objects={s.objects} selectedObjectId={s.selectedId} onSelectObject={s.setSelectedId} onMoveObject={(id,position)=>s.editObject(id,{position})} editing={s.editing&&ready} disabled={s.blocked}/>{!s.artifact&&<div className="agent-viewport-empty">{s.running?<Loader2 size={28} className="spin"/>:<Code2 size={32} strokeWidth={1.1}/>}<h2>{s.running?'Generating & simulating code':'Your simulation starts here'}</h2><p>{s.running?'Writing MJCF + closed-loop controller and running physics in MuJoCo.':'Pick a live code example or describe any robot & task.'}</p></div>}</div>
            <div className="agent-playback"><button className="agent-icon" aria-label={s.playing?'Pause scene playback':'Play scene recording'} disabled={!s.artifact||s.blocked} onClick={s.startPlayback}>{s.playing?<Pause size={15}/>:<Play size={15}/>}</button><span>{frame?<>{frame.t.toFixed(2)}<small> / {s.artifact?.frames.at(-1)?.t.toFixed(2)} s</small></>:'—'}</span><input aria-label="Scene recording timeline" type="range" min={0} max={Math.max(1,(s.artifact?.frames.length??1)-1)} value={s.editing?0:s.frameIndex} disabled={!s.artifact||s.blocked} onChange={e=>{s.setEditing(false);s.setPlaying(false);s.setFrameIndex(Number(e.target.value));}}/><button className="agent-icon" aria-label="Restart scene recording" disabled={!s.artifact} onClick={()=>{s.setFrameIndex(0);s.setEditing(false);s.setPlaying(true);}}><RotateCcw size={14}/></button></div>
            {showObjects&&<ObjectInspector studio={s} onAsk={askSelected}/>}
          </>:sceneTab==='code'?<div className="agent-code-pane">{codeDraft?<>
            <div className="agent-code-toolbar">
              <span><strong>scene_world.py</strong> · Python + MuJoCo MJCF</span>
              <div className="agent-code-actions">
                <button disabled={s.blocked} onClick={()=>{navigator.clipboard?.writeText(codeDraft);s.setNotice('Copied simulation code.');}}><Copy size={12}/>Copy</button>
                <button className="agent-primary" disabled={s.blocked||!s.current||codeDraft.trim().length<20} onClick={async()=>{await s.runCode(codeDraft);setSceneTab('simulation');}}>{s.busy==='run-code'?<Loader2 size={12} className="spin"/>:<Play size={12}/>}Run code in MuJoCo</button>
              </div>
            </div>
            <textarea className="agent-code-editor" aria-label="MuJoCo Python and MJCF simulation code" spellCheck={false} value={codeDraft} onChange={e=>setCodeDraft(e.target.value)}/>
          </>:<div className="agent-panel-empty"><Code2 size={28}/><h2>No simulation code yet</h2><p>Generate a scene with Claude Opus 5.5 or GPT-6 Astra, or open a code example to view and edit the Python + MuJoCo MJCF script directly.</p><button onClick={()=>s.template(true,'franka-freeform-v1')}>Open Franka pick-and-place code example</button></div>}</div>:<div className="agent-details">
            <h2>{s.current?.name??'Scene details'}</h2><p>{s.current?.spec?.description??'Scene details and task checks appear after a build.'}</p>
            {s.current?.verification&&<section><h3>Measured task checks <span className={'agent-state '+s.current.verification.status}>{s.current.verification.status}</span></h3>{s.current.verification.outcomes.map(outcome=><div className="agent-outcome" key={outcome.id}><span className={'agent-state '+outcome.status}>{outcome.status}</span><div><strong>{outcome.id.replaceAll('_',' ')}</strong><p>{outcome.explanation}</p></div></div>)}</section>}
            {!!s.current?.spec?.assumptions.length&&<section><h3>Assumptions</h3><ul>{s.current.spec.assumptions.map((item,index)=><li key={index}>{item}</li>)}</ul></section>}
            {s.current?.package_source?.attachments&&<section><h3>Imported source files</h3><p>{s.current.package_source.note}</p><div className="agent-source-files">{Object.entries(s.current.package_source.attachments).map(([filename,url])=><a className="agent-button" key={filename} href={url} download><Download size={13}/>{filename}</a>)}</div></section>}
            {ready&&<details><summary>Advanced scene specification</summary><p>Editing this resolved specification creates a MuJoCo revision. Use object controls to preserve Blender assemblies.</p><textarea aria-label="Scene specification JSON" value={source} onChange={e=>setSource(e.target.value)} rows={16}/><button disabled={s.blocked} onClick={()=>s.perform('source',async()=>{await s.acceptScene(await api<AuthoredScene>('/scenes/'+s.current!.id+'/preview',JSON.parse(source)));})}>Apply specification & simulate</button></details>}
          </div>}
        </div>
        <footer className="agent-scene-footer">
          <span>{s.current?.verification?<><Badge value={s.current.verification.status}/>Task checks</>:s.running?'Building':s.artifact?'Recorded':'No recording'}</span>
          <div>{s.artifact&&<small className="numeric">{s.artifact.frames.length} frames · {s.artifact.frequency} Hz</small>}{ready&&<a className="agent-icon" href={'/api/scenes/'+s.current!.id+'/package'} download title="Export portable scene package" aria-label="Export portable scene package"><Download size={15}/></a>}</div>
        </footer>
      </section>
      {sceneTab==='simulation'&&readings&&frame&&<aside className="agent-readouts" aria-label="Frame readings"><Telemetry frame={frame} index={s.editing?0:s.frameIndex} artifact={s.artifact} checks={s.current?.verification} cameraRef={feed} artifactId={s.current?.artifact_id}/></aside>}
    </div>
    {recordOpen&&<div className="agent-record-popover"><header><strong>Save demonstration</strong><button className="agent-icon" aria-label="Close save demonstration" onClick={()=>setRecordOpen(false)}><X size={14}/></button></header><label>Demonstration name<input value={recordName} maxLength={100} onChange={e=>setRecordName(e.target.value)}/></label><p>Saves this recorded operation to the library. Model learning is measured in a separate experiment.</p><button className="agent-primary" disabled={s.blocked||!recordName.trim()} onClick={()=>s.perform('record',async()=>{const demo=await api<Demo>('/scenes/'+s.current!.id+'/record',{name:recordName.trim()});await onDemoCreated(demo);})}>{s.busy==='record'?<Loader2 className="spin" size={14}/>:<Check size={14}/>}Save & open workspace</button></div>}
    <input ref={photoInput} type="file" hidden accept="image/jpeg,image/png,image/webp" multiple onChange={e=>{s.upload(Array.from(e.target.files??[]));e.target.value='';}}/>
    <input ref={cameraInput} type="file" hidden accept="image/jpeg,image/png,image/webp" capture="environment" onChange={e=>{s.upload(Array.from(e.target.files??[]));e.target.value='';}}/>
    <input ref={packageInput} type="file" hidden accept=".zip" onChange={e=>{const file=e.target.files?.[0];if(file)s.importPackage(file);e.target.value='';}}/>
    {cameraOpen&&<PhotoCamera onClose={()=>setCameraOpen(false)} onCapture={file=>{setCameraOpen(false);s.upload([file]);}} onFallback={()=>{setCameraOpen(false);cameraInput.current?.click();}}/>}
    {editingTask&&<TaskEditor task={editingTask} onClose={()=>setEditingTask(undefined)} onSave={task=>{s.setTasks(previous=>[task,...previous]);s.patchConfig({taskId:task.id??''});setEditingTask(undefined);s.setNotice('New task version selected for the next request.');}}/>}
  </div>;
}
