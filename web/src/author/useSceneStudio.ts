import {useEffect,useRef,useState} from 'react';
import {api,type Artifact,type AuthoredScene,type AuthorProvider,type AuthorStatus,type ReferenceImage,type SceneAsset,type SceneComponent,type SceneConfig,type SceneEmbodiment,type TaskSpec} from '../types';
import type {EditableSceneObject} from '../Viewport';

export type TrajectoryRenderResult = {
  render_id:string;
  cameras:string[];
  frame_count:number;
  randomization:string;
  blender_version?:string;
  frames:{index:number;t:number;images:Record<string,string>}[];
  bundle_url:string;
};

export const activeScene=(scene?:AuthoredScene)=>!!scene&&['queued','running'].includes(scene.status);
const savedProvider=():AuthorProvider=>{
  const v=localStorage.getItem('studio.author.provider');
  return v==='claude'||v==='codex'||v==='openai'?v:'claude';
};
const isGeneralEmbodiment=(emb?:string)=>emb==='code-world-v1'||emb==='unitree-g1-humanoid-v1'||emb==='unitree-go2-quadruped-v1'||emb==='franka-freeform-v1'||emb==='general-world-v1';
const emptyConfig:SceneConfig={name:'Untitled scene',provider:savedProvider(),builder:'code',embodiment:'code-world-v1',taskId:'',measurements:[],assetIds:[],imageIds:[]};
const configFrom=(scene:AuthoredScene):SceneConfig=>({name:scene.name,provider:scene.provider??savedProvider(),builder:scene.builder??'code',embodiment:scene.embodiment??scene.spec?.scene.embodiment??'code-world-v1',taskId:scene.task_id??'',measurements:scene.measurements??[],assetIds:scene.asset_ids??[],imageIds:scene.image_ids});
const dataUrl=(file:File)=>new Promise<string>((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result));reader.onerror=()=>reject(new Error('Could not read the file.'));reader.readAsDataURL(file);});

export function useSceneStudio(){
  const [author,setAuthor]=useState<AuthorStatus>();
  const [scenes,setScenes]=useState<AuthoredScene[]>([]);
  const [current,setCurrent]=useState<AuthoredScene>();
  const [conversation,setConversation]=useState<AuthoredScene[]>([]);
  const [references,setReferences]=useState<ReferenceImage[]>([]);
  const [tasks,setTasks]=useState<TaskSpec[]>([]);
  const [assets,setAssets]=useState<SceneAsset[]>([]);
  const [components,setComponents]=useState<SceneComponent[]>([]);
  const [objects,setObjects]=useState<EditableSceneObject[]>([]);
  const [config,setConfig]=useState<SceneConfig>(emptyConfig);
  const [prompt,setPrompt]=useState('');
  const [artifact,setArtifact]=useState<Artifact>();
  const [selectedId,setSelectedId]=useState<string|null>(null);
  const [busy,setBusy]=useState('');
  const [error,setError]=useState('');
  const [notice,setNotice]=useState('');
  const [loading,setLoading]=useState(true);
  const [frameIndex,setFrameIndex]=useState(0);
  const [playing,setPlaying]=useState(false);
  const [editing,setEditing]=useState(true);
  const [trajectoryRender,setTrajectoryRender]=useState<TrajectoryRenderResult>();
  const mounted=useRef(true);
  const selection=useRef(0);
  const currentId=useRef<string|undefined>(undefined);
  const draftText=useRef(prompt);draftText.current=prompt;
  const draftKey=(id?:string)=>'studio.author.composer.'+(id??'new');
  function persistDraft(){localStorage.setItem(draftKey(currentId.current),draftText.current);}
  const running=activeScene(current);
  const blocked=loading||!!busy||running;
  const ready=current?.status==='ready'&&!!artifact;
  const selected=objects.find(item=>item.id===selectedId);
  const connection=author?.providers.find(item=>item.id===config.provider);
  const task=(current?.task_id===config.taskId?current.task:undefined)??tasks.find(item=>item.id===config.taskId);
  const patchConfig=(patch:Partial<SceneConfig>)=>{
    if(patch.provider)localStorage.setItem('studio.author.provider',patch.provider);
    setConfig(previous=>({...previous,...patch}));
  };
  const remember=(scene:AuthoredScene)=>setScenes(previous=>[scene,...previous.filter(item=>item.id!==scene.id)]);

  async function perform(label:string,action:()=>Promise<void>){
    setBusy(label);setError('');setNotice('');
    try{await action();}catch(reason){if(mounted.current)setError((reason as Error).message);}
    finally{if(mounted.current)setBusy('');}
  }
  async function loadSceneData(scene:AuthoredScene,token:number){
    const [history,recording,listed,catalog]=await Promise.all([
      api<{scenes:AuthoredScene[]}>('/scenes/'+scene.id+'/conversation'),
      scene.artifact_id?api<Artifact>('/artifacts/'+scene.artifact_id):Promise.resolve(undefined),
      scene.spec?api<{objects:EditableSceneObject[]}>('/scenes/'+scene.id+'/objects'):Promise.resolve({objects:[]}),
      scene.spec?api<{components:SceneComponent[]}>('/scene-components?scene_id='+scene.id):Promise.resolve(undefined)
    ]);
    if(!mounted.current||token!==selection.current)return;
    setConversation(history.scenes);setArtifact(recording);setObjects(listed.objects);if(catalog)setComponents(catalog.components);
    setSelectedId(previous=>listed.objects.some(item=>item.id===previous)?previous:null);
    // Auto-play animated recordings immediately so simulations never look frozen on frame 0
    if(recording&&recording.frames.length>1){setEditing(false);setFrameIndex(0);setPlaying(true);}
  }
  async function selectScene(scene:AuthoredScene,keepPrompt=false){
    persistDraft();
    const token=++selection.current;currentId.current=scene.id;
    setCurrent(scene);setConfig(configFrom(scene));setPlaying(false);setFrameIndex(0);setEditing(true);setError('');setNotice('');setTrajectoryRender(undefined);
    if(!keepPrompt)setPrompt(localStorage.getItem(draftKey(scene.id))??(scene.status==='draft'?scene.prompt:''));
    setArtifact(undefined);setObjects([]);setConversation([scene]);
    await loadSceneData(scene,token);
  }
  async function acceptScene(scene:AuthoredScene,keepPrompt=false){remember(scene);await selectScene(scene,keepPrompt);}
  useEffect(()=>{
    let live=true;
    mounted.current=true;const initialization=++selection.current;
    async function load(){
      try{
        const [saved,images,knownTasks,knownAssets]=await Promise.all([api<AuthoredScene[]>('/scenes'),api<ReferenceImage[]>('/references'),api<TaskSpec[]>('/tasks'),api<SceneAsset[]>('/assets')]);
        if(!mounted.current||initialization!==selection.current)return;
        setScenes(saved);setReferences(images);setTasks(knownTasks);setAssets(knownAssets);
        const remembered=localStorage.getItem('studio.author.scene');
        const initial=saved.find(item=>item.id===remembered)??saved[0];
        if(initial)await selectScene(initial);
      }catch(reason){if(live)setError((reason as Error).message);}
      finally{if(live)setLoading(false);}
    }
    load();
    api<AuthorStatus>('/author/status').then(value=>{
      if(!live)return;
      setAuthor(value);
      setConfig(prev=>{
        const next={...prev};
        const currentProv=value.providers.find(p=>p.id===prev.provider);
        if(!currentProv?.configured){
          const claude=value.providers.find(p=>p.id==='claude'&&p.configured);
          const fallback=claude??value.providers.find(p=>p.configured);
          if(fallback)next.provider=fallback.id;
        }
        if(prev.builder==='blender'&&!value.blender?.configured&&!currentId.current){
          next.builder='mujoco';
        }
        return next;
      });
    }).catch(()=>{});
    api<{components:SceneComponent[]}|SceneComponent[]>('/scene-components').then(value=>{if(mounted.current)setComponents(Array.isArray(value)?value:value.components);}).catch(()=>{});
    return()=>{live=false;mounted.current=false;selection.current++;};
  },[]);
  useEffect(()=>{if(current?.id)localStorage.setItem('studio.author.scene',current.id);},[current?.id]);
  useEffect(()=>{if(!loading&&!running)localStorage.setItem(draftKey(current?.id),prompt);},[current?.id,prompt,loading,running]);
  useEffect(()=>{
    if(!running||!current)return;
    let cancelled=false;let timer:ReturnType<typeof setTimeout>;
    const id=current.id;
    async function poll(){
      try{
        const next=await api<AuthoredScene>('/scenes/'+id);
        if(cancelled||currentId.current!==id)return;
        setCurrent(next);remember(next);setConversation(previous=>[...previous.filter(item=>item.id!==id),next]);
        if(activeScene(next)){timer=setTimeout(poll,1000);return;}
        setConfig(configFrom(next));setFrameIndex(0);
        await loadSceneData(next,selection.current);
        const knownAssets=await api<SceneAsset[]>('/assets');
        if(mounted.current&&currentId.current===id)setAssets(knownAssets);
      }catch(reason){if(mounted.current&&currentId.current===id){setError((reason as Error).message+' Reopen this scene to reload its evidence.');if(!cancelled)timer=setTimeout(poll,2500);}}
    }
    timer=setTimeout(poll,750);
    return()=>{cancelled=true;clearTimeout(timer);};
  },[current?.id,running]);
  useEffect(()=>{
    if(!playing||!artifact)return;
    const timer=setInterval(()=>setFrameIndex(index=>index>=artifact.frames.length-1?0:index+1),1000/artifact.frequency);
    return()=>clearInterval(timer);
  },[playing,artifact]);

  function newScene(){persistDraft();selection.current++;currentId.current=undefined;localStorage.removeItem('studio.author.scene');setCurrent(undefined);setConversation([]);setArtifact(undefined);setObjects([]);setSelectedId(null);setTrajectoryRender(undefined);setConfig({...emptyConfig,provider:config.provider,builder:config.builder,embodiment:config.embodiment});setPrompt('');setError('');setNotice('');setPlaying(false);setFrameIndex(0);setEditing(false);}
  async function saveDraft(){
    const useCode=config.builder==='code'||isGeneralEmbodiment(config.embodiment);
    const compatibleParent=current&&((current.builder==='code')===useCode)&&(isGeneralEmbodiment(current.embodiment)===isGeneralEmbodiment(config.embodiment))?current:undefined;
    const draft=await api<AuthoredScene>('/scenes',{name:compatibleParent?config.name.trim()||'Untitled scene':prompt.trim().slice(0,48)||'Untitled scene',prompt:prompt.trim(),provider:config.provider,builder:useCode?'code':config.builder,embodiment:config.embodiment,task_id:useCode?null:(config.taskId||null),measurements:config.measurements,asset_ids:config.assetIds,image_ids:config.imageIds,selected_object_id:compatibleParent?selectedId:null,...(compatibleParent?{parent_id:compatibleParent.id}:{})});
    await acceptScene(draft);return draft;
  }
  async function send(){await perform('send',async()=>{
    if(!connection?.configured)throw new Error(connection?.message??'Check the author connection in settings.');
    if(prompt.trim().length<3)throw new Error('Describe what you want to build or change.');
    const draft=await saveDraft();
    const queued=await api<AuthoredScene>('/scenes/'+draft.id+'/generate',{});
    remember(queued);setCurrent(queued);setPrompt('');localStorage.removeItem(draftKey(draft.id));setConversation(previous=>[...previous.filter(item=>item.id!==queued.id),queued]);
  });}
  async function runCode(code:string){
    if(!current)return;
    await perform('run-code',async()=>{
      const next=await api<AuthoredScene>('/scenes/'+current.id+'/run-code',{code});
      await acceptScene(next,true);
      setNotice('Ran your Python/MJCF code live in MuJoCo.');
    });
  }
  async function cancel(){if(current)await perform('cancel',async()=>{const next=await api<AuthoredScene>('/scenes/'+current.id+'/cancel',{});setCurrent(next);remember(next);setConversation(previous=>previous.map(item=>item.id===next.id?next:item));});}
  async function upload(files:File[]){await perform('upload',async()=>{
    if(files.length+config.imageIds.length>(author?.max_images??4))throw new Error('Attach up to four photos.');
    for(const file of files){if(!['image/jpeg','image/png','image/webp'].includes(file.type)||file.size>(author?.max_image_bytes??8388608))throw new Error('Choose JPEG, PNG or WebP photos up to 8 MiB each.');}
    for(const file of files){const reference=await api<ReferenceImage>('/references',{name:file.name,data_url:await dataUrl(file)});setReferences(previous=>[reference,...previous]);setConfig(previous=>({...previous,imageIds:[...previous.imageIds,reference.id]}));}
  });}
  async function uploadMesh(file:File){await perform('mesh',async()=>{
    if(!file.name.toLowerCase().endsWith('.obj')||file.size>262144)throw new Error('Choose a geometry-only OBJ up to 256 KiB.');
    const asset=await api<SceneAsset>('/assets',{name:file.name,obj:await file.text()});setAssets(previous=>[asset,...previous]);setConfig(previous=>({...previous,assetIds:previous.assetIds.length<4?[...previous.assetIds,asset.id]:previous.assetIds}));
  });}
  async function template(useCode=true,overrideEmbodiment?:SceneEmbodiment){await perform('template',async()=>{
    const emb=overrideEmbodiment??config.embodiment;
    const b=useCode?'code':'mujoco';
    const scene=await api<AuthoredScene>('/scenes/template?task_id='+encodeURIComponent(useCode?'':config.taskId)+'&embodiment='+emb+'&builder='+b,{});
    await acceptScene(scene);setNotice('Live MuJoCo simulation built from code. Press Play or edit in the Code tab.');
  });}
  async function renderTrajectory(preset:'studio'|'warm_factory'|'cool_lab'|'randomized'='studio'){
    if(!current?.artifact_id)return;
    await perform('trajectory',async()=>{
      const res=await api<TrajectoryRenderResult>('/blender/render-trajectory',{
        artifact_id:current.artifact_id,
        cameras:['overview'],
        max_frames:6,
        width:480,
        height:360,
        samples:8,
        randomization:preset,
        seed:42,
        engine:'CYCLES',
      });
      setTrajectoryRender(res);
      setNotice(`Rendered ${res.frame_count} photoreal Blender Cycles frames (${preset}).`);
    });
  }
  async function editObject(id:string,changes:{position?:number[];size?:number[];color?:number[]}){if(!current)return;await perform('edit',async()=>{
    const next=await api<AuthoredScene>('/scenes/'+current.id+'/edit',{object_id:id,...changes});await acceptScene(next,true);setSelectedId(id);
  });}
  async function insertComponent(id:string){if(!current)return;await perform('component',async()=>{await acceptScene(await api<AuthoredScene>('/scenes/'+current.id+'/components',{component_id:id}),true);});}
  async function importPackage(file:File){await perform('import',async()=>{
    if(!file.name.toLowerCase().endsWith('.zip')||file.size>64*1024*1024)throw new Error('Choose a scene package ZIP up to 64 MiB.');
    const encoded=(await dataUrl(file)).split(',')[1];await acceptScene(await api<AuthoredScene>('/scenes/import',{data_base64:encoded}));
    const [images,meshes,knownTasks]=await Promise.all([api<ReferenceImage[]>('/references'),api<SceneAsset[]>('/assets'),api<TaskSpec[]>('/tasks')]);setReferences(images);setAssets(meshes);setTasks(knownTasks);setNotice('Package imported and simulation rebuilt. Blender source files remain archived in the package.');
  });}
  async function refreshConnection(){await perform('connection',async()=>setAuthor(await api<AuthorStatus>('/author/status?refresh=true')));}
  function startPlayback(){setEditing(false);if(artifact&&frameIndex===artifact.frames.length-1)setFrameIndex(0);setPlaying(previous=>!previous);}
  function startEditing(){setPlaying(false);setFrameIndex(0);setEditing(true);}
  return {author,scenes,current,conversation,references,tasks,assets,components,objects,config,prompt,artifact,selectedId,selected,busy,error,notice,loading,frameIndex,playing,editing,running,blocked,ready,connection,task,trajectoryRender,patchConfig,setPrompt,setSelectedId,setError,setNotice,setFrameIndex,setPlaying,setEditing,setTasks,perform,selectScene,acceptScene,newScene,saveDraft,send,runCode,cancel,upload,uploadMesh,template,renderTrajectory,editObject,insertComponent,importPackage,refreshConnection,startPlayback,startEditing};
}
export type SceneStudio=ReturnType<typeof useSceneStudio>;
