import {type RefObject, useEffect, useId, useRef, useState} from 'react';
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {TransformControls} from 'three/addons/controls/TransformControls.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {Maximize2, Layers, RotateCcw, Move, LockKeyhole, X} from 'lucide-react';
import {Switch} from './Studio';
import {landmarks,projectLabels} from './landmarks';
import type {Artifact,Frame} from './types';
import {trackedObject} from './recording';
import './viewport-editing.css';

let pandaVisuals:Promise<THREE.Group>|undefined;
function loadPandaVisuals(){
  if(!pandaVisuals)pandaVisuals=fetch('/api/robot-visuals/franka-panda-v1.glb').then(async response=>{
    if(!response.ok)throw new Error('Optional Panda CAD is unavailable.');
    return (await new GLTFLoader().parseAsync(await response.arrayBuffer(),'')).scene;
  }).catch(error=>{pandaVisuals=undefined;throw error;});
  return pandaVisuals;
}

export type EditableSceneObject = {
  id:string;
  label:string;
  kind:string;
  position:number[];
  size:number[];
  editable:boolean;
  geom_names:string[];
  color?:number[];
  position_axes?:number[];
  dimensions_editable?:boolean;
  constraints?:string[];
};

type ViewportProps = {
  frame?:Frame;
  artifact?:Artifact;
  sceneKey?:string;
  compact?:boolean;
  cameraRef?:RefObject<HTMLCanvasElement|null>;
  objects?:EditableSceneObject[];
  selectedObjectId?:string|null;
  onSelectObject?:(id:string|null)=>void;
  onMoveObject?:(id:string,position:number[])=>void;
  editing?:boolean;
  disabled?:boolean;
};

const isWorldScale=(embodiment?:string)=>embodiment==='code-world-v1'||embodiment==='unitree-g1-humanoid-v1'||embodiment==='unitree-go2-quadruped-v1'||embodiment==='franka-freeform-v1'||embodiment==='general-world-v1';
export default function Viewport({frame,artifact,cameraRef,sceneKey,compact=false,objects=[],selectedObjectId=null,onSelectObject,onMoveObject,editing=false,disabled=false}:ViewportProps) {
  const frames=artifact?.frames;
  const meshLibrary=artifact?.mesh_library;
  const track=trackedObject(artifact);
  const host=useRef<HTMLDivElement>(null);
  const update=useRef<(frame?:Frame)=>void>(()=>{});
  const syncEditing=useRef<()=>void>(()=>{});
  const reset=useRef<(top:boolean)=>void>(()=>{});
  const latest=useRef({objects,selectedObjectId,onSelectObject,onMoveObject,editing,disabled,meshLibrary,sceneKey});
  latest.current={objects,selectedObjectId,onSelectObject,onMoveObject,editing,disabled,meshLibrary,sceneKey};
  const [failure,setFailure]=useState('');
  const labels=useRef<HTMLDivElement>(null);
  const [view,setView]=useState<'orbit'|'top'|'robot'>('orbit');
  const [panel,setPanel]=useState(false);
  const [layers,setLayers]=useState({grid:true,labels:true,path:true,shadows:true});
  const display=useRef({layers,panel,frames,cameraRef,track});
  display.current={layers,panel,frames,cameraRef,track};
  const redraw=useRef(true);
  const robotView=view==='robot';
  // Robot view: look through the scene's `robot_view` camera (the robot's own eyes) instead of the free camera.

  const robotViewOn=useRef(false);
  const robotCamera=frame?.cameras?.robot_view;
  robotViewOn.current=robotView&&!editing;
  useEffect(()=>{if(editing||!robotCamera)setView(v=>v==='robot'?'orbit':v);},[editing,!!robotCamera]);
  useEffect(()=>{setView('orbit');},[sceneKey]);
  useEffect(()=>{redraw.current=true;},[view,panel,layers,frames,cameraRef,track]);
  const [dragging,setDragging]=useState(false);
  const instructionsId=useId();
  const selected=objects.find(object=>object.id===selectedObjectId);

  useEffect(()=>{
    const el=host.current!;
    let renderer:THREE.WebGLRenderer;
    try {renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});} catch {setFailure('WebGL is unavailable. Recorded states and judge evidence are still accessible.');return;}
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,1.5));
    renderer.shadowMap.enabled=true;
    renderer.shadowMap.type=THREE.PCFSoftShadowMap;
    renderer.setClearColor(getComputedStyle(el).getPropertyValue('--viewport-background').trim()||'#16171b');
    renderer.outputColorSpace=THREE.SRGBColorSpace;
    renderer.domElement.tabIndex=0;
    el.appendChild(renderer.domElement);
    const scene=new THREE.Scene();
    const camera=new THREE.PerspectiveCamera(42,1,.01,80);
    camera.up.set(0,0,1);
    camera.position.set(1.03,-1.28,.99);
    const controls=new OrbitControls(camera,renderer.domElement);
    controls.target.set(0,0,.15);controls.enableDamping=true;controls.minDistance=.4;controls.maxDistance=18;controls.maxPolarAngle=Math.PI*.49;
    scene.add(new THREE.HemisphereLight(0xeef4ff,0x273440,2.2));
    const light=new THREE.DirectionalLight(0xfff6e4,2.8);light.position.set(-1.8,-2.4,4.8);light.castShadow=true;
    light.shadow.mapSize.set(2048,2048);light.shadow.camera.left=-4.5;light.shadow.camera.right=4.5;light.shadow.camera.top=4.5;light.shadow.camera.bottom=-4.5;light.shadow.normalBias=.004;scene.add(light);
    const rim=new THREE.DirectionalLight(0x9bc2ff,1.0);rim.position.set(2.5,2.5,2.8);scene.add(rim);
    const grid=new THREE.GridHelper(10,100,0x505365,0x2e303a);grid.rotation.x=Math.PI/2;grid.position.z=-.073;scene.add(grid);
    const trace=new THREE.Line(new THREE.BufferGeometry(),new THREE.LineDashedMaterial({color:0xb3b9ff,dashSize:.018,gapSize:.009,transparent:true,opacity:.78,depthTest:false}));
    trace.renderOrder=5;
    scene.add(trace);
    controls.addEventListener('change',()=>{redraw.current=true;});
    controls.addEventListener('start',()=>setView(v=>v==='top'?'orbit':v));
    let lastFramedKey:string|undefined;
    let frameBounds=new THREE.Box3();
    const meshes=new Map<string,THREE.Mesh>();
    const signatures=new Map<string,string>();
    let disposed=false;
    let requestedPanda=false;
    let pendingPanda:THREE.Group|undefined;
    let robotRoot:THREE.Group|undefined;
    let lastFrame:Frame|undefined;
    let freeView:{position:THREE.Vector3;quaternion:THREE.Quaternion;target:THREE.Vector3;fov:number;near:number}|undefined;
    const robotNodes:{node:THREE.Object3D;relative:THREE.Matrix4;anchorOffset:number}[]=[];
    const robotPickMeshes:THREE.Mesh[]=[];
    const installPanda=()=>{
      if(!pendingPanda||robotRoot)return;
      robotRoot=pendingPanda.clone(true);pendingPanda=undefined;
      robotRoot.traverse(object=>{
        if(object instanceof THREE.Mesh){
          object.geometry=object.geometry.clone();
          object.material=Array.isArray(object.material)?object.material.map(material=>material.clone()):object.material.clone();
          object.castShadow=true;object.receiveShadow=true;robotPickMeshes.push(object);
        }
      });
      for(const node of robotRoot.children){
        node.updateMatrix();
        robotNodes.push({node,relative:node.matrix.clone(),anchorOffset:Number(node.userData.anchor_offset)});
        node.matrixAutoUpdate=false;
      }
      scene.add(robotRoot);
    };
    const robotAnchorMatrix=new THREE.Matrix4();
    const syncRobot=(next?:Frame)=>{
      const hidden=new Set<string>();
      if(!robotRoot)return hidden;
      const metadata=robotRoot.userData;
      const robotFrame=next as (Frame&{robot_asset_commit?:string})|undefined;
      const anchors=next?.geoms.filter(geom=>/^panda_geom_\d+$/.test(geom.name)).sort((a,b)=>Number(a.name.slice(11))-Number(b.name.slice(11)))??[];
      const first=anchors.length?Number(anchors[0].name.slice(11)):0;
      const offsets=metadata.collision_offsets as number[]|undefined;
      const matches=next?.embodiment==='franka-panda-v1'&&robotFrame?.robot_asset_commit===metadata.robot_asset_commit&&offsets?.length===anchors.length&&anchors.every((geom,index)=>Number(geom.name.slice(11))-first===offsets[index]);
      robotRoot.visible=!!matches;
      if(!matches)return hidden;
      const byName=new Map(anchors.map(geom=>[geom.name,geom]));
      for(const {node,relative,anchorOffset} of robotNodes){
        const geom=byName.get('panda_geom_'+(first+anchorOffset));
        if(!geom){robotRoot.visible=false;return hidden;}
        const m=geom.matrix,p=geom.position;
        robotAnchorMatrix.set(m[0],m[1],m[2],p[0],m[3],m[4],m[5],p[1],m[6],m[7],m[8],p[2],0,0,0,1);
        node.matrix.multiplyMatrices(robotAnchorMatrix,relative);node.matrixWorldNeedsUpdate=true;
      }
      anchors.forEach(geom=>hidden.add(geom.name));
      return hidden;
    };
    const disposeMesh=(mesh:THREE.Mesh)=>{
      scene.remove(mesh);
      mesh.traverse(obj=>{if(obj instanceof THREE.Mesh||obj instanceof THREE.LineSegments){obj.geometry.dispose();const materials=Array.isArray(obj.material)?obj.material:[obj.material];materials.forEach(m=>m.dispose());}});
    };
    const matrix=new THREE.Matrix4();

    // The gizmo moves an anchor. Mapped geoms retain their relative offsets, so a
    // multipart assembly and its collider outlines move as one scene object.
    const anchor=new THREE.Object3D();scene.add(anchor);
    const transform=new TransformControls(camera,renderer.domElement);
    transform.addEventListener('change',()=>{redraw.current=true;});
    transform.setMode('translate');transform.setSpace('world');transform.setSize(.8);
    const transformHelper=transform.getHelper();scene.add(transformHelper);
    const selectionBox=new THREE.Box3();
    const outline=new THREE.Box3Helper(selectionBox,0xa7bfff);
    const outlineMaterials=Array.isArray(outline.material)?outline.material:[outline.material];
    outlineMaterials.forEach(material=>{material.depthTest=false;material.transparent=true;material.opacity=.95;});
    outline.renderOrder=1000;outline.visible=false;scene.add(outline);
    type Drag={id:string;start:THREE.Vector3;positions:Map<string,THREE.Vector3>;axes:number[]};
    let drag:Drag|null=null;
    let pointerStart:{x:number;y:number;transformed:boolean}|null=null;

    const selectedObject=()=>latest.current.objects.find(object=>object.id===latest.current.selectedObjectId);
    const updateOutline=()=>{
      const object=selectedObject();
      selectionBox.makeEmpty();
      if(latest.current.editing&&object){
        for(const name of object.geom_names){const mesh=meshes.get(name);if(mesh){mesh.updateWorldMatrix(true,false);selectionBox.expandByObject(mesh);}}
      }
      outline.visible=!selectionBox.isEmpty();
      if(outline.visible){selectionBox.expandByScalar(.003);outline.updateMatrixWorld(true);}
    };
    const restoreDrag=()=>{
      if(!drag)return;
      for(const [name,position] of drag.positions)meshes.get(name)?.position.copy(position);
      anchor.position.copy(drag.start);
      drag=null;setDragging(false);updateOutline();
    };
    const cancelDrag=()=>{
      restoreDrag();
      // Clear the library's gesture state as well, so Escape cannot commit on
      // the subsequent physical pointer-up.
      if(transform.dragging)transform.pointerUp(null);
      controls.enabled=true;
    };
    const syncSelection=()=>{
      const config=latest.current;
      const object=selectedObject();
      renderer.domElement.setAttribute('aria-label',config.editing?'3D scene editor. Select an object and drag its colored axes to move it. Press Escape to cancel a move.':'Interactive 3D replay of recorded MuJoCo geometry');
      if(drag)return;
      const axes=object?.position_axes??[0,1,2];
      transform.showX=axes.includes(0);transform.showY=axes.includes(1);transform.showZ=axes.includes(2);
      const canMove=config.editing&&!config.disabled&&object?.editable&&axes.length>0&&!!config.onMoveObject&&object.geom_names.some(name=>meshes.has(name));
      transform.enabled=!!canMove;
      if(canMove&&object){anchor.position.fromArray(object.position);anchor.updateMatrixWorld(true);transform.attach(anchor);}
      else transform.detach();
      renderer.domElement.style.cursor=config.editing&&!config.disabled?'crosshair':'grab';
      updateOutline();
    };
    syncEditing.current=()=>{redraw.current=true;cancelDrag();syncSelection();};

    transform.addEventListener('dragging-changed',event=>{controls.enabled=!event.value;});
    transform.addEventListener('mouseDown',()=>{
      const config=latest.current;
      const object=selectedObject();
      if(!object?.editable||!config.editing||config.disabled)return;
      drag={id:object.id,start:new THREE.Vector3().fromArray(object.position),positions:new Map(),axes:object.position_axes??[0,1,2]};
      for(const name of object.geom_names){const mesh=meshes.get(name);if(mesh)drag.positions.set(name,mesh.position.clone());}
      if(pointerStart)pointerStart.transformed=true;
      setDragging(true);
    });
    transform.addEventListener('objectChange',()=>{
      if(!drag)return;
      // Axis permissions also apply to the gizmo's center/plane handles.
      for(let axis=0;axis<3;axis++)if(!drag.axes.includes(axis))anchor.position.setComponent(axis,drag.start.getComponent(axis));
      const delta=anchor.position.clone().sub(drag.start);
      for(const [name,position] of drag.positions)meshes.get(name)?.position.copy(position).add(delta);
      updateOutline();
    });
    transform.addEventListener('mouseUp',()=>{
      if(!drag)return;
      const {id,start}=drag;
      const position=anchor.position.toArray();
      const changed=anchor.position.distanceToSquared(start)>1e-10;
      const config=latest.current;
      // Only validated frame data is persistent. A failed or cancelled backend
      // update cannot leave the viewport displaying an unsaved position.
      restoreDrag();
      if(changed&&position.every(Number.isFinite)&&config.editing&&!config.disabled&&config.selectedObjectId===id)config.onMoveObject?.(id,position);
    });

    const raycaster=new THREE.Raycaster();
    const pointer=new THREE.Vector2();
    const pointerDown=(event:PointerEvent)=>{
      if(event.button!==0)return;
      renderer.domElement.focus({preventScroll:true});
      pointerStart={x:event.clientX,y:event.clientY,transformed:transform.dragging};
    };
    const pointerUp=(event:PointerEvent)=>{
      const start=pointerStart;pointerStart=null;
      const config=latest.current;
      if(event.button!==0||!start||start.transformed||!config.editing||config.disabled||Math.hypot(event.clientX-start.x,event.clientY-start.y)>5)return;
      const bounds=renderer.domElement.getBoundingClientRect();
      if(!bounds.width||!bounds.height)return;
      pointer.set((event.clientX-bounds.left)/bounds.width*2-1,-(event.clientY-bounds.top)/bounds.height*2+1);
      raycaster.setFromCamera(pointer,camera);
      const hit=raycaster.intersectObjects([...meshes.values(),...(robotRoot?.visible?robotPickMeshes:[])],false)[0];
      const hitName=hit&&[...meshes].find(([,mesh])=>mesh===hit.object)?.[0];
      config.onSelectObject?.(hitName?config.objects.find(object=>object.geom_names.includes(hitName))?.id??null:null);
    };
    const pointerCancel=()=>{pointerStart=null;cancelDrag();syncSelection();};
    const keyDown=(event:KeyboardEvent)=>{
      if(event.key==='Escape'&&latest.current.editing){event.preventDefault();if(drag){cancelDrag();syncSelection();}else latest.current.onSelectObject?.(null);}
    };
    renderer.domElement.addEventListener('pointerdown',pointerDown);
    renderer.domElement.addEventListener('pointerup',pointerUp);
    renderer.domElement.addEventListener('pointercancel',pointerCancel);
    renderer.domElement.addEventListener('keydown',keyDown);
    window.addEventListener('blur',pointerCancel);

    // A portrait panel has less horizontal field of view. Keep the target
    // centered as the window or inspector changes the aspect ratio.
    const fit=(aspect:number)=>Math.max(1,(isWorldScale(lastFrame?.embodiment)?.86:1.22)/aspect);
    const fitCamera=()=>{
      camera.position.sub(controls.target).multiplyScalar(fit(camera.aspect)).add(controls.target);
      controls.update();
    };
    const frameCamera=(top:boolean)=>{
      const worldScale=isWorldScale(lastFrame?.embodiment);
      if(worldScale&&!frameBounds.isEmpty()){
        const center=new THREE.Vector3();
        const size=new THREE.Vector3();
        frameBounds.getCenter(center);
        frameBounds.getSize(size);
        const radius=Math.max(0.75,size.length()*0.55);
        const dist=Math.min(10,Math.max(1.85,radius*1.75));
        if(top){
          camera.position.set(center.x,center.y-0.01,center.z+dist*1.12);
        }else{
          camera.position.set(center.x-dist*0.52,center.y-dist*0.88,Math.max(0.95,center.z+dist*0.48));
        }
        controls.target.copy(center);
        fitCamera();
        return;
      }
      if(worldScale){
        camera.position.set(...(top?[0.2,-.001,4.2]:[-1.4,-2.4,1.65]) as [number,number,number]);
        controls.target.set(0.2,0,0.65);
      }else{
        camera.position.set(...(top?[0,-.001,1.85]:[1.03,-1.28,.99]) as [number,number,number]);
        controls.target.set(0,0,.15);
      }
      fitCamera();
    };

    update.current=(next)=>{
      redraw.current=true;
      cancelDrag();
      lastFrame=next;
      const worldScale=isWorldScale(next?.embodiment);
      grid.position.z=worldScale?0:-.073;
      if(next?.embodiment==='franka-panda-v1'&&!requestedPanda){
        requestedPanda=true;
        loadPandaVisuals().then(group=>{if(!disposed)pendingPanda=group;}).catch(()=>{});
      }
      const hiddenRobotGeoms=syncRobot(next);
      const visible=new Set(next?.geoms.filter(geom=>geom.color[3]>0&&!hiddenRobotGeoms.has(geom.name)).map(geom=>geom.name)||[]);
      for(const [name,mesh] of meshes){if(!visible.has(name)){disposeMesh(mesh);meshes.delete(name);signatures.delete(name);}}
      const lib=latest.current.meshLibrary;
      if(next)for(const geom of next.geoms){
        if(geom.color[3]===0||hiddenRobotGeoms.has(geom.name))continue;
        let mesh=meshes.get(geom.name);
        const libMesh=geom.mesh_id?lib?.[geom.mesh_id]:undefined;
        const mVerts=geom.mesh_vertices??libMesh?.vertices;
        const mFaces=geom.mesh_faces??libMesh?.faces;
        const signature=geom.mesh_id?JSON.stringify([geom.type,geom.mesh_id,geom.color]):JSON.stringify([geom.type,geom.size,geom.color,mVerts,mFaces]);
        if(mesh&&signatures.get(geom.name)!==signature){disposeMesh(mesh);meshes.delete(geom.name);mesh=undefined;}
        if(!mesh){
          let shape:THREE.BufferGeometry;
          if(geom.type==='mesh'&&mVerts&&mFaces&&mFaces.length){shape=new THREE.BufferGeometry();shape.setAttribute('position',new THREE.Float32BufferAttribute(mVerts.flat(),3));shape.setIndex(mFaces.flat());shape.computeVertexNormals();}
          else if(geom.type==='sphere')shape=new THREE.SphereGeometry(Math.max(0.002,geom.size[0]),20,12);
          else if(geom.type==='capsule')shape=new THREE.CapsuleGeometry(Math.max(0.002,geom.size[0]),Math.max(0.002,geom.size[1]*2),6,16).rotateX(Math.PI/2);
          else shape=geom.type==='cylinder'?new THREE.CylinderGeometry(Math.max(0.002,geom.size[0]),Math.max(0.002,geom.size[0]),Math.max(0.002,geom.size[1]*2),24).rotateX(Math.PI/2):new THREE.BoxGeometry(...geom.size.map(n=>Math.max(0.004,n*2)) as [number,number,number]);
          const material=new THREE.MeshStandardMaterial({color:new THREE.Color(...geom.color.slice(0,3) as [number,number,number]),opacity:geom.color[3]??1,transparent:(geom.color[3]??1)<1,roughness:.52,metalness:geom.name.includes('rail')||geom.name==='shaft'||geom.type==='mesh'?.28:.12});
          mesh=new THREE.Mesh(shape,material);mesh.castShadow=true;mesh.receiveShadow=true;meshes.set(geom.name,mesh);scene.add(mesh);
          signatures.set(geom.name,signature);
          if(geom.name==='block'||geom.name.startsWith('object_')){
            const edges=new THREE.LineSegments(new THREE.EdgesGeometry(shape),new THREE.LineBasicMaterial({color:0xffbe78,transparent:true,opacity:.6}));mesh.add(edges);
          }
        }
        mesh.position.fromArray(geom.position);
        const m=geom.matrix;
        matrix.set(m[0],m[1],m[2],0,m[3],m[4],m[5],0,m[6],m[7],m[8],0,0,0,0,1);
        mesh.quaternion.setFromRotationMatrix(matrix);
      }
      const key=(latest.current.sceneKey??'')+':'+(next?.embodiment??'');
      if(next&&lastFramedKey!==key&&meshes.size>0){
        lastFramedKey=key;
        frameBounds.makeEmpty();
        for(const [name,m] of meshes){
          if(name.includes('wall')||name.includes('floor'))continue;
          m.updateWorldMatrix(true,false);
          frameBounds.expandByObject(m);
        }
        if(frameBounds.isEmpty()){
          for(const m of meshes.values()){m.updateWorldMatrix(true,false);frameBounds.expandByObject(m);}
        }
        frameCamera(false);
      }
      syncSelection();
    };
    reset.current=(top)=>{
      if(freeView){
        camera.fov=freeView.fov;camera.near=freeView.near;camera.updateProjectionMatrix();
        freeView=undefined;controls.enabled=true;
      }
      frameCamera(top);
      redraw.current=true;
    };
    const resize=new ResizeObserver(()=>{
      const {width,height}=el.getBoundingClientRect();
      if(!width||!height)return;
      redraw.current=true;
      renderer.setSize(width,height);
      const change=fit(width/height)/fit(camera.aspect);
      const position=freeView?.position??camera.position;
      const target=freeView?.target??controls.target;
      position.sub(target).multiplyScalar(change).add(target);
      camera.aspect=width/height;
      camera.updateProjectionMatrix();
    });
    resize.observe(el);
    const preview=new THREE.PerspectiveCamera(45,16/9,.005,80);
    function pose(cam:THREE.PerspectiveCamera,eye:NonNullable<Frame['cameras']>[string]){
      cam.position.fromArray(eye.position);
      const m=eye.matrix;
      matrix.set(m[0],m[1],m[2],0,m[3],m[4],m[5],0,m[6],m[7],m[8],0,0,0,0,1);
      cam.quaternion.setFromRotationMatrix(matrix);
      if(cam.fov!==eye.fovy||cam.near!==.005){cam.fov=eye.fovy;cam.near=.005;cam.updateProjectionMatrix();}
    }
    let animation=0;
    let lastRecording:Frame[]|undefined;
    let feed:HTMLCanvasElement|null=null;
    const draw=()=>{
      animation=requestAnimationFrame(draw);
      if(pendingPanda&&!drag){installPanda();update.current(lastFrame);}
      const robot=lastFrame?.cameras?.robot_view;
      const eye=robotViewOn.current?robot:undefined;
      const {layers,panel,frames,cameraRef,track}=display.current;
      if(!eye&&!freeView)controls.update();
      if(!redraw.current&&feed===(cameraRef?.current??null))return;
      redraw.current=false;
      if(frames!==lastRecording){
        lastRecording=frames;
        const path=frames&&track?frames.map(f=>f.objects?.[track]?.position):[];
        // Never interpolate missing samples into a measured trajectory.
        const points=path.every(p=>p!=null)?path.map(p=>new THREE.Vector3().fromArray(p!)):[];
        trace.geometry.dispose();
        trace.geometry=new THREE.BufferGeometry().setFromPoints(points);
        if(points.length)trace.computeLineDistances();
      }
      if(eye){
        if(!freeView){freeView={position:camera.position.clone(),quaternion:camera.quaternion.clone(),target:controls.target.clone(),fov:camera.fov,near:camera.near};controls.enabled=false;}
        pose(camera,eye);
      }else{
        if(freeView){camera.position.copy(freeView.position);camera.quaternion.copy(freeView.quaternion);controls.target.copy(freeView.target);camera.fov=freeView.fov;camera.near=freeView.near;camera.updateProjectionMatrix();controls.enabled=true;freeView=undefined;}
      }
      grid.visible=trace.visible=false;
      light.castShadow=layers.shadows;
      // Render the secondary feed into this WebGL context before the main
      // pass. It shares the scene and CAD resources, without another GPU loop.
      feed=cameraRef?.current??null;
      if(feed&&robot){
        pose(preview,robot);
        const {width,height}=renderer.domElement;
        const scale=Math.min(1,width/feed.width,height/feed.height);
        const w=Math.floor(feed.width*scale),h=Math.floor(feed.height*scale);
        const ratio=renderer.getPixelRatio();
        renderer.setViewport(0,0,w/ratio,h/ratio);
        renderer.render(scene,preview);
        feed.getContext('2d')?.drawImage(renderer.domElement,0,height-h,w,h,0,0,feed.width,feed.height);
        renderer.setViewport(0,0,width/ratio,height/ratio);
      }
      grid.visible=layers.grid&&!eye;
      trace.visible=layers.path&&!eye&&!!frames?.length&&!latest.current.editing;
      renderer.render(scene,camera);
      if(labels.current&&layers.labels&&!eye&&!latest.current.editing)projectLabels(labels.current,camera,landmarks(lastFrame),panel);

    };draw();
    update.current(frame);
    return ()=>{
      disposed=true;
      cancelAnimationFrame(animation);resize.disconnect();
      renderer.domElement.removeEventListener('pointerdown',pointerDown);
      renderer.domElement.removeEventListener('pointerup',pointerUp);
      renderer.domElement.removeEventListener('pointercancel',pointerCancel);
      renderer.domElement.removeEventListener('keydown',keyDown);
      window.removeEventListener('blur',pointerCancel);
      controls.dispose();scene.remove(transformHelper);transform.dispose();
      scene.traverse(obj=>{if(obj instanceof THREE.Mesh||obj instanceof THREE.LineSegments){obj.geometry.dispose();const materials=Array.isArray(obj.material)?obj.material:[obj.material];materials.forEach(m=>m.dispose());}});
      trace.geometry.dispose();trace.material.dispose();
      renderer.dispose();renderer.domElement.remove();update.current=()=>{};syncEditing.current=()=>{};reset.current=()=>{};
    };
  },[]);
  useEffect(()=>update.current(frame),[frame,meshLibrary,sceneKey]);
  useEffect(()=>syncEditing.current(),[objects,selectedObjectId,editing,disabled]);

  const points=landmarks(frame);
  const showLabels=!editing&&!robotView&&layers.labels;
  return <div className={'viewport '+(compact?'compact ':'')+(editing?'viewport-editing ':'')+(dragging?'viewport-dragging':'')}>
    <div ref={host} className="canvas-host" aria-label={editing?'Interactive 3D scene editor':'Interactive 3D replay of recorded MuJoCo geometry'} aria-describedby={editing?instructionsId:undefined}/>
    {failure&&<div className="viewport-error">{failure}</div>}
    {showLabels&&<div className="landmarks" aria-hidden="true" ref={labels}>{points.map((p,i)=><span key={i} style={{color:p.color}}><i/>{p.name}</span>)}</div>}
    <div className="viewport-top">
      <Switch label="Camera" value={view} onChange={id=>{setView(id);if(id!=='robot')reset.current(id==='top');}}
        options={robotCamera&&!editing?[['orbit','Overview'],['top','Top'],['robot','Robot view']]:[['orbit','Overview'],['top','Top']]}/>
      <button className="layer-toggle" aria-expanded={panel} onClick={()=>setPanel(!panel)}><Layers size={14}/>Layers</button>
    </div>
    {panel&&<div className="layers" onKeyDown={e=>{if(e.key==='Escape')setPanel(false);}}>
      <div className="between"><strong>Scene layers</strong><button aria-label="Close layers" onClick={()=>setPanel(false)}><X size={14}/></button></div>
      {(['grid','labels','path','shadows'] as const).map(id=>{
        if((id==='path'&&(!frames?.length||!track))||(id==='labels'&&!points.length))return null;
        const disabled=(robotView&&id!=='shadows')||(editing&&(id==='path'||id==='labels'));
        return <label key={id}><input type="checkbox" checked={layers[id]&&!disabled} disabled={disabled} onChange={()=>setLayers({...layers,[id]:!layers[id]})}/>{{grid:'Grid · 10 cm',labels:'Labels',path:'Object path',shadows:'Shadows'}[id]}</label>;
      })}
    </div>}
    {editing&&selected&&<div className="viewport-selection" aria-live="polite">{selected.editable?<Move size={13}/>:<LockKeyhole size={13}/>}<strong>{selected.label}</strong><span>{disabled?'Updating scene…':dragging?'Release to apply':selected.editable?'Drag an axis to move':'Fixed object'}</span></div>}
    <div className="viewport-bottom">
      <span className="orbit-hint" id={instructionsId}>{editing?'Select · Drag axes · Esc cancels':robotView?'Recorded camera pose':'Drag to orbit · Scroll to zoom'}</span>
      <div className="view-buttons">
        <button title="Reset view" aria-label="Reset view" onClick={()=>{setView('orbit');reset.current(false);}}><RotateCcw size={15}/></button>
        <button title="Fullscreen" aria-label="Fullscreen" onClick={()=>document.fullscreenElement?document.exitFullscreen():host.current?.parentElement?.requestFullscreen().catch(()=>{})}><Maximize2 size={15}/></button>
      </div>
    </div>
  </div>;
}
