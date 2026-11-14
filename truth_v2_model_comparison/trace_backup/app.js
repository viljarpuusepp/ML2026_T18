(function(){'use strict';const $=id=>document.getElementById(id);let points=[],stops=[],movementLayer=null,stopLayer=null,routeLayer=null,radiusLayer=null,radiusRenderer=null,cellAreas=[],map=null,request=null,fallbackRoutes=[],calculatedRouteMode=null,calculatedRouteDistanceM=null,importedTrajectory=[],importedTrajectoryLayer=null,geoRun=null,geoLast=0;const placeCache=new Map();let referenceJumps=[],fullOriginalJumps=[],referenceCandidates=[],referencePosition=0,referenceSource=null,referenceIndex=null,referenceName='',referencePreference='predecessors',referenceRequest=0;const referenceActive=()=>$('jumpSequence').value!=='retained';const activeReferenceJumps=()=>$('jumpSequence').value==='original'?fullOriginalJumps:referenceJumps;let inspectMode=false,markedJumps=new Map(),additionalJumps=new Map(),markedPoints=new Map(),lastBulkMarks=[],pointMarkLayer=null,pointSelectionActive=false,selectedJump=null,jumpCandidates=[],candidatePosition=0,fallbackProject=null,fallbackSVG=null,fallbackBounds=null,currentFileName='';const fmtTime=t=>new Date(t).toISOString().replace('T',' ').slice(0,16)+' UTC';const showError=s=>{$('error').textContent=s;$('error').classList.toggle('hidden',!s);};
let baseLayer=null,movementColor=$('movementColor').value,routeColor=$('routeColor').value,viewMode=$('viewMode').value,arcStart=$('arcStart').value,arcEnd=$('arcEnd').value;let mapStyleVersion=0,mapLibreLoad=null,freeMapAttribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a> &copy; <a href="https://openfreemap.org/">OpenFreeMap</a>';
function addScript(url){return new Promise((resolve,reject)=>{let script=document.createElement('script');script.src=url;script.onload=resolve;script.onerror=()=>reject(Error('Map renderer could not be loaded'));document.head.append(script);});}
function loadMapLibre(){if(!mapLibreLoad){mapLibreLoad=(async()=>{if(typeof maplibregl==='undefined'){let css=document.createElement('link');css.rel='stylesheet';css.href='https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css';document.head.append(css);await addScript('https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js');}if(!L.maplibreGL)await addScript('https://unpkg.com/@maplibre/maplibre-gl-leaflet@0.0.22/leaflet-maplibre-gl.js');if(!L.maplibreGL)throw Error('Map renderer is unavailable');})().catch(err=>{mapLibreLoad=null;throw err;});}return mapLibreLoad;}
function recolorDarkStyle(style){if(!style||!Array.isArray(style.layers))throw Error('Invalid dark map style');for(let layer of style.layers){if(layer.type==='background'){layer.paint=layer.paint||{};layer.paint['background-color']='#090a0a';}if(layer['source-layer']==='water'&&layer.type==='fill'){layer.paint=layer.paint||{};layer.paint['fill-color']='#27343c';}if(layer['source-layer']==='waterway'&&layer.type==='line'){layer.paint=layer.paint||{};layer.paint['line-color']='#27343c';}if(layer.type==='symbol'&&/country|place|city|town/i.test(layer.id||'')){layer.paint=layer.paint||{};layer.paint['text-color']='#91a5ae';layer.paint['text-halo-color']='#090a0a';}}return style;}
function addEsriBasemap(type){baseLayer=L.tileLayer(`https://server.arcgisonline.com/ArcGIS/rest/services/${type}/MapServer/tile/{z}/{y}/{x}`,{maxZoom:19,attribution:'Tiles &copy; Esri, HERE, Garmin, USGS, and the GIS User Community'}).addTo(map);if(baseLayer.bringToBack)baseLayer.bringToBack();}
async function setMapType(){let token=++mapStyleVersion,type=$('mapType').value,dark=type==='Canvas/World_Dark_Gray_Base',status=$('basemapStatus');$('map').style.background=dark?'#090a0a':'#e2e8df';status.textContent='';if(!map){drawFallback();return;}if(baseLayer){map.removeLayer(baseLayer);baseLayer=null;}if(map.attributionControl)map.attributionControl.removeAttribution(freeMapAttribution);let allowed=['World_Street_Map','World_Topo_Map','World_Imagery','Canvas/World_Dark_Gray_Base','Canvas/World_Light_Gray_Base'];if(!allowed.includes(type))type=allowed[0];if(!dark){addEsriBasemap(type);return;}status.textContent='Loading dark map...';try{let [_,response]=await Promise.all([loadMapLibre(),fetch('https://tiles.openfreemap.org/styles/dark')]);if(!response.ok)throw Error(`Map style returned ${response.status}`);let style=recolorDarkStyle(await response.json());if(token!==mapStyleVersion)return;let layer=L.maplibreGL({style,interactive:false,attribution:freeMapAttribution});try{layer.addTo(map);}catch(err){try{map.removeLayer(layer);}catch(_){}throw err;}baseLayer=layer;if(map.attributionControl)map.attributionControl.addAttribution(freeMapAttribution);let vectorMap=layer.getMaplibreMap&&layer.getMaplibreMap();if(vectorMap){vectorMap.on('load',()=>{if(token===mapStyleVersion)status.textContent='';});vectorMap.on('error',()=>{if(token===mapStyleVersion)status.textContent='Dark map service reported an error; check your connection.';});}else status.textContent='';}catch(err){if(token!==mapStyleVersion)return;addEsriBasemap('Canvas/World_Dark_Gray_Base');status.textContent='Dark vector map unavailable; showing Esri dark gray.';}}
if(typeof L!=='undefined'){map=L.map('map',{zoomControl:false}).setView([49,15],5);L.control.zoom({position:'bottomright'}).addTo(map);setMapType();}else {let note=document.createElement('div');note.className='offline-note';note.textContent='Basemap unavailable ? showing trajectory only';document.querySelector('.map-wrap').append(note);$('map').style.background=$('mapType').value==='Canvas/World_Dark_Gray_Base'?'#090a0a':'#e2e8df';}
let timeFilterFrom=null,timeFilterTo=null;
// Missing or invalid radiuses are unknown, not non-overlap.
function jumpRadiusOverlap(a,b){
 function suppliedRadius(point){let raw=String(point?.radiusRaw??'').trim();if(!raw)return NaN;if(/^[+-]?(?:\d+(?:,\d*)?|,\d+)(?:[eE][+-]?\d+)?$/.test(raw))raw=raw.replace(',','.');let value=Number(raw);return Number.isFinite(value)&&value>=0?value:NaN;}
 let ra=suppliedRadius(a),rb=suppliedRadius(b);if(!Number.isFinite(ra)||!Number.isFinite(rb)||!a.validCoord||!b.validCoord)return 'unknown';
 return TrajectoryCore.meters(a,b)<=ra+rb?'overlap':'separate';
}
function radiusOverlapHidden(a,b){let mode=$('radiusOverlapFilter').value;return mode!=='all'&&jumpRadiusOverlap(a,b)!==mode;}
// Date.parse stores milliseconds. Preserve up to nine fractional digits so a
// jump close to the one-second boundary is classified accurately.
function pointTimestampNanoseconds(point){
 if(!Number.isFinite(point.time)||!Number.isInteger(point.time))return null;
 let raw=String(point.rawTime||'').trim(),m=raw.match(/(?:T|\s)\d{2}:\d{2}:\d{2}(?:\.(\d{1,9}))?(?:Z|[+-]\d{2}:?\d{2})?$/i);
 if(!m)return null;
 let fraction=(m[1]||'').padEnd(9,'0');
 return BigInt(point.time)*1000000n+BigInt(fraction.slice(3)||'0');
}
function shortJumpHidden(a,b){
 if(!$('shortJumpOnly').checked)return false;
 let first=pointTimestampNanoseconds(a),last=pointTimestampNanoseconds(b);
 if(first===null||last===null)return true;
 let difference=last-first;return difference<0n||difference>=1000000000n;
}
function jumpHidden(valid,i){let raw=$('maxJumpKm').value.trim(),limit=Number(raw),a=valid[i-1].time,b=valid[i].time,timeActive=timeFilterFrom!==null||timeFilterTo!==null;return shortJumpHidden(valid[i-1],valid[i])||radiusOverlapHidden(valid[i-1],valid[i])||($('hideMarkedJumps').checked&&(markedJumps.has(i)||markedPoints.has(valid[i].sourceRecord)))||(raw!==''&&Number.isFinite(limit)&&limit>=0&&TrajectoryCore.meters(valid[i-1],valid[i])<limit*1000)||(timeActive&&(!Number.isFinite(a)||!Number.isFinite(b)||(timeFilterFrom!==null&&(a<timeFilterFrom||b<timeFilterFrom))||(timeFilterTo!==null&&(a>timeFilterTo||b>timeFilterTo))));}
let rangeStart=null,rangeSpan=0;
function formatSlicerTime(value){return new Date(value).toISOString().replace('T',' ').replace('Z',' UTC');}
function initTimeSlicer(valid){let times=valid.map(p=>p.time).filter(Number.isFinite);timeFilterFrom=null;timeFilterTo=null;rangeStart=null;rangeSpan=0;if(!times.length){for(let id of ['timeFrom','timeTo','clearTime','timeBack','timeForward'])$(id).disabled=true;$('timeFromValue').textContent='No valid timestamps';$('timeToValue').textContent='No valid timestamps';$('timeFilterStatus').textContent='No valid timestamps available.';return;}rangeStart=times.reduce((a,b)=>Math.min(a,b));let end=times.reduce((a,b)=>Math.max(a,b));rangeSpan=end-rangeStart;for(let id of ['timeFrom','timeTo']){let control=$(id);control.min='0';control.max=String(rangeSpan||1);control.disabled=rangeSpan===0;}$('timeFrom').value='0';$('timeTo').value=String(rangeSpan||1);$('clearTime').disabled=rangeSpan===0;updateTimeFilter();}
function updateTimeFilter(changed){if(rangeStart===null)return;let from=Number($('timeFrom').value),to=Number($('timeTo').value);if(from>to){if(changed==='timeFrom'){$('timeTo').value=String(from);to=from;}else{$('timeFrom').value=String(to);from=to;}}let endOffset=rangeSpan?to:0;$('timeBack').disabled=rangeSpan===0||from<=0;$('timeForward').disabled=rangeSpan===0||endOffset>=rangeSpan;let scale=document.querySelector('.time-scale');scale.style.setProperty('--range-start',`${rangeSpan?100*from/rangeSpan:0}%`);scale.style.setProperty('--range-end',`${rangeSpan?100*endOffset/rangeSpan:100}%`);$('timeFromValue').textContent=formatSlicerTime(rangeStart+from);$('timeToValue').textContent=formatSlicerTime(rangeStart+endOffset);let full=from===0&&endOffset===rangeSpan;timeFilterFrom=full?null:rangeStart+from;timeFilterTo=full?null:rangeStart+endOffset;$('timeFilterStatus').textContent=full?'All times shown, including records with missing timestamps.':'Only jumps with both endpoints in range; missing times are hidden.';renderMovement();if(pointMarkLayer&&pointMarkLayer.paint)pointMarkLayer.paint();}
function useGradient(){return $('lineColorMode').value==='gradient';}
function movementSegments(valid){let result=[],segment=[];valid.forEach((p,i)=>{if(i&&jumpHidden(valid,i)){if(segment.length>1)result.push(segment);segment=[];}segment.push([p.lat,p.lon]);});if(segment.length>1)result.push(segment);return result;}
function selectedRadiusPoints(){
 let pair;
 if(referenceActive())pair=activeReferenceJumps()[referenceCandidates[referencePosition]];
 else if(selectedJump!==null){let valid=points.filter(p=>p.validCoord);if(valid[selectedJump-1]&&valid[selectedJump])pair={a:valid[selectedJump-1],b:valid[selectedJump]};}
 if(!pair)return [];
 return [[pair.a,'from','#44b9e8'],[pair.b,'to','#f6a13c']].filter(([p])=>p&&p.validCoord&&Number.isFinite(p.radius)&&p.radius>0).map(([p,side,color])=>({point:p,side,color}));
}
function hasSelectedRadiusJump(){
 if(referenceActive())return !!activeReferenceJumps()[referenceCandidates[referencePosition]];
 let valid=points.filter(p=>p.validCoord);return selectedJump!==null&&!!valid[selectedJump-1]&&!!valid[selectedJump];
}
function displayedRadiusPoints(){
 return hasSelectedRadiusJump()?selectedRadiusPoints():cellAreas.map(point=>({point,side:'all',color:'#54a8d4'}));
}
function activateSelectionRadii(){
 let chosen=selectedRadiusPoints();if(chosen.length)$('showRadius').disabled=false;
 renderRadii();
}
function drawFallback(preserveView=false){if(map)return;let el=$('map');el.innerHTML='';let valid=points.filter(p=>p.validCoord);if(!valid.length&&!importedTrajectory.length)return;let ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 1000 500');svg.setAttribute('preserveAspectRatio','xMidYMid meet');svg.style.cssText='width:100%;height:100%';let all=valid.map(p=>[p.lat,p.lon]).concat(fallbackRoutes.flat(),importedTrajectory.flat());if(referenceActive())all=all.concat(activeReferenceJumps().flatMap(j=>[[j.a.lat,j.a.lon],[j.b.lat,j.b.lon]]));if(hasSelectedRadiusJump()||$('showRadius').checked){displayedRadiusPoints().forEach(({point:p})=>{let dy=p.radius/111195,dx=dy/Math.max(.01,Math.cos(p.lat*Math.PI/180));all.push([Math.max(-89.9,p.lat-dy),p.lon-dx],[Math.min(89.9,p.lat+dy),p.lon+dx]);});}let bounds=preserveView&&fallbackBounds?fallbackBounds:{minLat:Math.min(...all.map(p=>p[0])),maxLat:Math.max(...all.map(p=>p[0])),minLon:Math.min(...all.map(p=>p[1])),maxLon:Math.max(...all.map(p=>p[1]))};fallbackBounds=bounds;let {minLat,maxLat,minLon,maxLon}=bounds;let xScale=Math.cos((minLat+maxLat)*Math.PI/360),width=Math.max((maxLon-minLon)*xScale,0.001),height=Math.max(maxLat-minLat,0.001),scale=Math.min(900/width,400/height);function xy(lat,lon){return [500+(lon-(minLon+maxLon)/2)*xScale*scale,250-(lat-(minLat+maxLat)/2)*scale];}fallbackProject=xy;fallbackSVG=svg;if(hasSelectedRadiusJump()||$('showRadius').checked){displayedRadiusPoints().forEach(({point:p,side,color})=>{let [x,y]=xy(p.lat,p.lon),circle=document.createElementNS(ns,'circle');circle.setAttribute('class','cell-radius-boundary');circle.setAttribute('data-endpoint',side);circle.setAttribute('cx',x);circle.setAttribute('cy',y);circle.setAttribute('r',p.radius/111195*scale);circle.setAttribute('fill','none');circle.setAttribute('stroke',color);circle.setAttribute('stroke-opacity','.9');circle.setAttribute('stroke-width','1.6');circle.setAttribute('stroke-dasharray','4 3');svg.append(circle);});}function line(coords,color,weight){let path=document.createElementNS(ns,'polyline');path.setAttribute('points',coords.map(p=>xy(p[0],p[1]).join(',')).join(' '));path.setAttribute('fill','none');path.setAttribute('stroke',color);path.setAttribute('stroke-width',weight);path.setAttribute('stroke-linejoin','round');svg.append(path);}if(referenceActive()){drawReferenceSVG(svg,xy,ns);}else if(viewMode==='arcs'||useGradient()){let defs=document.createElementNS(ns,'defs');svg.append(defs);for(let i=1;i<valid.length;i++){if(jumpHidden(valid,i))continue;let a=xy(valid[i-1].lat,valid[i-1].lon),b=xy(valid[i].lat,valid[i].lon);let dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy);if(len<0.2)continue;let curve=Math.min(len*.18,90),cx=(a[0]+b[0])/2-dy/len*curve,cy=(a[1]+b[1])/2+dx/len*curve;let grad=document.createElementNS(ns,'linearGradient');grad.id='arc-gradient-'+i;grad.setAttribute('gradientUnits','userSpaceOnUse');grad.setAttribute('x1',a[0]);grad.setAttribute('y1',a[1]);grad.setAttribute('x2',b[0]);grad.setAttribute('y2',b[1]);for(let [offset,color] of [['0%',arcStart],['100%',arcEnd]]){let st=document.createElementNS(ns,'stop');st.setAttribute('offset',offset);st.setAttribute('stop-color',color);grad.append(st);}defs.append(grad);let path=document.createElementNS(ns,'path');path.setAttribute('d',viewMode==='arcs'?`M ${a[0]} ${a[1]} Q ${cx} ${cy} ${b[0]} ${b[1]}`:`M ${a[0]} ${a[1]} L ${b[0]} ${b[1]}`);path.setAttribute('fill','none');path.setAttribute('stroke',selectedJump===i?'#ffba24':markedJumps.has(i)?'#e34435':useGradient()?`url(#arc-gradient-${i})`:movementColor);path.setAttribute('stroke-width',selectedJump===i?'4':markedJumps.has(i)?'3':'1.6');svg.append(path);}}else{movementSegments(valid).forEach(segment=>line(segment,movementColor,2));let highlights=new Set(markedJumps.keys());if(selectedJump!==null)highlights.add(selectedJump);highlights.forEach(i=>{if(jumpHidden(valid,i))return;if(valid[i-1]&&valid[i])line([[valid[i-1].lat,valid[i-1].lon],[valid[i].lat,valid[i].lon]],selectedJump===i?'#ffba24':'#e34435',4);});}fallbackRoutes.forEach(r=>line(r,routeColor,3));if($('showImportedTrajectory').checked&&importedTrajectory.length){let path=document.createElementNS(ns,'path');path.setAttribute('class','imported-trajectory-path');path.setAttribute('d',importedTrajectory.map(segment=>segment.map((p,i)=>{let [x,y]=xy(p[0],p[1]);return `${i?'L':'M'} ${x} ${y}`;}).join(' ')).join(' '));path.setAttribute('fill','none');path.setAttribute('stroke',$('importedTrajectoryColor').value);path.setAttribute('stroke-width','3');svg.append(path);}stops.forEach((s,i)=>{let [x,y]=xy(s.lat,s.lon),g=document.createElementNS(ns,'g'),c=document.createElementNS(ns,'circle'),t=document.createElementNS(ns,'text');c.setAttribute('cx',x);c.setAttribute('cy',y);c.setAttribute('r','9');c.setAttribute('fill','#c8a038');c.setAttribute('stroke','white');c.setAttribute('stroke-width','2');t.setAttribute('x',x);t.setAttribute('y',y+3);t.setAttribute('text-anchor','middle');t.setAttribute('fill','white');t.setAttribute('font-size','9');t.textContent=i+1;g.append(c,t);svg.append(g);});drawOfflineSelectedJump(svg,xy,ns);drawOfflinePointMarks(svg,xy,ns);el.append(svg);}
function renderMovement(preserveView=false){if(!map){drawFallback(preserveView===true);return;}clearLayer(movementLayer);if(referenceActive()){renderReferenceLeaflet();return;}let valid=points.filter(p=>p.validCoord);if(!valid.length){movementLayer=null;return;}if(viewMode==='line'&&!useGradient()){let layers=movementSegments(valid).map(segment=>L.polyline(segment,{color:movementColor,weight:3,opacity:.75})),highlights=new Set(markedJumps.keys());if(selectedJump!==null)highlights.add(selectedJump);highlights.forEach(i=>{if(jumpHidden(valid,i))return;if(valid[i-1]&&valid[i])layers.push(L.polyline([[valid[i-1].lat,valid[i-1].lon],[valid[i].lat,valid[i].lon]],{color:selectedJump===i?'#ffba24':'#e34435',weight:5,opacity:1,interactive:false}));});movementLayer=L.layerGroup(layers).addTo(map);return;}const ArcLayer=L.Layer.extend({onAdd(m){this.map=m;this.canvas=L.DomUtil.create('canvas','trajectory-arcs');let pane=m.getPanes().overlayPane;pane.insertBefore(this.canvas,pane.firstChild);this.paint=this.paint.bind(this);m.on('move zoom resize',this.paint);this.paint();},onRemove(m){m.off('move zoom resize',this.paint);this.canvas.remove();},paint(){let size=this.map.getSize(),ratio=window.devicePixelRatio||1,c=this.canvas;c.width=Math.round(size.x*ratio);c.height=Math.round(size.y*ratio);c.style.width=size.x+'px';c.style.height=size.y+'px';L.DomUtil.setPosition(c,this.map.containerPointToLayerPoint([0,0]));let ctx=c.getContext('2d');ctx.setTransform(ratio,0,0,ratio,0,0);ctx.lineWidth=1.5;ctx.lineCap='round';for(let i=1;i<valid.length;i++){if(jumpHidden(valid,i))continue;let a=this.map.latLngToContainerPoint([valid[i-1].lat,valid[i-1].lon]),b=this.map.latLngToContainerPoint([valid[i].lat,valid[i].lon]);if(![a.x,a.y,b.x,b.y].every(Number.isFinite))continue;let dx=b.x-a.x,dy=b.y-a.y,len=Math.hypot(dx,dy);if(!Number.isFinite(len)||len<0.5)continue;let curve=Math.min(len*.18,120),cx=(a.x+b.x)/2-dy/len*curve,cy=(a.y+b.y)/2+dx/len*curve;let gradient=null;if(useGradient()){gradient=ctx.createLinearGradient(a.x,a.y,b.x,b.y);gradient.addColorStop(0,arcStart);gradient.addColorStop(1,arcEnd);}ctx.lineWidth=selectedJump===i?3.5:markedJumps.has(i)?3:1.5;ctx.strokeStyle=selectedJump===i?'#ffba24':markedJumps.has(i)?'#e34435':gradient||movementColor;ctx.beginPath();ctx.moveTo(a.x,a.y);if(viewMode==='arcs')ctx.quadraticCurveTo(cx,cy,b.x,b.y);else ctx.lineTo(b.x,b.y);ctx.stroke();}}});movementLayer=new ArcLayer().addTo(map);}
function clearJumpState(){$('importJumpsStatus').textContent='Import adds matches to existing marks. Nonconsecutive jumps are listed but not drawn.';$('jumpPopup').classList.add('hidden');markedJumps.clear();additionalJumps.clear();markedPoints.clear();lastBulkMarks=[];$('bulkOverlapStatus').textContent='Uses the entire selected UTC day in the loaded/retained jump view, including jumps hidden by display filters. Only non-overlapping jumps with a non-negative recorded time difference under one second are marked. Missing or invalid radiuses and timestamps are skipped. The ending record is labeled suspicious.';$('pointImportStatus').textContent='Imports add point marks to the selected UTC day; existing point and jump marks stay in place.';$('pointSelectionStatus').textContent='Select a UTC day, then drag a rectangle over points. Selection uses the current time range and loaded records.';stopPointSelection();renderPointMarks();selectedJump=null;jumpCandidates=[];candidatePosition=0;inspectMode=false;$('inspectJumps').setAttribute('aria-pressed','false');$('inspectJumps').classList.remove('inspect-active');document.querySelector('.map-wrap').classList.remove('inspecting');$('jumpPanel').classList.add('hidden');$('jumpStep').value='';updateJumpPanel();}
function setJumpCandidates(items){jumpCandidates=items;candidatePosition=0;selectedJump=items.length?items[0]:null;updateJumpPanel();renderMovement();activateSelectionRadii();}
function updateJumpPanel(){$('jumpInstructions').textContent=referenceActive()?'Click a line or dot to inspect the original jump. Use Find to select an ending step. Switch off actual original jumps to change marks.':'Click a movement line or arc to mark or unmark it. When lines overlap, the closest one is selected; use the match controls to review others. Marks apply to a jump, not to either record.';if(!$('jumpPopup').classList.contains('hidden')){if(referenceActive())renderReferencePopup();else renderJumpPopup();}let valid=points.filter(p=>p.validCoord),details=$('jumpDetails');$('importJumps').disabled=points.length===0;let dayReady=!!$('splitDay').value&&$('splitDay').value===inspectionLoadedDay;$('exportLabeledRecords').disabled=!dayReady||points.length===0;$('exportRetainedRecords').disabled=!dayReady||points.length===0;$('exportJumps').disabled=!dayReady||markedJumps.size+additionalJumps.size===0;$('exportJumps').textContent=`Export marked jumps (${markedJumps.size+additionalJumps.size})`;$('previousJump').disabled=jumpCandidates.length<2;$('nextJump').disabled=jumpCandidates.length<2;$('markAllNonOverlapping').disabled=!dayReady||referenceActive()||valid.length<2;$('undoBulkNonOverlap').disabled=!dayReady||referenceActive()||!lastBulkMarks.some(([i,pair])=>markedJumps.get(i)===pair);$('markJump').disabled=referenceActive()||selectedJump===null;$('markJump').textContent=markedJumps.has(selectedJump)?'Unmark suspicious':'Mark suspicious';$('clearPointMarks').disabled=markedPoints.size===0;$('exportPointMarks').disabled=!dayReady||markedPoints.size===0;if(selectedJump!==null&&valid[selectedJump-1]&&valid[selectedJump]){let a=valid[selectedJump-1],b=valid[selectedJump],km=TrajectoryCore.meters(a,b)/1000;let skips=b.sourceRecord-a.sourceRecord-1;details.textContent=`Step ${a.step} \u2192 ${b.step} \u00b7 ${km.toFixed(2)} km between centers \u00b7 ${a.rawTime||'no time'} \u2192 ${b.rawTime||'no time'} \u00b7 match ${candidatePosition+1} of ${jumpCandidates.length}`+(skips>0?` \u00b7 ${skips} invalid-coordinate record(s) skipped`:'');}else details.textContent='Select a jump on the map or find one by its ending step.';let holder=$('markedJumps');holder.innerHTML='';for(let [idx,pair] of markedJumps){let b=document.createElement('button');b.type='button';b.className='marked-jump';b.textContent=`${pair.a.step} \u2192 ${pair.b.step}`;b.title='Select this marked jump';b.addEventListener('click',()=>setJumpCandidates([idx]));holder.append(b);}for(let [key,pair] of additionalJumps){let b=document.createElement('button');b.type='button';b.className='marked-jump';b.textContent=`${pair.a.step} -> ${pair.b.step} (not drawn; remove)`;b.title='This jump is not a consecutive movement line; click to remove the mark';b.addEventListener('click',()=>{additionalJumps.delete(key);updateJumpPanel();});holder.append(b);}}
function selectJumpAt(x,y,project,curveMax,tolerance){if(referenceActive()){selectReferenceJumpAt(x,y,project,curveMax,tolerance);return;}let valid=points.filter(p=>p.validCoord),hits=[];function segmentDistance(px,py,a,b){let dx=b.x-a.x,dy=b.y-a.y,den=dx*dx+dy*dy,t=den?Math.max(0,Math.min(1,((px-a.x)*dx+(py-a.y)*dy)/den)):0;return Math.hypot(px-(a.x+t*dx),py-(a.y+t*dy));}for(let i=1;i<valid.length;i++){if(jumpHidden(valid,i))continue;let a=project(valid[i-1]),b=project(valid[i]),dx=b.x-a.x,dy=b.y-a.y,len=Math.hypot(dx,dy);if(len<0.2)continue;let best=Infinity;if(viewMode==='line')best=segmentDistance(x,y,a,b);else{let curve=Math.min(len*.18,curveMax),control={x:(a.x+b.x)/2-dy/len*curve,y:(a.y+b.y)/2+dx/len*curve},last=a;for(let k=1;k<=16;k++){let t=k/16,u=1-t,now={x:u*u*a.x+2*u*t*control.x+t*t*b.x,y:u*u*a.y+2*u*t*control.y+t*t*b.y};best=Math.min(best,segmentDistance(x,y,last,now));last=now;}}if(best<=tolerance)hits.push({index:i,distance:best});}hits.sort((a,b)=>a.distance-b.distance);setJumpCandidates(hits.map(h=>h.index));if(hits.length){$('jumpPopup').classList.remove('hidden');if(inspectMode)$('markJump').click();else renderJumpPopup();}else{$('jumpPopup').classList.add('hidden');if(inspectMode)$('jumpDetails').textContent='No jump found near that point. Zoom in or try another location.';}}
function renderJumpPopup(){let valid=points.filter(p=>p.validCoord),a=valid[selectedJump-1],b=valid[selectedJump],holder=$('jumpPopupContent');holder.replaceChildren();if(!a||!b){$('jumpPopup').classList.add('hidden');return;}let info=document.createElement('p');let gap=Number.isFinite(a.time)&&Number.isFinite(b.time)?((b.time-a.time)/1000).toFixed(3)+' s':'unavailable';info.textContent=`Step ${a.step} \u2192 ${b.step} | ${(TrajectoryCore.meters(a,b)/1000).toFixed(2)} km | time difference ${gap} | ${markedJumps.has(selectedJump)?'marked suspicious':'not marked'}`;holder.append(info);let note=document.createElement('p');note.className='jump-popup-note';note.textContent=`${candidatePosition+1} of ${jumpCandidates.length} nearby matches. From = earlier in file order; To = later.`;holder.append(note);if(jumpCandidates.length>1){let nav=document.createElement('div');nav.className='jump-popup-nav';for(let [label,delta] of [['Previous match',-1],['Next match',1]]){let button=document.createElement('button');button.type='button';button.textContent=label;button.addEventListener('click',()=>{candidatePosition=(candidatePosition+delta+jumpCandidates.length)%jumpCandidates.length;selectedJump=jumpCandidates[candidatePosition];updateJumpPanel();renderMovement();activateSelectionRadii();});nav.append(button);}holder.append(nav);}let table=document.createElement('table');let header=document.createElement('tr');for(let text of ['Field','From','To']){let th=document.createElement('th');th.textContent=text;header.append(th);}table.append(header);let keys=Array.from(new Set([...Object.keys(a.record||{}),...Object.keys(b.record||{})]));for(let key of keys){let row=document.createElement('tr');for(let value of [key,a.record?.[key],b.record?.[key]]){let cell=document.createElement('td');cell.textContent=value===undefined||value===''?'?':value;row.append(cell);}table.append(row);}holder.append(table);}
$('closeJumpPopup').addEventListener('click',()=>{$('jumpPopup').classList.add('hidden');selectedJump=null;jumpCandidates=[];referenceCandidates=[];updateJumpPanel();renderMovement(true);renderRadii();});
$('shortJumpOnly').addEventListener('change',()=>{
 let valid=points.filter(p=>p.validCoord),selected=referenceActive()?activeReferenceJumps()[referenceCandidates[referencePosition]]:null;
 let hidden=referenceActive()?(selected&&!referenceVisible(selected)):(selectedJump!==null&&jumpHidden(valid,selectedJump));
 if(hidden){selectedJump=null;jumpCandidates=[];referenceCandidates=[];$('jumpPopup').classList.add('hidden');updateJumpPanel();}
 renderMovement(true);renderRadii();resetPlayback();refreshMovementOverview();
});
$('radiusOverlapFilter').addEventListener('change',()=>{
 let valid=points.filter(p=>p.validCoord),selected=referenceActive()?activeReferenceJumps()[referenceCandidates[referencePosition]]:null;
 let hidden=referenceActive()?(selected&&!referenceVisible(selected)):(selectedJump!==null&&jumpHidden(valid,selectedJump));
 if(hidden){selectedJump=null;jumpCandidates=[];referenceCandidates=[];$('jumpPopup').classList.add('hidden');updateJumpPanel();}
 renderMovement(true);renderRadii();resetPlayback();refreshMovementOverview();
});
$('hideMarkedJumps').addEventListener('change',renderMovement);
$('maxJumpKm').addEventListener('input',renderMovement);
for(let id of ['timeFrom','timeTo'])$(id).addEventListener('input',()=>updateTimeFilter(id));
$('clearTime').addEventListener('click',()=>{$('timeFrom').value='0';$('timeTo').value=String(rangeSpan||1);updateTimeFilter();});
function shiftTimeWindow(delta){if(rangeStart===null||rangeSpan===0)return;let from=Number($('timeFrom').value),to=Number($('timeTo').value),shift=Math.max(-from,Math.min(rangeSpan-to,delta));$('timeFrom').value=String(from+shift);$('timeTo').value=String(to+shift);updateTimeFilter();}
$('timeBack').addEventListener('click',()=>shiftTimeWindow(-60000));
$('timeForward').addEventListener('click',()=>shiftTimeWindow(60000));
$('lineColorMode').addEventListener('change',()=>{updateColorControls();updateLegend();renderMovement();});
$('toggleMenu').addEventListener('click',()=>{let sidebar=$('sidebar'),collapsed=!sidebar.hidden;sidebar.hidden=collapsed;$('layout').classList.toggle('menu-collapsed',collapsed);$('toggleMenu').setAttribute('aria-expanded',String(!collapsed));$('toggleMenu').textContent=collapsed?'Show menu':'Hide menu';requestAnimationFrame(()=>{if(map)map.invalidateSize({pan:false,animate:false});else drawFallback(true);});});
$('inspectJumps').addEventListener('click',()=>{inspectMode=!inspectMode;$('inspectJumps').setAttribute('aria-pressed',String(inspectMode));$('inspectJumps').classList.toggle('inspect-active',inspectMode);$('jumpPanel').classList.toggle('hidden',!inspectMode);document.querySelector('.map-wrap').classList.toggle('inspecting',inspectMode);if(!inspectMode){stopPointSelection();renderPointMarks();selectedJump=null;jumpCandidates=[];updateJumpPanel();renderMovement();}});
if(map){map.on('click',e=>selectJumpAt(e.containerPoint.x,e.containerPoint.y,p=>{let v=map.latLngToContainerPoint([p.lat,p.lon]);return{x:v.x,y:v.y};},120,12));}else{$('map').addEventListener('click',e=>{if(!fallbackSVG||!fallbackProject)return;let matrix=fallbackSVG.getScreenCTM();if(!matrix)return;let pos=fallbackSVG.createSVGPoint();pos.x=e.clientX;pos.y=e.clientY;pos=pos.matrixTransform(matrix.inverse());selectJumpAt(pos.x,pos.y,p=>{let v=fallbackProject(p.lat,p.lon);return{x:v[0],y:v[1]};},90,12/Math.max(.001,Math.hypot(matrix.a,matrix.b)));});}
$('findJump').addEventListener('click',()=>{let term=$('jumpStep').value.trim();if(referenceActive()){referenceCandidates=activeReferenceJumps().map((j,i)=>String(j.b.step)===term?i:-1).filter(i=>i>=0);referencePosition=0;if(referenceCandidates.length){$('jumpPopup').classList.remove('hidden');renderReferencePopup();}else{$('jumpPopup').classList.add('hidden');$('jumpDetails').textContent='No matched original jump ends at that step.';}return;}if(!term){$('jumpDetails').textContent='Enter the ending step to find a jump.';return;}let valid=points.filter(p=>p.validCoord),matches=[];for(let i=1;i<valid.length;i++)if(String(valid[i].step)===term)matches.push(i);setJumpCandidates(matches);if(!matches.length)$('jumpDetails').textContent='No jump ends at that step in the uploaded file.';});
$('jumpStep').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();$('findJump').click();}});
for(let [id,delta] of [['previousJump',-1],['nextJump',1]])$(id).addEventListener('click',()=>{if(jumpCandidates.length<2)return;candidatePosition=(candidatePosition+delta+jumpCandidates.length)%jumpCandidates.length;selectedJump=jumpCandidates[candidatePosition];updateJumpPanel();renderMovement();activateSelectionRadii();});
$('markJump').addEventListener('click',()=>{if(selectedJump===null)return;let valid=points.filter(p=>p.validCoord);if(markedJumps.has(selectedJump))markedJumps.delete(selectedJump);else markedJumps.set(selectedJump,{a:valid[selectedJump-1],b:valid[selectedJump]});updateJumpPanel();renderMovement();});
function parseJumpCSV(text){let rows=[],row=[],cell='',quoted=false,closed=false;for(let i=0;i<text.length;i++){let c=text[i];if(quoted){if(c==='"'&&text[i+1]==='"'){cell+='"';i++;}else if(c==='"'){quoted=false;closed=true;}else cell+=c;}else if(closed&&c!==','&&c!=='\r'&&c!=='\n'){throw Error('Unexpected character after closing quote.');}else if(c==='"'&&cell===''){quoted=true;}else if(c===','){row.push(cell);cell='';closed=false;}else if(c==='\r'||c==='\n'){if(c==='\r'&&text[i+1]==='\n')i++;row.push(cell);if(row.some(x=>x.trim()!==''))rows.push(row);row=[];cell='';closed=false;}else cell+=c;}if(quoted)throw Error('Unclosed quoted field.');if(cell!==''||row.length){row.push(cell);rows.push(row);}if(!rows.length)throw Error('CSV is empty.');let headers=rows.shift().map(h=>h.replace(/^\uFEFF/,'').trim().toLowerCase());for(let name of ['from_step','to_step','suspicious_jump'])if(headers.filter(h=>h===name).length!==1)throw Error(`CSV must have one ${name} column.`);return rows.map((r,index)=>{if(r.length!==headers.length)throw Error(`CSV row ${index+2} has the wrong number of fields.`);let obj={};headers.forEach((h,i)=>{obj[h]=r[i].trim();});return obj;});}
function matchImportedEndpoint(record,prefix,point){if(String(point.step)!==record[prefix+'_step'])return false;for(let field of ['latitude','longitude']){let value=record[prefix+'_'+field];if(value!==undefined&&value!==''){let number=Number(value);if(!Number.isFinite(number)||Math.abs(number-(field==='latitude'?point.lat:point.lon))>1e-7)return false;}}let timestamp=record[prefix+'_timestamp'];if(timestamp){let canonical=t=>t.trim().replace('T',' ').replace(/Z$/i,'');if(canonical(timestamp)!==canonical(point.rawTime))return false;}return true;}
$('importJumps').addEventListener('change',async e=>{let file=e.target.files[0],status=$('importJumpsStatus');if(!file)return;try{let rows=parseJumpCSV(await file.text()),valid=points.filter(p=>p.validCoord),lookup=new Map(),byStep=new Map(),planned=new Set(),plannedExtra=new Map(),unmatched=[],ignored=0;for(let point of valid){let key=String(point.step);if(!byStep.has(key))byStep.set(key,[]);byStep.get(key).push(point);}for(let i=1;i<valid.length;i++){let key=JSON.stringify([String(valid[i-1].step),String(valid[i].step)]);if(!lookup.has(key))lookup.set(key,[]);lookup.get(key).push(i);}for(let row of rows){let flag=row.suspicious_jump.toLowerCase();if(['false','0','no'].includes(flag)){ignored++;continue;}if(!['true','1','yes'].includes(flag))throw Error('Unrecognized suspicious_jump value: '+row.suspicious_jump);let key=JSON.stringify([row.from_step,row.to_step]);let hits=(lookup.get(key)||[]).filter(i=>matchImportedEndpoint(row,'from',valid[i-1])&&matchImportedEndpoint(row,'to',valid[i]));if(hits.length>1){let fi=Number(row.from_record_index),ti=Number(row.to_record_index);if(Number.isInteger(fi)&&Number.isInteger(ti))hits=hits.filter(i=>valid[i-1].sourceRecord===fi&&valid[i].sourceRecord===ti);}if(hits.length===1){planned.add(hits[0]);continue;}if(hits.length===0){let starts=(byStep.get(row.from_step)||[]).filter(p=>matchImportedEndpoint(row,'from',p)),ends=(byStep.get(row.to_step)||[]).filter(p=>matchImportedEndpoint(row,'to',p));if(starts.length===1&&ends.length===1&&starts[0].sourceRecord<ends[0].sourceRecord){let a=starts[0],b=ends[0];plannedExtra.set(`${a.sourceRecord}:${b.sourceRecord}`,{a,b});continue;}}unmatched.push(`${row.from_step} -> ${row.to_step}`);}let added=0,existing=0,extraAdded=0;for(let i of planned){if(markedJumps.has(i))existing++;else{markedJumps.set(i,{a:valid[i-1],b:valid[i]});added++;}}for(let [key,pair] of plannedExtra){if(additionalJumps.has(key))existing++;else{additionalJumps.set(key,pair);extraAdded++;}}status.textContent=`Imported ${added+extraAdded} new mark(s), including ${extraAdded} nonconsecutive jump(s) listed but not drawn; ${existing} already marked; ${unmatched.length} unmatched or ambiguous; ${ignored} unmarked row(s) ignored.`+(unmatched.length?' Examples: '+unmatched.slice(0,5).join(', '):'');updateJumpPanel();renderMovement();}catch(err){status.textContent='Could not import jumps: '+err.message;}finally{e.target.value='';}});
function inspectionJumpsCsv(){requireInspectionDay();function text(v){let x=String(v??'');if(/^[\s]*[=+@-]/.test(x))x="'"+x;return '"'+x.replace(/"/g,'""')+'"';}let lines=['source_file,from_record_index,from_step,from_timestamp,from_latitude,from_longitude,from_outer_radius_m,to_record_index,to_step,to_timestamp,to_latitude,to_longitude,to_outer_radius_m,center_distance_m,suspicious_jump'];[...markedJumps.values(),...additionalJumps.values()].sort((a,b)=>a.a.sourceRecord-b.a.sourceRecord||a.b.sourceRecord-b.b.sourceRecord).forEach(j=>lines.push([text(currentFileName),j.a.sourceRecord,text(j.a.step),text(j.a.rawTime),j.a.lat,j.a.lon,text(j.a.radiusRaw),j.b.sourceRecord,text(j.b.step),text(j.b.rawTime),j.b.lat,j.b.lon,text(j.b.radiusRaw),TrajectoryCore.meters(j.a,j.b).toFixed(2),'true'].join(',')));return lines.join('\n');}
$('exportJumps').addEventListener('click',()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([inspectionJumpsCsv()],{type:'text/csv'}));a.download='suspicious_jumps.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);});
function updateColorControls(){let gradient=useGradient();$('arcStartLabel').classList.toggle('hidden',!gradient);$('arcEndLabel').classList.toggle('hidden',!gradient);$('movementColorLabel').classList.toggle('hidden',gradient);$('lineColorMode').disabled=false;}
function inspectionRecordsCsv(retainedOnly){requireInspectionDay();if(!points.length)throw Error('Upload movement data first.');let headers=points[0].originalHeaders.slice(),normalized=headers.map(h=>h.trim().toLowerCase());if(points.some(p=>p.rawRow.length>headers.length))throw Error('Some CSV rows have more fields than the header. Fix the CSV before exporting.');let checkNames=['suspicious',...(retainedOnly?['prev_retained_step','prev_retained_timestamp','prev_retained_latitude','prev_retained_longitude']:[])];for(let name of checkNames)if(normalized.filter(h=>h===name).length>1)throw Error(`The input has more than one ${name} column; rename the duplicate before exporting.`);function column(name){let i=normalized.indexOf(name);if(i<0){i=headers.length;headers.push(name);normalized.push(name);}return i;}let labelCol=column('suspicious'),prevCols=retainedOnly?['step','timestamp','latitude','longitude'].map(c=>column('prev_retained_'+c)):[];let excluded=new Set([...markedPoints.keys(),...[...markedJumps.values(),...additionalJumps.values()].map(pair=>pair.b.sourceRecord)]);let result=[],previous=null;for(let p of points){let flagged=excluded.has(p.sourceRecord);if(retainedOnly&&flagged)continue;let row=p.rawRow.slice();while(row.length<headers.length)row.push('');row[labelCol]=flagged?'True':'False';if(retainedOnly){for(let i=0;i<prevCols.length;i++){let name=['step','timestamp','latitude','longitude'][i];let index=normalized.indexOf(name);row[prevCols[i]]=previous&&index>=0?(previous.rawRow[index]??''):'';}previous=p;}result.push(row);}function cell(value){return '"'+String(value??'').replace(/"/g,'""')+'"';}let csv=[headers,...result].map(row=>row.map(cell).join(',')).join('\r\n');return csv;}
function exportInspectionRecords(retainedOnly){let error=$('recordExportError');error.classList.add('hidden');error.textContent='';try{let csv=inspectionRecordsCsv(retainedOnly),link=document.createElement('a');link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));link.download=retainedOnly?'inspection_retained_records.csv':'inspection_labeled_records.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);}catch(e){error.textContent=e.message;error.classList.remove('hidden');}}
$('exportLabeledRecords').addEventListener('click',()=>exportInspectionRecords(false));
$('exportRetainedRecords').addEventListener('click',()=>exportInspectionRecords(true));
function updateLegend(){let icon=document.querySelector('.line.movement');if(useGradient()){icon.style.background=`linear-gradient(to right,${arcStart},${arcEnd})`;$('movementLegend').textContent='Earlier to later (file order)';}else{icon.style.background=movementColor;$('movementLegend').textContent='Imported movement';}}
$('viewMode').addEventListener('change',e=>{viewMode=e.target.value;updateColorControls();if(viewMode==='arcs'&&$('mapType').value==='World_Street_Map'){$('mapType').value='Canvas/World_Dark_Gray_Base';setMapType();}updateLegend();renderMovement();});
updateColorControls();updateLegend();

for(let id of ['arcStart','arcEnd'])$(id).addEventListener('input',()=>{arcStart=$('arcStart').value;arcEnd=$('arcEnd').value;updateLegend();renderMovement();});
function renderRadii(){
 clearLayer(radiusLayer);radiusLayer=null;
 let hasJump=hasSelectedRadiusJump(),selected=displayedRadiusPoints(),show=(hasJump||$('showRadius').checked)&&selected.length>0;
 $('radiusLegend').classList.toggle('hidden',!show);
 $('radiusLegendText').textContent=hasJump?'Selected radiuses: blue from, orange to (approx.)':'Cell radiuses for loaded records (approx.)';
 $('radiusHint').textContent=hasJump?(selected.length?`(${selected.length} endpoint${selected.length===1?'':'s'})`:'(no radiuses for selected jump)'):(cellAreas.length?'(all locations)':'(no radius data)');
 if(!map){drawFallback(true);return;}
 if(!show)return;
 if(!map.getPane('cellRadiusPane')){let pane=map.createPane('cellRadiusPane');pane.style.zIndex='390';pane.style.pointerEvents='none';}
 if(!radiusRenderer)radiusRenderer=L.canvas({pane:'cellRadiusPane',padding:.25});
 radiusLayer=L.featureGroup(selected.map(({point:p,color})=>L.circle([p.lat,p.lon],{radius:p.radius,pane:'cellRadiusPane',renderer:radiusRenderer,color,weight:1.8,opacity:.9,fill:false,dashArray:'4 4',interactive:false}))).addTo(map);
}
$('showRadius').addEventListener('change',renderRadii);
$('mapType').addEventListener('change',setMapType);
$('movementColor').addEventListener('input',e=>{movementColor=e.target.value;updateLegend();renderMovement();});
$('routeColor').addEventListener('input',e=>{routeColor=e.target.value;document.querySelector('.line.road').style.background=routeColor;if(routeLayer)routeLayer.eachLayer(layer=>layer.setStyle({color:routeColor}));drawFallback();});
const resizeHandle=$('resizeMap'),mapBox=document.querySelector('.map-wrap');let dragResize=null;function setMapHeight(value){mapBox.style.height=Math.max(260,Math.min(2400,value))+'px';}resizeHandle.addEventListener('pointerdown',event=>{if(event.button!==0)return;event.preventDefault();dragResize={pointer:event.pointerId,startY:event.clientY,startHeight:mapBox.getBoundingClientRect().height};resizeHandle.setPointerCapture(event.pointerId);});resizeHandle.addEventListener('pointermove',event=>{if(dragResize&&event.pointerId===dragResize.pointer)setMapHeight(dragResize.startHeight+event.clientY-dragResize.startY);});for(let type of ['pointerup','pointercancel','lostpointercapture'])resizeHandle.addEventListener(type,event=>{if(dragResize&&event.pointerId===dragResize.pointer)dragResize=null;});resizeHandle.addEventListener('keydown',event=>{if(event.key==='ArrowDown'||event.key==='ArrowUp'){event.preventDefault();setMapHeight(mapBox.getBoundingClientRect().height+(event.key==='ArrowDown'?50:-50));}});resizeHandle.addEventListener('dblclick',()=>{mapBox.style.height='';});if(typeof ResizeObserver!=='undefined'){let resizeFrame=0;new ResizeObserver(()=>{cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(()=>{if(map)map.invalidateSize({pan:false});});}).observe(mapBox);}
function clearLayer(layer){if(layer&&map)map.removeLayer(layer);}function invalidateRoute(){calculatedRouteMode=null;calculatedRouteDistanceM=null;$('exportCalculatedRoute').disabled=true;$('routeStatus').textContent='';$('routeStatus').classList.add('hidden');document.querySelectorAll('.leg-distance').forEach(el=>el.remove());fallbackRoutes=[];drawFallback();if(request)request.abort();request=null;clearLayer(routeLayer);routeLayer=null;$('distance').textContent='—';$('routeLabel').textContent='Calculate between stops';}
function resetStops(){cancelNames();stops=[];$('nameStops').disabled=true;$('nameStatus').textContent='Sends estimated stop coordinates to Photon; names are approximate.';clearLayer(stopLayer);stopLayer=null;invalidateRoute();$('stopCount').textContent='—';$('stopBadge').textContent='0';$('route').disabled=true;$('export').disabled=true;$('stops').className='stops-empty';$('stops').innerHTML='<span class="empty-small">⌾</span><div><strong>No stops to show yet</strong><p>Run stop detection to explore the journey.</p></div>';}
function fit(){if(!map){drawFallback();return;}let coords=points.filter(p=>p.validCoord).map(p=>[p.lat,p.lon]);if(referenceActive())coords=coords.concat(activeReferenceJumps().flatMap(j=>[[j.a.lat,j.a.lon],[j.b.lat,j.b.lon]]));if($('showImportedTrajectory').checked)coords=coords.concat(importedTrajectory.flat());if(coords.length){let bounds=L.latLngBounds(coords);if(radiusLayer&&$('showRadius').checked)bounds.extend(radiusLayer.getBounds());map.fitBounds(bounds,{padding:[30,30],maxZoom:14});}}
async function loadFile(file){if(!file)return;showError('');if(!daySwitchActive&&file.size>20*1024*1024){showError('This file is larger than 20 MB. Please use a smaller CSV.');return;}try{const parsed=TrajectoryCore.parseCSV(await file.text()),valid=parsed.filter(p=>p.validCoord);if(!valid.length)throw Error('At least one row with valid latitude and longitude is required.');let matched=null,referenceError='';if(referenceSource){try{matched=matchReference(referenceSource,referenceIndex,parsed);}catch(err){referenceError=err.message;}}points=parsed;currentFileName=file.name;$('referenceFile').disabled=false;clearJumpState();if(matched)applyReferenceMatches(matched);else if(referenceSource){referenceJumps=[];setReferenceOptions();$('hideMarkedJumps').disabled=referenceActive();$('referenceStatus').textContent=`Original ${referenceName} remains loaded but cannot be matched: ${referenceError}`;}updateJumpPanel();initTimeSlicer(valid);$('inspectJumps').disabled=valid.length<1;let seen=new Set();cellAreas=valid.filter(p=>{if(!Number.isFinite(p.radius)||p.radius<=0)return false;let key=`${p.lat},${p.lon},${p.radius}`;if(seen.has(key))return false;seen.add(key);return true;});$('showRadius').disabled=!cellAreas.length;if(!cellAreas.length)$('showRadius').checked=false;$('radiusHint').textContent=cellAreas.length?'(outer_radius)':'(no radius data)';resetStops();drawFallback();clearLayer(movementLayer);renderMovement();renderRadii();if(map)fit();$('map-empty').classList.add('hidden');$('pointCount').textContent=valid.length.toLocaleString();$('fileLabel').textContent=file.name;$('fileinfo').textContent='✓  '+file.name+' · '+valid.length.toLocaleString()+' usable points';$('fileinfo').classList.remove('hidden');$('detect').disabled=false;$('fit').disabled=false;let missingTime=parsed.filter(p=>!Number.isFinite(p.time)).length,invalid=parsed.length-valid.length;if(missingTime||invalid)showError(`${invalid} row(s) have invalid coordinates and ${missingTime} have invalid timestamps. These rows cannot contribute to a stop.`);}catch(e){showError(e.message);}}
function parseTrajectoryGeoJSON(data){let lines=[];function geometry(g){if(!g||typeof g!=='object')throw Error('Invalid GeoJSON geometry.');if(g.type==='GeometryCollection'){if(!Array.isArray(g.geometries))throw Error('Invalid geometry collection.');g.geometries.forEach(geometry);return;}let segments=g.type==='LineString'?[g.coordinates]:g.type==='MultiLineString'?g.coordinates:null;if(!segments)throw Error('Only LineString and MultiLineString trajectories are supported.');if(!Array.isArray(segments))throw Error('Invalid line coordinates.');for(let segment of segments){if(!Array.isArray(segment)||segment.length<2)throw Error('Each line needs at least two coordinates.');let converted=segment.map(pair=>{if(!Array.isArray(pair)||pair.length<2||typeof pair[0]!=='number'||typeof pair[1]!=='number'||!Number.isFinite(pair[0])||!Number.isFinite(pair[1])||Math.abs(pair[0])>180||Math.abs(pair[1])>90)throw Error('Invalid longitude or latitude in trajectory.');return [pair[1],pair[0]];});lines.push(converted);}}function item(x){if(!x||typeof x!=='object')throw Error('Invalid GeoJSON.');if(x.type==='FeatureCollection'){if(!Array.isArray(x.features))throw Error('Invalid feature collection.');x.features.forEach(item);}else if(x.type==='Feature')geometry(x.geometry);else geometry(x);}item(data);if(!lines.length)throw Error('No road route lines found.');return lines;}
function sameReferenceRecord(a,b){let norm=t=>String(t||'').trim().replace('T',' ').replace(/Z$/i,'');return Math.abs(a.lat-b.lat)<=1e-7&&Math.abs(a.lon-b.lon)<=1e-7&&norm(a.rawTime)===norm(b.rawTime);}
function indexReference(source){let byStep=new Map();for(let i=0;i<source.length;i++){let p=source[i];if(!p.record.step)throw Error('The original CSV must contain a step for every record.');let key=String(p.step);if(byStep.has(key))throw Error('The original CSV has duplicate step values.');byStep.set(key,i);}return byStep;}
function matchReference(source,byStep,target){let seen=new Set(),jumps=[],missing=0,mismatch=0,noPredecessor=0,invalidPredecessor=0;for(let point of target){let key=String(point.step);if(!point.record.step||seen.has(key))throw Error('The filtered CSV must have unique, nonempty step values.');seen.add(key);let i=byStep.get(key);if(i===undefined){missing++;continue;}if(!point.validCoord||!source[i].validCoord||!sameReferenceRecord(point,source[i])){mismatch++;continue;}if(i===0){noPredecessor++;continue;}let prev=source[i-1];if(!prev.validCoord){invalidPredecessor++;continue;}jumps.push({a:prev,b:point});}return {jumps,missing,mismatch,noPredecessor,invalidPredecessor};}
function setReferenceOptions(){let select=$('jumpSequence');select.querySelector('option[value=predecessors]').disabled=referenceJumps.length===0;select.querySelector('option[value=original]').disabled=fullOriginalJumps.length===0;let option=select.querySelector(`option[value=${referencePreference}]`);select.value=option&&!option.disabled?referencePreference:'retained';}
function applyReferenceMatches(result){let {jumps,missing,mismatch,noPredecessor,invalidPredecessor}=result;referenceJumps=jumps;referenceCandidates=[];referencePosition=0;setReferenceOptions();$('hideMarkedJumps').disabled=referenceActive();$('jumpPopup').classList.add('hidden');selectedJump=null;jumpCandidates=[];let note='Original views show zero-distance jumps as dots and are for inspection.';$('referenceStatus').textContent=`Original ${referenceName}: ${jumps.length} loaded-record predecessor(s) matched; ${missing} missing step(s); ${mismatch} coordinate/time mismatch(es); ${noPredecessor} first record(s); ${invalidPredecessor} invalid predecessor(s). ${note}`;}
$('referenceFile').addEventListener('change',async e=>{let file=e.target.files[0];if(!file)return;let ticket=++referenceRequest;try{if(!points.length)throw Error('Load a filtered movement CSV first.');let text=await file.text();if(ticket!==referenceRequest)return;let source=TrajectoryCore.parseCSV(text),byStep=indexReference(source),matched=matchReference(source,byStep,points);referenceSource=source;referenceIndex=byStep;referenceName=file.name;referencePreference='predecessors';fullOriginalJumps=[];for(let i=1;i<source.length;i++)if(source[i-1].validCoord&&source[i].validCoord)fullOriginalJumps.push({a:source[i-1],b:source[i]});applyReferenceMatches(matched);updateJumpPanel();renderMovement();fit();refreshMovementOverview();captureDayReference();}catch(err){$('referenceStatus').textContent='Could not use original CSV: '+err.message+(referenceSource?` Previous original ${referenceName} remains loaded.`:'');}finally{if(ticket===referenceRequest)e.target.value='';}});
$('jumpSequence').addEventListener('change',()=>{referencePreference=$('jumpSequence').value;referenceCandidates=[];$('jumpPopup').classList.add('hidden');selectedJump=null;jumpCandidates=[];$('hideMarkedJumps').disabled=referenceActive();updateJumpPanel();renderMovement(true);renderRadii();});
function referenceVisible(j){if(shortJumpHidden(j.a,j.b)||radiusOverlapHidden(j.a,j.b))return false;let raw=$('maxJumpKm').value.trim(),limit=Number(raw);if(raw!==''&&Number.isFinite(limit)&&limit>=0&&TrajectoryCore.meters(j.a,j.b)<limit*1000)return false;if(timeFilterFrom!==null||timeFilterTo!==null){if(!Number.isFinite(j.a.time)||!Number.isFinite(j.b.time))return false;if(timeFilterFrom!==null&&(j.a.time<timeFilterFrom||j.b.time<timeFilterFrom))return false;if(timeFilterTo!==null&&(j.a.time>timeFilterTo||j.b.time>timeFilterTo))return false;}return true;}
function drawReferenceSVG(svg,xy,ns){let defs=document.createElementNS(ns,'defs');svg.append(defs);activeReferenceJumps().forEach((j,i)=>{if(!referenceVisible(j))return;let a=xy(j.a.lat,j.a.lon),b=xy(j.b.lat,j.b.lon),dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy),path;if(len<0.2){path=document.createElementNS(ns,'circle');path.setAttribute('cx',b[0]);path.setAttribute('cy',b[1]);path.setAttribute('r','3');path.setAttribute('fill',movementColor);path.setAttribute('class','reference-zero-jump');}else{let curve=Math.min(len*.18,90),cx=(a[0]+b[0])/2-dy/len*curve,cy=(a[1]+b[1])/2+dx/len*curve;path=document.createElementNS(ns,'path');path.setAttribute('d',viewMode==='arcs'?`M ${a[0]} ${a[1]} Q ${cx} ${cy} ${b[0]} ${b[1]}`:`M ${a[0]} ${a[1]} L ${b[0]} ${b[1]}`);path.setAttribute('fill','none');if(useGradient()){let grad=document.createElementNS(ns,'linearGradient');grad.id='ref-grad-'+i;grad.setAttribute('gradientUnits','userSpaceOnUse');for(let [k,v] of [['x1',a[0]],['y1',a[1]],['x2',b[0]],['y2',b[1]]])grad.setAttribute(k,v);for(let [offset,color] of [['0%',arcStart],['100%',arcEnd]]){let st=document.createElementNS(ns,'stop');st.setAttribute('offset',offset);st.setAttribute('stop-color',color);grad.append(st);}defs.append(grad);path.setAttribute('stroke',`url(#ref-grad-${i})`);}else path.setAttribute('stroke',movementColor);path.setAttribute('stroke-width','2');path.setAttribute('class','reference-jump');}svg.append(path);});}
function renderReferenceLeaflet(){let layer=L.Layer.extend({onAdd(m){this.map=m;this.canvas=L.DomUtil.create('canvas','trajectory-arcs');let pane=m.getPanes().overlayPane;pane.insertBefore(this.canvas,pane.firstChild);this.paint=this.paint.bind(this);m.on('move zoom resize',this.paint);this.paint();},onRemove(m){m.off('move zoom resize',this.paint);this.canvas.remove();},paint(){let size=this.map.getSize(),ratio=window.devicePixelRatio||1,c=this.canvas;c.width=Math.round(size.x*ratio);c.height=Math.round(size.y*ratio);c.style.width=size.x+'px';c.style.height=size.y+'px';L.DomUtil.setPosition(c,this.map.containerPointToLayerPoint([0,0]));let ctx=c.getContext('2d');ctx.setTransform(ratio,0,0,ratio,0,0);ctx.lineCap='round';for(let j of activeReferenceJumps()){if(!referenceVisible(j))continue;let a=this.map.latLngToContainerPoint([j.a.lat,j.a.lon]),b=this.map.latLngToContainerPoint([j.b.lat,j.b.lon]);if(![a.x,a.y,b.x,b.y].every(Number.isFinite))continue;let dx=b.x-a.x,dy=b.y-a.y,len=Math.hypot(dx,dy);if(!Number.isFinite(len))continue;ctx.beginPath();if(len<.5){ctx.fillStyle=movementColor;ctx.arc(b.x,b.y,3,0,Math.PI*2);ctx.fill();continue;}let curve=Math.min(len*.18,120),cx=(a.x+b.x)/2-dy/len*curve,cy=(a.y+b.y)/2+dx/len*curve;if(useGradient()){let g=ctx.createLinearGradient(a.x,a.y,b.x,b.y);g.addColorStop(0,arcStart);g.addColorStop(1,arcEnd);ctx.strokeStyle=g;}else ctx.strokeStyle=movementColor;ctx.lineWidth=2;ctx.moveTo(a.x,a.y);if(viewMode==='arcs')ctx.quadraticCurveTo(cx,cy,b.x,b.y);else ctx.lineTo(b.x,b.y);ctx.stroke();}}});movementLayer=new layer().addTo(map);}
function selectReferenceJumpAt(x,y,project,curveMax,tolerance){let hits=[];function segment(px,py,a,b){let dx=b.x-a.x,dy=b.y-a.y,den=dx*dx+dy*dy,t=den?Math.max(0,Math.min(1,((px-a.x)*dx+(py-a.y)*dy)/den)):0;return Math.hypot(px-(a.x+t*dx),py-(a.y+t*dy));}activeReferenceJumps().forEach((j,i)=>{if(!referenceVisible(j))return;let a=project(j.a),b=project(j.b),dx=b.x-a.x,dy=b.y-a.y,len=Math.hypot(dx,dy),best=Infinity;if(len<.5)best=Math.hypot(x-b.x,y-b.y);else if(viewMode==='line')best=segment(x,y,a,b);else{let curve=Math.min(len*.18,curveMax),c={x:(a.x+b.x)/2-dy/len*curve,y:(a.y+b.y)/2+dx/len*curve},last=a;for(let k=1;k<=16;k++){let t=k/16,u=1-t,now={x:u*u*a.x+2*u*t*c.x+t*t*b.x,y:u*u*a.y+2*u*t*c.y+t*t*b.y};best=Math.min(best,segment(x,y,last,now));last=now;}}if(best<=tolerance)hits.push({i,distance:best});});hits.sort((a,b)=>a.distance-b.distance);referenceCandidates=hits.map(x=>x.i);referencePosition=0;if(referenceCandidates.length){$('jumpPopup').classList.remove('hidden');renderReferencePopup();}else{$('jumpPopup').classList.add('hidden');renderRadii();renderSelectedJumpHighlight();}}
function renderReferencePopup(){let j=activeReferenceJumps()[referenceCandidates[referencePosition]],holder=$('jumpPopupContent');holder.replaceChildren();if(!j){$('jumpPopup').classList.add('hidden');renderRadii();renderSelectedJumpHighlight();return;}activateSelectionRadii();renderSelectedJumpHighlight();let p=document.createElement('p'),gap=Number.isFinite(j.a.time)&&Number.isFinite(j.b.time)?((j.b.time-j.a.time)/1000).toFixed(3)+' s':'unavailable';p.textContent=`Original jump: step ${j.a.step} -> ${j.b.step} | ${(TrajectoryCore.meters(j.a,j.b)/1000).toFixed(2)} km | time difference ${gap}`;holder.append(p);let note=document.createElement('p');note.className='jump-popup-note';note.textContent=`${referencePosition+1} of ${referenceCandidates.length} match(es). From is the immediately preceding original record. Zero-distance jumps are dots.`;holder.append(note);if(referenceCandidates.length>1){let nav=document.createElement('div');nav.className='jump-popup-nav';for(let [label,delta] of [['Previous match',-1],['Next match',1]]){let button=document.createElement('button');button.type='button';button.textContent=label;button.addEventListener('click',()=>{referencePosition=(referencePosition+delta+referenceCandidates.length)%referenceCandidates.length;renderReferencePopup();});nav.append(button);}holder.append(nav);}let table=document.createElement('table'),header=document.createElement('tr');for(let value of ['Field','From','To']){let th=document.createElement('th');th.textContent=value;header.append(th);}table.append(header);for(let key of new Set([...Object.keys(j.a.record||{}),...Object.keys(j.b.record||{})])){let row=document.createElement('tr');for(let val of [key,j.a.record?.[key],j.b.record?.[key]]){let cell=document.createElement('td');cell.textContent=val===undefined||val===''?'?':val;row.append(cell);}table.append(row);}holder.append(table);}
function renderImportedTrajectory(){clearLayer(importedTrajectoryLayer);importedTrajectoryLayer=null;let show=$('showImportedTrajectory').checked&&importedTrajectory.length>0;$('importedTrajectoryLegend').classList.toggle('hidden',!show);document.querySelector('.line.imported-trajectory').style.background=$('importedTrajectoryColor').value;if(map&&show)importedTrajectoryLayer=L.polyline(importedTrajectory,{color:$('importedTrajectoryColor').value,weight:3,opacity:.9,interactive:false}).addTo(map);if(!map)drawFallback();}
$('trajectoryFile').addEventListener('change',async e=>{let file=e.target.files[0];if(!file)return;try{let data=JSON.parse(await file.text());let lines=parseTrajectoryGeoJSON(data);importedTrajectory=lines;$('showImportedTrajectory').checked=true;$('clearImportedTrajectory').disabled=false;$('trajectoryImportStatus').textContent=`${file.name}: ${lines.length.toLocaleString()} line(s) imported.`;$('map-empty').classList.add('hidden');$('fit').disabled=false;renderImportedTrajectory();fit();}catch(err){$('trajectoryImportStatus').textContent='Could not import road route: '+err.message;}finally{e.target.value='';}});
for(let id of ['showImportedTrajectory','importedTrajectoryColor'])$(id).addEventListener(id==='showImportedTrajectory'?'change':'input',renderImportedTrajectory);
$('clearImportedTrajectory').addEventListener('click',()=>{importedTrajectory=[];$('clearImportedTrajectory').disabled=true;$('trajectoryImportStatus').textContent='GeoJSON road routes display as a separate overlay.';$('fit').disabled=points.filter(p=>p.validCoord).length===0;$('map-empty').classList.toggle('hidden',points.some(p=>p.validCoord));renderImportedTrajectory();});
$('file').addEventListener('change',e=>loadFile(e.target.files[0]));let drop=$('drop');['dragenter','dragover'].forEach(type=>drop.addEventListener(type,e=>{e.preventDefault();drop.classList.add('drag');}));['dragleave','drop'].forEach(type=>drop.addEventListener(type,e=>{e.preventDefault();drop.classList.remove('drag');}));drop.addEventListener('drop',e=>loadFile(e.dataTransfer.files[0]));$('fit').addEventListener('click',fit);
$('detect').addEventListener('click',()=>{cancelNames();showError('');let duration=Number($('duration').value),radius=Number($('radius').value),gap=Number($('gap').value);if(!Number.isFinite(duration)||duration<1||duration>1440||!Number.isFinite(radius)||radius<25||radius>50000||!Number.isFinite(gap)||gap<1||gap>1440){showError('Use duration and gap between 1 and 1440 minutes, and a radius between 25 and 50,000 meters.');return;}invalidateRoute();stops=TrajectoryCore.detectStops(points,{duration,radius,gap,uncertainty:$('uncertainty').checked});drawFallback();clearLayer(stopLayer);if(map)stopLayer=L.layerGroup().addTo(map);$('stopCount').textContent=stops.length.toLocaleString();$('stopBadge').textContent=stops.length;$('route').disabled=stops.length<2;$('export').disabled=!stops.length;$('nameStops').disabled=!stops.length;$('nameStatus').textContent='Sends estimated stop coordinates to Photon; names are approximate.';let holder=$('stops');holder.innerHTML='';holder.className='';if(!stops.length){holder.className='stops-empty';holder.innerHTML='<span class="empty-small">⌾</span><div><strong>No stops found</strong><p>Try a shorter minimum duration or a larger radius.</p></div>';return;}stops.forEach((s,i)=>{let item=document.createElement('div');item.className='stop-row';let num=document.createElement('span');num.className='stop-num';num.textContent=i+1;let info=document.createElement('div');let title=document.createElement('strong');title.textContent=`Stop ${i+1} · ${s.lat.toFixed(5)}, ${s.lon.toFixed(5)}`;let sub=document.createElement('small');sub.textContent=`${fmtTime(s.start)} – ${fmtTime(s.end)} · ${s.count} records`;info.append(title,sub);let place=document.createElement('small');place.className='place-name';place.textContent='Place name not looked up';info.append(place);s.placeNode=place;let duration=document.createElement('span');duration.className='stop-time';duration.textContent=Math.round((s.end-s.start)/60000)+' min';item.append(num,info,duration);item.addEventListener('click',()=>{if(map)map.setView([s.lat,s.lon],12);});holder.append(item);if(map){let icon=L.divIcon({className:'pin',html:String(i+1),iconSize:[24,24],iconAnchor:[12,12]});let popup=document.createElement('div');popup.textContent=`Stop ${i+1}: ${fmtTime(s.start)} to ${fmtTime(s.end)} · ${s.count} records`;L.marker([s.lat,s.lon],{icon}).bindPopup(popup).addTo(stopLayer);}});});
for(let id of ['duration','radius','gap','uncertainty'])$(id).addEventListener('change',()=>{if(stops.length)resetStops();});
async function routeFetch(url,signal){let child=new AbortController(),timedOut=false;let cancel=()=>child.abort();if(signal.aborted)throw new DOMException('Cancelled','AbortError');signal.addEventListener('abort',cancel,{once:true});let timer=setTimeout(()=>{timedOut=true;child.abort();},45000);try{return await fetch(url,{signal:child.signal});}catch(error){if(timedOut)throw Error('The routing service timed out. Please try again.');throw error;}finally{clearTimeout(timer);signal.removeEventListener('abort',cancel);}}
async function readRouteResponse(response,service){let data;try{data=await response.json();}catch(error){throw Error(`${service} returned an unreadable response (HTTP ${response.status}).`);}if(!response.ok){let detail=typeof data.error==='string'?data.error:typeof data.message==='string'?data.message:'';throw Error(`${service} returned HTTP ${response.status}${detail?': '+detail:''}`);}return data;}
function validateRoadLine(line){
 if(!Array.isArray(line)||line.length<2||line.some(p=>!Array.isArray(p)||p.length<2||!Number.isFinite(p[0])||!Number.isFinite(p[1])||Math.abs(p[0])>90||Math.abs(p[1])>180))throw Error('Routing service returned invalid road coordinates.');
 return line;
}
function decodePolyline6(text){let coords=[],i=0,lat=0,lon=0;function read(){let value=0,shift=0,byte;do{if(i>=text.length||shift>30)throw Error('Invalid route geometry');byte=text.charCodeAt(i++)-63;if(byte<0||byte>63)throw Error('Invalid route geometry');value|=(byte&31)<<shift;shift+=5;}while(byte>=32);return value&1?~(value>>1):value>>1;}while(i<text.length){lat+=read();lon+=read();coords.push([lat/1e6,lon/1e6]);}return coords;}
$('routeMode').addEventListener('change',()=>{invalidateRoute();$('route').disabled=stops.length<2;$('route').firstChild.textContent='Calculate road routes ';});
$('exportCalculatedRoute').addEventListener('click',()=>{if(!fallbackRoutes.length)return;let route={type:'FeatureCollection',name:'Calculated road route between detected stops',description:'Calculated route geometry, not the full road network or a verified actual trajectory.',features:fallbackRoutes.map((segment,index)=>({type:'Feature',geometry:{type:'LineString',coordinates:segment.map(p=>[p[1],p[0]])},properties:{segment:index+1,preference:calculatedRouteMode,total_route_distance_m:calculatedRouteDistanceM}}))};let link=document.createElement('a');link.href=URL.createObjectURL(new Blob([JSON.stringify(route)],{type:'application/geo+json'}));link.download='calculated_road_route.geojson';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);});
$('route').addEventListener('click',async()=>{if(stops.length<2)return;showError('');invalidateRoute();request=new AbortController();let active=request,mode=$('routeMode').value;$('route').disabled=true;$('route').firstChild.textContent='Calculating road routes ';try{let total=0,lines=[],legs=[];let batchStep=mode==='shortest'?9:24;let lastValhallaRequest=0;for(let start=0;start<stops.length-1;start+=batchStep){let batch=stops.slice(start,Math.min(start+batchStep+1,stops.length));$('routeStatus').classList.remove('hidden');$('routeStatus').textContent=`Calculating legs ${start+1}-${start+batch.length-1} of ${stops.length-1}...`;let response,data;if(mode==='shortest'){let unique=[batch[0]],legIndexes=[];for(let j=1;j<batch.length;j++){let prev=batch[j-1],cur=batch[j];if(prev.lat.toFixed(6)===cur.lat.toFixed(6)&&prev.lon.toFixed(6)===cur.lon.toFixed(6)){legIndexes.push(-1);}else{unique.push(cur);legIndexes.push(unique.length-2);}}let routed=[];if(unique.length>1){let payload={locations:unique.map(s=>({lat:s.lat,lon:s.lon,type:'break'})),costing:'auto',costing_options:{auto:{shortest:true}},units:'kilometers'};let url='https://valhalla1.openstreetmap.de/route?json='+encodeURIComponent(JSON.stringify(payload));let pause=Math.max(0,1100-(Date.now()-lastValhallaRequest));if(pause)await new Promise(resolve=>setTimeout(resolve,pause));if(active.signal.aborted)throw new DOMException('Cancelled','AbortError');lastValhallaRequest=Date.now();response=await routeFetch(url,active.signal);data=await readRouteResponse(response,'Valhalla');if(data.error||!data.trip||!Array.isArray(data.trip.legs)||data.trip.legs.length!==unique.length-1)throw Error(data.error||'No complete shortest-distance route was found.');for(let leg of data.trip.legs){if(typeof leg.shape!=='string'||!Number.isFinite(leg.summary?.length))throw Error('Valhalla returned an incomplete route.');let line=validateRoadLine(decodePolyline6(leg.shape));lines.push(line);let distance=leg.summary.length*1000;total+=distance;routed.push({distance});}}for(let j of legIndexes)legs.push(j===-1?{distance:0}:routed[j]);}else{let coords=batch.map(s=>`${s.lon.toFixed(6)},${s.lat.toFixed(6)}`).join(';');response=await routeFetch(`https://router.project-osrm.org/route/v1/driving/${coords}?overview=full&geometries=geojson&steps=false`,active.signal);data=await readRouteResponse(response,'OSRM');if(data.code!=='Ok'||!data.routes?.length)throw Error(data.message||'No fastest route was found.');let route=data.routes[0];if(!Number.isFinite(route.distance)||!Array.isArray(route.geometry?.coordinates)||!Array.isArray(route.legs))throw Error('OSRM returned an incomplete route.');total+=route.distance;lines.push(validateRoadLine(route.geometry.coordinates.map(c=>Array.isArray(c)?[c[1],c[0]]:null)));legs.push(...route.legs);}}if(request!==active)return;fallbackRoutes=lines;calculatedRouteMode=mode;calculatedRouteDistanceM=total;$('exportCalculatedRoute').disabled=lines.length===0;drawFallback();if(map&&lines.length){routeLayer=L.layerGroup(lines.map(line=>L.polyline(line,{color:routeColor,weight:4,opacity:.9}))).addTo(map);map.fitBounds(routeLayer.getBounds?routeLayer.getBounds():L.latLngBounds(lines.flat()),{padding:[35,35],maxZoom:14});}$('distance').textContent=(total/1000).toFixed(1)+' km';$('routeStatus').textContent=`Route calculated: ${legs.length} legs.`;$('routeLabel').textContent=`${legs.length} driving legs ? ${mode==='shortest'?'shortest-distance (Valhalla)':'fastest (OSRM)'}`;document.querySelectorAll('.stop-row').forEach((row,i)=>{if(i>0&&Number.isFinite(legs[i-1]?.distance)){let label=document.createElement('small');label.className='leg-distance';label.textContent=`From stop ${i}: ${(legs[i-1].distance/1000).toFixed(1)} km driving`;row.children[1].append(label);}});}catch(e){if(e.name!=='AbortError'){let message='Could not calculate the road route. '+e.message;$('routeStatus').classList.remove('hidden');$('routeStatus').textContent=message;showError(message);}}finally{if(request===active){request=null;$('route').disabled=stops.length<2;$('route').firstChild.textContent='Calculate road routes ';}}});
function cancelNames(){if(geoRun)geoRun.abort();geoRun=null;if($('nameStops')){$('nameStops').disabled=!stops.length;$('nameStops').textContent='Find place names';}}
$('nameStops').addEventListener('click',async()=>{if(!stops.length)return;cancelNames();showError('');let controller=new AbortController();geoRun=controller;let snapshot=stops.slice(),success=0,failed=0;$('nameStops').disabled=true;$('nameStops').textContent='Looking up names...';for(let i=0;i<snapshot.length;i++){if(controller.signal.aborted||geoRun!==controller)return;let stop=snapshot[i],key=stop.lat.toFixed(4)+','+stop.lon.toFixed(4);$('nameStatus').textContent=`Looking up ${i+1} of ${snapshot.length}...`;try{let name=placeCache.get(key);if(!name){let wait=Math.max(0,1200-(Date.now()-geoLast));if(wait)await new Promise(resolve=>setTimeout(resolve,wait));if(controller.signal.aborted||geoRun!==controller)return;geoLast=Date.now();let url=`https://photon.komoot.io/reverse?lat=${encodeURIComponent(stop.lat.toFixed(4))}&lon=${encodeURIComponent(stop.lon.toFixed(4))}&limit=1`;let response=await fetch(url,{signal:controller.signal});if(!response.ok)throw Error(`Lookup returned ${response.status}`);let data=await response.json();let props=data.features?.[0]?.properties;if(!props)throw Error('No nearby name found');let locality=props.city||props.town||props.village||props.district||props.county;name=[props.name,locality,props.country].filter((x,j,a)=>typeof x==='string'&&x.trim()&&a.indexOf(x)===j).join(', ')||props.state;if(!name)throw Error('No nearby name found');placeCache.set(key,name);}if(controller.signal.aborted||geoRun!==controller)return;stop.placeName=name;stop.placeNode.textContent='Near: '+name;success++;}catch(e){if(e.name==='AbortError')return;stop.placeNode.textContent='Name unavailable';failed++;}}if(geoRun===controller){geoRun=null;$('nameStops').disabled=false;$('nameStops').textContent='Find place names';$('nameStatus').textContent=`${success} named, ${failed} unavailable. Names are approximate ? ? OpenStreetMap contributors via Photon.`;}});
$('export').addEventListener('click',()=>{let csv=v=>{let x=String(v??'');if(/^[\s]*[=+@-]/.test(x))x="'"+x;return '"'+x.replace(/"/g,'""')+'"';};let lines=['stop,latitude,longitude,place_name_approximate,start_utc,end_utc,duration_minutes,records,first_step,last_step'];stops.forEach((s,i)=>lines.push([i+1,s.lat,s.lon,csv(s.placeName||''),new Date(s.start).toISOString(),new Date(s.end).toISOString(),((s.end-s.start)/60000).toFixed(1),s.count,csv(s.firstStep),csv(s.lastStep)].join(',')));let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/csv'}));a.download='detected_stops.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);});
// Playback is a relative-progress visualization, not a timestamp-based estimate.
let playState={running:false,progress:0,last:null,frame:null,jumps:[],route:[],distance:0,legs:[],syncReason:"",timeWindow:null,lastTimePaint:0,timeline:[],stopMoments:[],visitedStops:new Set(),holdUntil:0,jumpMarker:null,roadMarker:null,anchorMarker:null,targetMarker:null};
// Snapshot binned jump-distance activity for the selected playback range.
let movementOverviewBins=new Float64Array(160);
function updateMovementOverview(jumps,from,to){
 movementOverviewBins=new Float64Array(160);
 if(!Number.isFinite(from)||!Number.isFinite(to)||to<=from){drawMovementOverview();return;}
 for(let jump of jumps){
  if(!Number.isFinite(jump.a.time)||!Number.isFinite(jump.b.time))continue;
  let t=Math.max(jump.a.time,jump.b.time);if(t<from||t>to||Math.min(jump.a.time,jump.b.time)<from)continue;
  let index=Math.min(159,Math.floor((t-from)/(to-from)*160)),meters=TrajectoryCore.meters(jump.a,jump.b);
  if(Number.isFinite(meters)&&meters>0)movementOverviewBins[index]+=meters;
 }
 drawMovementOverview();
}
function drawMovementOverview(){
 let canvas=$('movementOverview'),box=canvas.getBoundingClientRect();if(!box.width||!box.height)return;
 let ratio=window.devicePixelRatio||1,width=Math.round(box.width*ratio),height=Math.round(box.height*ratio);
 if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
 let ctx=canvas.getContext('2d');if(!ctx)return;ctx.clearRect(0,0,width,height);
 let max=Math.max(...movementOverviewBins);if(!max)return;
 let progress=Number($('playProgress').value)/1000,barWidth=width/movementOverviewBins.length;
 for(let i=0;i<movementOverviewBins.length;i++){
  let magnitude=movementOverviewBins[i];if(!magnitude)continue;
  let h=Math.max(1,Math.log1p(magnitude)/Math.log1p(max)*(height-4*ratio));
  ctx.fillStyle=(i+.5)/movementOverviewBins.length<=progress?'#287d83':'#a9c4c0';
  ctx.fillRect(i*barWidth,height-h,Math.max(1,barWidth-1*ratio),h);
 }
}
function refreshMovementOverview(){
 if(playState.timeWindow)return;
 let from=rangeStart===null?NaN:rangeStart+Number($('timeFrom').value),to=rangeStart===null?NaN:rangeStart+Number($('timeTo').value);
 updateMovementOverview(playbackJumps(),from,to);
}
function playbackJumps(){
 if(referenceActive())return activeReferenceJumps().filter(referenceVisible);
 let valid=points.filter(p=>p.validCoord),jumps=[];
 for(let i=1;i<valid.length;i++)if(!jumpHidden(valid,i))jumps.push({a:valid[i-1],b:valid[i]});
 return jumps;
}
function playbackRoad(){
 let lines=fallbackRoutes.length?fallbackRoutes:($('showImportedTrajectory').checked?importedTrajectory:[]),segments=[],total=0;
 for(let line of lines)for(let i=1;i<line.length;i++){
  let a=line[i-1],b=line[i],distance=TrajectoryCore.meters({lat:a[0],lon:a[1]},{lat:b[0],lon:b[1]});
  if(Number.isFinite(distance)&&distance>0){segments.push({a,b,start:total,end:total+distance});total+=distance;}
 }
 return {segments,total};
}
// Match ordered stop centres to ordered vertices on the road route. A routing
// service may snap a stop to a nearby road, so reject clearly unrelated routes.
function playbackStopLegs(jumps,road){
 if(stops.length<2)return {legs:[],reason:'Detect at least two stops to synchronize.'};
 if(!road.segments.length)return {legs:[],reason:'Calculate or import a road route to synchronize.'};
 let candidates=stops.filter(s=>(timeFilterFrom===null||s.start>=timeFilterFrom)&&(timeFilterTo===null||s.end<=timeFilterTo));
 if(candidates.length<2)return {legs:[],reason:'Fewer than two stops in the selected time range.'};
 let positions=[],search=0,source=referenceActive()?referenceSource:points;
 if(!source)return {legs:[],reason:'Original movement records are unavailable.'};
 for(let stop of candidates){
  let found=-1;for(let i=search;i<source.length;i++)if(String(source[i].step)===String(stop.firstStep)){found=i;break;}
  if(found<0)return {legs:[],reason:'Could not match stops to movement records.'};
  positions.push(source[found].sourceRecord);stop.playbackFirst=source[found].sourceRecord;let last=found;while(last+1<source.length&&String(source[last].step)!==String(stop.lastStep))last++;stop.playbackLast=String(source[last].step)===String(stop.lastStep)?source[last].sourceRecord:stop.playbackFirst;search=found+1;
 }
 let vertices=[{coord:road.segments[0].a,distance:0}];
 for(let seg of road.segments)vertices.push({coord:seg.b,distance:seg.end});
 let matched=[],first=0;
 for(let stop of candidates){
  let best=-1,nearest=Infinity;
  for(let i=first;i<vertices.length;i++){
   let c=vertices[i].coord,d=TrajectoryCore.meters(stop,{lat:c[0],lon:c[1]});
   if(d<nearest){nearest=d;best=i;}
  }
  if(best<0||nearest>5000){matched.push(null);continue;}
  matched.push(vertices[best].distance);first=best;
 }
 let legs=[];
 for(let i=1;i<candidates.length;i++){
  let start=positions[i-1],end=positions[i],part=jumps.filter(j=>j.b.sourceRecord>start&&j.b.sourceRecord<=end);
  legs.push({a:candidates[i-1],b:candidates[i],jumps:part,start:matched[i-1],end:matched[i],aMatched:matched[i-1]!==null,bMatched:matched[i]!==null});
 }
 return {legs,reason:''};
}
function playbackRoadPoint(progress){
 let route=playState.route;if(!route.length)return null;
 let target=progress*playState.distance,lo=0,hi=route.length-1;
 while(lo<hi){let mid=(lo+hi)>>1;if(route[mid].end<target)lo=mid+1;else hi=mid;}
 let seg=route[lo],f=Math.max(0,Math.min(1,(target-seg.start)/(seg.end-seg.start)));
 return [seg.a[0]+(seg.b[0]-seg.a[0])*f,seg.a[1]+(seg.b[1]-seg.a[1])*f];
}
function clearPlaybackMarkers(){
 if(map){for(let key of ['jumpMarker','roadMarker','anchorMarker','targetMarker']){if(playState[key])map.removeLayer(playState[key]);playState[key]=null;}}
 else if(fallbackSVG)fallbackSVG.querySelectorAll('.playback-marker').forEach(e=>e.remove());
 $('playbackAnchorLegend').classList.add('hidden');$('playbackTargetLegend').classList.add('hidden');
}
function playbackMarker(key,position,color){
 if(!position)return;
 if(map){if(!playState[key])playState[key]=L.circleMarker(position,{radius:key==='jumpMarker'?10:6,color:'#fff',weight:2,fillColor:color,fillOpacity:1,interactive:false}).addTo(map);else playState[key].setLatLng(position);}
 else if(fallbackSVG&&fallbackProject){let point=fallbackProject(position[0],position[1]),circle=document.createElementNS('http://www.w3.org/2000/svg','circle');circle.setAttribute('class','playback-marker');circle.setAttribute('cx',point[0]);circle.setAttribute('cy',point[1]);circle.setAttribute('r',key==='jumpMarker'?'10':'6');circle.setAttribute('fill',color);circle.setAttribute('stroke','#fff');circle.setAttribute('stroke-width','2');fallbackSVG.append(circle);}
}
function paintPlaybackAnchor(position){
 $('playbackAnchorLegend').classList.toggle('hidden',!position);
 if(map){
  if(!position){if(playState.anchorMarker)map.removeLayer(playState.anchorMarker);playState.anchorMarker=null;return;}
  if(!map.getPane('playbackAnchorPane')){let pane=map.createPane('playbackAnchorPane');pane.style.zIndex='650';pane.style.pointerEvents='none';}
  if(!playState.anchorMarker)playState.anchorMarker=L.circleMarker(position,{pane:'playbackAnchorPane',radius:21,color:'#ffe66a',weight:4,opacity:1,fill:false,dashArray:'5 4',interactive:false}).addTo(map);
  else playState.anchorMarker.setLatLng(position);
  if(playState.anchorMarker.bringToFront)playState.anchorMarker.bringToFront();
 }else if(position&&fallbackSVG&&fallbackProject){
  let point=fallbackProject(position[0],position[1]),ring=document.createElementNS('http://www.w3.org/2000/svg','circle');
  ring.setAttribute('class','playback-marker');ring.setAttribute('cx',point[0]);ring.setAttribute('cy',point[1]);ring.setAttribute('r','21');ring.setAttribute('fill','none');ring.setAttribute('stroke','#ffe66a');ring.setAttribute('stroke-width','4');ring.setAttribute('stroke-dasharray','5 4');fallbackSVG.append(ring);
 }
}
let playbackWindowHours=8;
function paintPlaybackTarget(position){
 $('playbackTargetLegend').classList.toggle('hidden',!position);
 if(map){
  if(!position){if(playState.targetMarker)map.removeLayer(playState.targetMarker);playState.targetMarker=null;return;}
  if(!map.getPane('playbackAnchorPane')){let pane=map.createPane('playbackAnchorPane');pane.style.zIndex='650';pane.style.pointerEvents='none';}
  if(!playState.targetMarker)playState.targetMarker=L.circleMarker(position,{pane:'playbackAnchorPane',radius:25,color:'#29d8ff',weight:4,opacity:1,fill:false,interactive:false}).addTo(map);
  else playState.targetMarker.setLatLng(position);
  if(playState.targetMarker.bringToFront)playState.targetMarker.bringToFront();
 }else if(position&&fallbackSVG&&fallbackProject){
  let xy=fallbackProject(position[0],position[1]),ring=document.createElementNS('http://www.w3.org/2000/svg','circle');
  ring.setAttribute('class','playback-marker playback-target');ring.setAttribute('cx',xy[0]);ring.setAttribute('cy',xy[1]);ring.setAttribute('r','25');ring.setAttribute('fill','none');ring.setAttribute('stroke','#29d8ff');ring.setAttribute('stroke-width','4');fallbackSVG.append(ring);
 }
}
function advancePlaybackTime(force=false){
 let w=playState.timeWindow;if(!w||rangeStart===null)return;
 let now=performance.now();if(!force&&now-playState.lastTimePaint<250)return;
 playState.lastTimePaint=now;
 let end=Math.round(w.from+(w.to-w.from)*playState.progress);
 $('timeFrom').value=String(Math.max(w.from,end-playbackWindowHours*60*60*1000));
 $('timeTo').value=String(end);
 updateTimeFilter('timeTo');
}
// Reveal a jump only once both of its timestamps are within the time filter.
// Prefix maxima preserve file order even if timestamps are out of order.
function makePlaybackTimeline(jumps,window){
 if(!window)return [];
 let start=rangeStart+window.from,end=rangeStart+window.to;
 let events=jumps.map((jump,index)=>({jump,index,time:Math.max(jump.a.time,jump.b.time)}))
  .filter(e=>Number.isFinite(e.jump.a.time)&&Number.isFinite(e.jump.b.time)&&e.jump.a.time>=start&&e.jump.b.time>=start&&e.time<=end)
  .sort((a,b)=>a.time-b.time||a.index-b.index);
 let best=-1;for(let event of events){best=Math.max(best,event.index);event.best=best;}
 return events;
}
function playbackAtTime(){
 let events=playState.timeline;if(!playState.timeWindow)return null;
 let cursor=rangeStart+Number($('timeTo').value),lo=0,hi=events.length;
 while(lo<hi){let mid=(lo+hi)>>1;if(events[mid].time<=cursor)lo=mid+1;else hi=mid;}
 if(!lo)return null;
 let start=rangeStart+Number($('timeFrom').value);
 for(let i=events[lo-1].best;i>=0;i--){let jump=playState.jumps[i];if(Number.isFinite(jump.a.time)&&Number.isFinite(jump.b.time)&&jump.a.time>=start&&jump.b.time>=start&&jump.a.time<=cursor&&jump.b.time<=cursor)return jump;}
 return null;
}
function paintPlayback(){
 if(!map)clearPlaybackMarkers();
 let n=playState.jumps.length;if(!n)return;
 let road=null,jumpPosition=null,anchorPosition=null,targetPosition=null,message='',cursor=playState.timeWindow?rangeStart+Number($('timeTo').value):null;
 let jump=playState.timeWindow?playbackAtTime():playState.jumps[Math.min(n-1,Math.floor(playState.progress*n))];
 let current=jump?jump.b:null;if(!current&&playState.timeWindow){let first=playState.jumps[0].a;if(Number.isFinite(first.time)&&first.time>=rangeStart+Number($('timeFrom').value)&&first.time<=cursor)current=first;}
 if(current){jumpPosition=[current.lat,current.lon];message=jump?`Jump ${jump.a.step} -> ${jump.b.step}`:`Starting at step ${current.step}`;}
 else message='No jump is visible at this time';
 if(playState.legs.length&&cursor!==null){
  let legs=playState.legs,leg=legs.find(l=>cursor>=l.a.start&&cursor<l.b.start);
  if(!leg)leg=cursor<legs[0].a.start?legs[0]:legs[legs.length-1];
  let duration=leg.b.start-leg.a.end,phase=duration>0?Math.max(0,Math.min(1,(cursor-leg.a.end)/duration)):(cursor>=leg.b.start?1:0);
  let inRange=cursor>=legs[0].a.start&&cursor<=legs[legs.length-1].b.end;
  if(inRange&&leg.aMatched&&leg.bMatched)road=playbackRoadPoint((leg.start+(leg.end-leg.start)*phase)/playState.distance);
  else message+=' | Road marker unavailable: this section cannot be matched to both stops';
  let anchor=null,number=0;
  for(let i=0;i<legs.length;i++){let stop=legs[i].a;if(cursor>=stop.start&&cursor<=stop.end){anchor=stop;number=i+1;break;}}
  let last=legs[legs.length-1].b;if(!anchor&&cursor>=last.start&&cursor<=last.end){anchor=last;number=legs.length+1;}
  // The estimated stop centre is an illustrative anchor, not an observed point.
  let anchorMatched=anchor&&(number<=legs.length?legs[number-1].aMatched:legs[legs.length-1].bMatched);
  if(anchorMatched){jumpPosition=[anchor.lat,anchor.lon];anchorPosition=jumpPosition;road=jumpPosition;message+=` | Estimated stop ${stops.indexOf(anchor)+1} (simulation anchor)`;}
  let targetStop=anchor?(number<=legs.length?legs[number-1].b:anchor):leg.b;targetPosition=[targetStop.lat,targetStop.lon];message+=` | Target: stop ${stops.indexOf(targetStop)+1}`;
 }else if(playState.legs.length){
  let count=playState.legs.length,scaled=playState.progress*count,index=Math.min(count-1,Math.floor(scaled));
  let leg=playState.legs[index],phase=playState.progress>=1?1:scaled-index;
  if(leg.aMatched&&leg.bMatched)road=playbackRoadPoint((leg.start+(leg.end-leg.start)*phase)/playState.distance);
  else message+=' | Road marker unavailable: this section cannot be matched to both stops';
 }else{if(playState.syncReason)message+=' | Road marker unavailable: '+playState.syncReason;}
 if(jumpPosition)playbackMarker('jumpMarker',jumpPosition,'#f2a900');
 else if(map&&playState.jumpMarker){map.removeLayer(playState.jumpMarker);playState.jumpMarker=null;}
 if(road)playbackMarker('roadMarker',road,'#17677a');
 else if(map&&playState.roadMarker){map.removeLayer(playState.roadMarker);playState.roadMarker=null;}
 paintPlaybackAnchor(anchorPosition);paintPlaybackTarget(targetPosition);
 $('playProgress').value=String(Math.round(playState.progress*1000));drawMovementOverview();$('playStatus').textContent=message;
}
function pausePlayback(){playState.running=false;playState.last=null;if(playState.frame!==null)cancelAnimationFrame(playState.frame);playState.frame=null;$('playSimulation').textContent='Play';}
function resetPlayback(restore=false){pausePlayback();if(restore===true&&playState.timeWindow){$('timeFrom').value=String(playState.timeWindow.from);$('timeTo').value=String(playState.timeWindow.to);updateTimeFilter();}playState.timeWindow=null;playState.timeline=[];playState.stopMoments=[];playState.visitedStops.clear();playState.holdUntil=0;playState.progress=0;playState.jumps=[];playState.route=[];playState.distance=0;playState.legs=[];clearPlaybackMarkers();$('playProgress').value='0';$('playProgress').disabled=true;$('resetSimulation').disabled=true;let available=points.filter(p=>p.validCoord).length>=2;$('playSimulation').disabled=!available;$('playStatus').textContent=available?'Ready. Yellow = jump; teal = road.':'Load movement data to play.';}
function playbackFrame(now){
 if(!playState.running)return;
 let forceTime=false;
 if(playState.last!==null&&now>=playState.holdUntil){
  let next=Math.min(1,playState.progress+(now-playState.last)/300000*Number($('playSpeed').value));
  let stop=playState.stopMoments.find(x=>!playState.visitedStops.has(x.id)&&x.progress>=playState.progress-1e-9&&x.progress<=next);
  if(stop){playState.progress=stop.progress;playState.visitedStops.add(stop.id);playState.holdUntil=now+600;forceTime=true;}
  else playState.progress=next;
 }
 playState.last=now;advancePlaybackTime(forceTime||playState.progress>=1);paintPlayback();
 if(playState.progress>=1&&now>=playState.holdUntil){pausePlayback();$('playSimulation').textContent='Replay';$('playStatus').textContent+=' - Finished';return;}
 playState.frame=requestAnimationFrame(playbackFrame);
}
$('playSimulation').addEventListener('click',()=>{
 if(playState.running){pausePlayback();return;}
 if(!playState.jumps.length||playState.progress>=1){
  if(playState.progress>=1&&playState.timeWindow){$('timeFrom').value=String(playState.timeWindow.from);$('timeTo').value=String(playState.timeWindow.to);updateTimeFilter();}
  playState.jumps=playbackJumps();let road=playbackRoad();playState.route=road.segments;playState.distance=road.total;let sync=playbackStopLegs(playState.jumps,road);playState.legs=sync.legs;playState.syncReason=sync.reason;playState.progress=0;playState.timeWindow=rangeStart!==null&&rangeSpan>0?{from:Number($('timeFrom').value),to:Number($('timeTo').value)}:null;playState.timeline=makePlaybackTimeline(playState.jumps,playState.timeWindow);updateMovementOverview(playState.jumps,playState.timeWindow?rangeStart+playState.timeWindow.from:NaN,playState.timeWindow?rangeStart+playState.timeWindow.to:NaN);playState.visitedStops.clear();playState.holdUntil=0;playState.stopMoments=[];if(playState.timeWindow&&playState.legs.length){let w=playState.timeWindow,span=w.to-w.from,stopsForPlayback=[playState.legs[0].a,...playState.legs.map(leg=>leg.b)];if(span>0)playState.stopMoments=stopsForPlayback.map((stop,id)=>({id,progress:(stop.start-(rangeStart+w.from))/span})).filter(x=>x.progress>=0&&x.progress<=1).sort((a,b)=>a.progress-b.progress);}playState.lastTimePaint=0;clearPlaybackMarkers();advancePlaybackTime(true);
  if(!playState.jumps.length){$('playStatus').textContent='No visible jumps to play. Adjust the filters.';return;}
 }
 $('playProgress').disabled=false;$('resetSimulation').disabled=false;playState.running=true;playState.last=null;$('playSimulation').textContent='Pause';paintPlayback();playState.frame=requestAnimationFrame(playbackFrame);
});
$('resetSimulation').addEventListener('click',()=>resetPlayback(true));
$('playWindowHours').addEventListener('change',()=>{
 let input=$('playWindowHours'),value=Number(input.value);
 if(!Number.isFinite(value)||value<0.01||value>87600){input.value=String(playbackWindowHours);$('playStatus').textContent='Enter a jump window between 0.01 and 87600 hours.';return;}
 playbackWindowHours=value;if(playState.timeWindow){advancePlaybackTime(true);paintPlayback();}
});

$('playProgress').addEventListener('input',()=>{playState.progress=Number($('playProgress').value)/1000;playState.last=null;playState.holdUntil=0;playState.visitedStops=new Set(playState.stopMoments.filter(x=>x.progress<playState.progress).map(x=>x.id));advancePlaybackTime(true);paintPlayback();});
for(let id of ['timeFrom','timeTo','clearTime','timeBack','timeForward','jumpSequence','hideMarkedJumps','maxJumpKm','file','referenceFile','trajectoryFile','clearImportedTrajectory','showImportedTrajectory','route','routeMode','detect']){
 let event=['timeFrom','timeTo','maxJumpKm'].includes(id)?'input':(['jumpSequence','hideMarkedJumps','file','referenceFile','trajectoryFile','showImportedTrajectory','routeMode'].includes(id)?'change':'click');
 $(id).addEventListener(event,resetPlayback);
}
// CSV and GeoJSON reads are asynchronous; update readiness after their handlers finish.
const oldLoadFile=loadFile;
loadFile=async function(file){await oldLoadFile(file);resetPlayback();};
resetPlayback();

// Folder import pairs files only within a directory and common filename prefix.
let folderPairs=[],folderTicket=0;
function findFolderPairs(files){
 let groups=new Map();
 for(let file of files){
  let path=(file.webkitRelativePath||file.name).replace(/\\/g,'/');
  if(!/\.csv$/i.test(path))continue;
  let split=path.lastIndexOf('/'),dir=split<0?'':path.slice(0,split),name=path.slice(split+1);
  if(dir.split('/').some(part=>part==='__MACOSX')||name.startsWith('._'))continue;
  let match=name.match(/^(?:(.*?)[_-])?(retained|labeled)\.csv$/i);
  if(!match)continue;
  let key=dir.toLowerCase()+'\n'+(match[1]||'').toLowerCase(),group=groups.get(key);
  if(!group){group={dir,prefix:match[1]||'',retained:[],original:[]};groups.set(key,group);}
  group[match[2].toLowerCase()==='retained'?'retained':'original'].push(file);
 }
 return [...groups.values()].filter(g=>g.retained.length===1&&g.original.length===1).map(g=>({retained:g.retained[0],original:g.original[0],name:(g.dir?g.dir+'/':'')+(g.prefix?g.prefix+' - ':'')+g.retained[0].name+' + '+g.original[0].name}));
}
async function loadFolderSelection(){
 let pair=folderPairs[Number($('folderPair').value)],status=$('folderStatus'),ticket=++folderTicket;if(!pair)return;
 status.textContent='Checking the two files...';$('loadFolderPair').disabled=true;
 try{
  if(pair.retained.size>20*1024*1024||pair.original.size>20*1024*1024)throw Error('Both files must be 20 MB or smaller.');
  let [retainedText,originalText]=await Promise.all([pair.retained.text(),pair.original.text()]);if(ticket!==folderTicket)return;
  let selected=TrajectoryCore.parseCSV(retainedText),source=TrajectoryCore.parseCSV(originalText);
  if(selected.filter(p=>p.validCoord).length<2)throw Error('The retained file needs at least two valid coordinates.');
  let byStep=indexReference(source),matched=matchReference(source,byStep,selected);
  if(matched.missing||matched.mismatch)throw Error(`Files do not match: ${matched.missing} missing step(s), ${matched.mismatch} coordinate/time mismatch(es).`);
  // Both files are validated before replacing the currently loaded trajectory.
  await loadFile(pair.retained);if(ticket!==folderTicket)return;
  referenceRequest++;referenceSource=source;referenceIndex=byStep;referenceName=pair.original.name;referencePreference='predecessors';
  fullOriginalJumps=[];for(let i=1;i<source.length;i++)if(source[i-1].validCoord&&source[i].validCoord)fullOriginalJumps.push({a:source[i-1],b:source[i]});
  applyReferenceMatches(matched);updateJumpPanel();renderMovement();fit();resetPlayback();refreshMovementOverview();captureDayData();let parent=(pair.original.webkitRelativePath||'').split('/').slice(-2,-1)[0];if(parent&&/^(?:labeled|retained|trace_labeled|trace_retained)\.csv$/i.test(pair.original.name))$('inspectionBaseName').value=inferInspectionBase(parent,parent);
  status.textContent=`Loaded ${pair.retained.name} and ${pair.original.name}. ${matched.jumps.length} original predecessors matched.`;
 }catch(error){if(ticket===folderTicket)status.textContent='Could not load pair: '+error.message;}
 finally{if(ticket===folderTicket)$('loadFolderPair').disabled=false;}
}
$('trajectoryFolder').addEventListener('change',e=>{
 folderTicket++;folderPairs=findFolderPairs(Array.from(e.target.files||[]));let select=$('folderPair');select.replaceChildren();
 folderPairs.forEach((pair,i)=>{let option=document.createElement('option');option.value=String(i);option.textContent=pair.name;select.append(option);});
 $('folderPairControls').classList.toggle('hidden',folderPairs.length<=1);
 if(!folderPairs.length){$('folderStatus').textContent='No unique retained/labeled pairs found. Use matching filenames in the same folder, such as retained.csv and labeled.csv.';}
 else if(folderPairs.length===1)loadFolderSelection();
 else $('folderStatus').textContent=`Found ${folderPairs.length} pairs. Select one and choose Load pair.`;
 e.target.value='';
});
$('loadFolderPair').addEventListener('click',loadFolderSelection);

// Refresh only for user changes, not the rolling playback filter.
for(let id of ['timeFrom','timeTo','clearTime','timeBack','timeForward','jumpSequence','hideMarkedJumps','maxJumpKm']){
 let event=['timeFrom','timeTo','maxJumpKm'].includes(id)?'input':(['jumpSequence','hideMarkedJumps'].includes(id)?'change':'click');
 $(id).addEventListener(event,()=>requestAnimationFrame(refreshMovementOverview));
}
$('resetSimulation').addEventListener('click',()=>requestAnimationFrame(refreshMovementOverview));
window.addEventListener('resize',drawMovementOverview);
const loadFileBeforeOverview=loadFile;
loadFile=async function(file){let before=points;await loadFileBeforeOverview(file);refreshMovementOverview();if(!daySwitchActive&&points!==before)captureDayData();};

// Keep the full files in memory; selecting a day builds a separate daily view.
let dayBase=null,daySwitchActive=false,dayTicket=0,inspectionLoadedDay=null;
function utcDay(point){return Number.isFinite(point.time)?new Date(point.time).toISOString().slice(0,10):null;}
function dayRows(records,day){return records.filter(p=>utcDay(p)===day);}
function updateDayChoices(preferred=''){
 let select=$('splitDay'),all=new Set();
 for(let p of dayBase?.loaded||[]){let day=utcDay(p);if(day)all.add(day);}
 for(let p of dayBase?.original||[]){let day=utcDay(p);if(day)all.add(day);}
 select.replaceChildren(new Option('All days',''));
 for(let day of [...all].sort()){let count=dayRows(dayBase.loaded,day).length;select.add(new Option(`${day} UTC (${count.toLocaleString()} loaded records)`,day));}
 select.disabled=all.size===0;select.value=all.has(preferred)?preferred:'';
 let invalid=dayBase.loaded.filter(p=>!Number.isFinite(p.time)).length;
 $('splitDayStatus').textContent=`${all.size} UTC day(s); ${invalid.toLocaleString()} loaded record(s) have invalid timestamps and remain in All days.`;
 updateDayButtons();
}
function captureDayData(){
 if(daySwitchActive||!points.length)return;
 dayBase={loaded:points,loadedName:currentFileName,original:referenceSource,originalName:referenceName};inspectionLoadedDay=null;
 $('inspectionBaseName').value=inferInspectionBase(dayBase.originalName,dayBase.loadedName);updateDayChoices();
}
function captureDayReference(){
 if(daySwitchActive||!dayBase)return;
 dayBase.original=referenceSource;dayBase.originalName=referenceName;
 let selected=$('splitDay').value;updateDayChoices(selected);
 if(selected)applyDaySelection();
}
function updateDayButtons(){
 let day=$('splitDay').value,dayReady=!!day&&day===inspectionLoadedDay;
 $('createInspectionFolder').disabled=!dayReady;
 $('markAllNonOverlapping').disabled=!dayReady||referenceActive()||points.filter(p=>p.validCoord).length<2;
 $('undoBulkNonOverlap').disabled=!dayReady||referenceActive()||!lastBulkMarks.some(([i,pair])=>markedJumps.get(i)===pair);
 $('importPointMarks').disabled=!dayReady;
 $('inspectJumps').disabled=!dayReady||!points.some(p=>p.validCoord);
 $('exportLabeledRecords').disabled=!dayReady||!points.length;$('exportRetainedRecords').disabled=!dayReady||!points.length;$('exportJumps').disabled=!dayReady||markedJumps.size+additionalJumps.size===0;
 $('exportAllDays').disabled=!dayBase||!dayBase.loaded.length;
 $('exportDayRetained').disabled=!day||!dayBase||!dayRows(dayBase.loaded,day).length;
 $('exportDayOriginal').disabled=!day||!dayBase||!dayBase.original||!dayRows(dayBase.original,day).length;
}
function makeDayCsv(rows,recalculateRetained){
 if(!rows.length)return '';
 let headers=rows[0].originalHeaders.slice(),names=headers.map(h=>h.trim().toLowerCase());
 let fields=['step','latitude','longitude','timestamp'],pairs=[];
 if(recalculateRetained)for(let prefix of ['prev_retained_','prev_knn_retained_'])for(let field of fields){let output=names.indexOf(prefix+field),input=names.indexOf(field);if(output>=0&&input>=0)pairs.push([output,input]);}
 let previous=null,records=[headers];
 for(let point of rows){let row=point.rawRow.slice();while(row.length<headers.length)row.push('');for(let [output,input] of pairs)row[output]=previous?(previous.rawRow[input]||''):'';records.push(row);previous=point;}
 return records.map(row=>row.map(v=>'"'+String(v??'').replace(/"/g,'""')+'"').join(',')).join('\r\n');
}
function downloadDay(rows,name,day,recalculate){
 let csv=makeDayCsv(rows,recalculate);if(!csv)return;
 let link=document.createElement('a');link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
 link.download=name.replace(/\.csv$/i,'')+'_'+day+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
// ZIP with uncompressed UTF-8 entries; avoids external libraries and uploads.
function dayZip(entries){
 let encoder=new TextEncoder(),parts=[],central=[],offset=0,table=new Uint32Array(256);
 for(let n=0;n<256;n++){let c=n;for(let k=0;k<8;k++)c=c&1?0xedb88320^(c>>>1):c>>>1;table[n]=c>>>0;}
 function crc32(bytes){let c=0xffffffff;for(let x of bytes)c=table[(c^x)&255]^(c>>>8);return (c^0xffffffff)>>>0;}
 function header(size){let bytes=new Uint8Array(size);return [bytes,new DataView(bytes.buffer)];}
 for(let entry of entries){
  let name=encoder.encode(entry.name),data=encoder.encode(entry.content),crc=crc32(data);
  let [local,v]=header(30);v.setUint32(0,0x04034b50,true);v.setUint16(4,20,true);v.setUint16(6,0x0800,true);v.setUint16(12,33,true);v.setUint32(14,crc,true);v.setUint32(18,data.length,true);v.setUint32(22,data.length,true);v.setUint16(26,name.length,true);
  parts.push(local,name,data);
  let [cd,c]=header(46);c.setUint32(0,0x02014b50,true);c.setUint16(4,20,true);c.setUint16(6,20,true);c.setUint16(8,0x0800,true);c.setUint16(14,33,true);c.setUint32(16,crc,true);c.setUint32(20,data.length,true);c.setUint32(24,data.length,true);c.setUint16(28,name.length,true);c.setUint32(42,offset,true);central.push(cd,name);
  offset+=local.length+name.length+data.length;
 }
 let centralSize=central.reduce((sum,x)=>sum+x.length,0),[end,v]=header(22);
 v.setUint32(0,0x06054b50,true);v.setUint16(8,entries.length,true);v.setUint16(10,entries.length,true);v.setUint32(12,centralSize,true);v.setUint32(16,offset,true);
 return new Blob([...parts,...central,end],{type:'application/zip'});
}
$('exportAllDays').addEventListener('click',()=>{
 if(!dayBase)return;let entries=[];
 for(let [kind,rows,recalculate] of [['loaded',dayBase.loaded,true],['original',dayBase.original||[],false]]){
  let groups=new Map();for(let point of rows){let day=utcDay(point)||'unknown_timestamp';if(!groups.has(day))groups.set(day,[]);groups.get(day).push(point);}
  for(let [day,items] of [...groups].sort((a,b)=>a[0].localeCompare(b[0])))entries.push({name:`${day}/${kind==='loaded'?'retained':'labeled'}.csv`,content:makeDayCsv(items,recalculate)});
 }
 entries.push({name:'README.txt',content:'Files are split by UTC calendar day. Each folder has retained.csv (the loaded file, which may itself be unfiltered) and, when an original was supplied, labeled.csv. unknown_timestamp contains rows with missing or invalid timestamps. Retained predecessor columns are recalculated within each day. Original rows are preserved.\r\n'});
 let link=document.createElement('a');link.href=URL.createObjectURL(dayZip(entries));link.download=dayBase.loadedName.replace(/\.csv$/i,'')+'_days_utc.zip';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
 $('splitDayStatus').textContent=`Exported ${entries.length-1} daily CSV file(s) in a ZIP; rows with invalid timestamps have a separate file.`;
});
$('exportDayRetained').addEventListener('click',()=>{let day=$('splitDay').value;if(day&&dayBase)downloadDay(dayRows(dayBase.loaded,day),dayBase.loadedName,day,true);});
$('exportDayOriginal').addEventListener('click',()=>{let day=$('splitDay').value;if(day&&dayBase?.original)downloadDay(dayRows(dayBase.original,day),dayBase.originalName,day,false);});
async function applyDaySelection(){
 if(!dayBase)return;let day=$('splitDay').value,ticket=++dayTicket,base=dayBase;
 let loaded=day?dayRows(base.loaded,day):base.loaded;
 inspectionLoadedDay=null;updateDayButtons();
 if(!loaded.some(p=>p.validCoord)){$('splitDayStatus').textContent=`${day} has no loaded records with valid coordinates. The previous map is still shown; original-day export remains available if present.`;return;}
 let original=base.original?(day?dayRows(base.original,day):base.original):null;
 let loadedText=makeDayCsv(loaded,!!day),name=base.loadedName.replace(/\.csv$/i,'')+(day?'_'+day:'')+'.csv';
 let source=null,byStep=null;
 if(original?.length){let text=makeDayCsv(original,false);source=TrajectoryCore.parseCSV(text);byStep=indexReference(source);}
 // Cancel any previous original-file read, then keep reference boundaries inside the day.
 referenceRequest++;referenceSource=source;referenceIndex=byStep;referenceName=source?base.originalName:'';
 fullOriginalJumps=[];if(source)for(let i=1;i<source.length;i++)if(source[i-1].validCoord&&source[i].validCoord)fullOriginalJumps.push({a:source[i-1],b:source[i]});
 referenceJumps=[];setReferenceOptions();daySwitchActive=true;$('splitDay').disabled=true;
 try{await loadFile(new File([loadedText],name,{type:'text/csv'}));if(ticket!==dayTicket)return;
  setReferenceOptions();$('hideMarkedJumps').disabled=referenceActive();updateJumpPanel();renderMovement();refreshMovementOverview();
  inspectionLoadedDay=day||null;updateDayButtons();
  $('splitDayStatus').textContent=day?`${day} UTC: ${loaded.length.toLocaleString()} loaded record(s)${original?`, ${original.length.toLocaleString()} original record(s)`:''}. Day boundaries do not connect.`:'Showing all loaded records, including invalid timestamps.';
 }catch(error){if(ticket===dayTicket)$('splitDayStatus').textContent='Could not select day: '+error.message;}
 finally{daySwitchActive=false;$('splitDay').disabled=$('splitDay').options.length<=1;}
}
$('splitDay').addEventListener('change',applyDaySelection);

function requireInspectionDay(){
 let day=$('splitDay').value;
 if(!day||day!==inspectionLoadedDay||!points.length||points.some(p=>utcDay(p)!==day))throw Error('Select and load a UTC day before exporting inspection files.');
}
function inferInspectionBase(originalName,loadedName){
 let raw=originalName&&!/^(?:labeled|retained|trace_labeled|trace_retained)\.csv$/i.test(originalName)?originalName:loadedName;
 return String(raw||'').replace(/\.csv$/i,'').replace(/_truth$/i,'').replace(/_(?:labeled|retained|suspicious)(?:_\d{8}|_\d{4}-\d{2}-\d{2})?$/i,'').replace(/_(?:\d{8}|\d{4}-\d{2}-\d{2})$/,'');
}
$('createInspectionFolder').addEventListener('click',async()=>{
 let status=$('inspectionFolderStatus'),button=$('createInspectionFolder'),day=$('splitDay').value,base=$('inspectionBaseName').value.trim().replace(/\.csv$/i,'');
 if(!day||day!==inspectionLoadedDay){status.textContent='Select a day with loaded records before exporting.';return;}
 if(!base||/[<>:"/\\|?*\x00-\x1f]/.test(base)||/[. ]$/.test(base)||/^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i.test(base)){status.textContent='Enter a valid original file name without a path or extension.';return;}
 try{
  let date=day.replace(/-/g,''),folder=base+'_truth';
  let files=[{name:`${base}_${date}_labeled.csv`,content:inspectionRecordsCsv(false)},{name:`${base}_${date}_retained.csv`,content:inspectionRecordsCsv(true)},{name:`${base}_${date}_suspicious.csv`,content:inspectionJumpsCsv()}];
  files.push({name:`${base}_${date}_suspicious_points.csv`,content:inspectionPointsCsv()});
  // showDirectoryPicker is called in the click handler and requires a secure browser context.
  if(typeof window.showDirectoryPicker==='function'){
   let parent=inspectionDestination;if(parent){let permission=await parent.requestPermission({mode:'readwrite'});if(permission!=='granted')throw Error('Write access to the saved inspection location was not granted.');}else{parent=await window.showDirectoryPicker({mode:'readwrite'});await rememberInspectionDestination(parent);}button.disabled=true;
   let target=await parent.getDirectoryHandle(folder,{create:true});
   for(let file of files){let handle=await target.getFileHandle(file.name,{create:true}),stream=await handle.createWritable();try{await stream.write(new Blob([file.content],{type:'text/csv;charset=utf-8'}));await stream.close();}catch(error){try{await stream.abort();}catch(_){}throw error;}}
   status.textContent=`Saved ${files.length} CSVs in ${folder} for ${day} (existing files replaced).`;
  }else{
   let zip=dayZip(files.map(file=>({name:folder+'/'+file.name,content:file.content}))),link=document.createElement('a');link.href=URL.createObjectURL(zip);link.download=folder+'_'+date+'.zip';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
   status.textContent=`Downloaded a ZIP containing ${folder} and ${files.length} CSVs. Extract it to your chosen location.`;
  }
 }catch(error){if(error.name==='AbortError')status.textContent='Folder selection cancelled.';else status.textContent='Could not create all files: '+error.message+' Check the folder for partial output before retrying.';}
 finally{updateDayButtons();}
});

// The destination handle is stored locally; browsers may ask for permission again.
let inspectionDestination=null;
function inspectionDb(){return new Promise((resolve,reject)=>{let req=indexedDB.open('trace-inspection-location',1);req.onupgradeneeded=()=>req.result.createObjectStore('settings');req.onerror=()=>reject(req.error);req.onsuccess=()=>resolve(req.result);});}
async function storeInspectionHandle(handle){let db=await inspectionDb();try{await new Promise((resolve,reject)=>{let tx=db.transaction('settings','readwrite');if(handle)tx.objectStore('settings').put(handle,'destination');else tx.objectStore('settings').delete('destination');tx.oncomplete=resolve;tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error||Error('Storage unavailable'));});}finally{db.close();}}
async function rememberInspectionDestination(handle){inspectionDestination=handle;$('inspectionDestinationStatus').textContent='Saving folder selection...';$('forgetInspectionDestination').disabled=false;try{await storeInspectionHandle(handle);$('inspectionDestinationStatus').textContent=`Selected: ${handle.name}. Access may need to be renewed.`;}catch(_){$('inspectionDestinationStatus').textContent=`Selected: ${handle.name} (this browser could not remember it after closing).`;}}
$('chooseInspectionDestination').addEventListener('click',async()=>{if(typeof window.showDirectoryPicker!=='function'){$('inspectionDestinationStatus').textContent='Folder access is unavailable in this browser; exports download as a ZIP.';return;}try{let handle=await window.showDirectoryPicker({mode:'readwrite'});await rememberInspectionDestination(handle);}catch(error){if(error.name!=='AbortError')$('inspectionDestinationStatus').textContent='Could not choose location: '+error.message;}});
$('forgetInspectionDestination').addEventListener('click',async()=>{inspectionDestination=null;$('forgetInspectionDestination').disabled=true;$('inspectionDestinationStatus').textContent='No location selected.';try{await storeInspectionHandle(null);}catch(_){} });
(async()=>{try{let db=await inspectionDb(),handle=await new Promise((resolve,reject)=>{let tx=db.transaction('settings','readonly'),req=tx.objectStore('settings').get('destination');req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error);});db.close();if(handle&&!inspectionDestination){inspectionDestination=handle;$('forgetInspectionDestination').disabled=false;$('inspectionDestinationStatus').textContent=`Saved: ${handle.name}. Access may need to be renewed.`;}}catch(_){}})();

function pointInTime(point){return (timeFilterFrom===null&&timeFilterTo===null)||(Number.isFinite(point.time)&&(timeFilterFrom===null||point.time>=timeFilterFrom)&&(timeFilterTo===null||point.time<=timeFilterTo));}
function drawOfflinePointMarks(svg,project,ns){
 if(pointSelectionActive)for(let point of points){if(!point.validCoord||!pointInTime(point)||markedPoints.has(point.sourceRecord))continue;let xy=project(point.lat,point.lon),dot=document.createElementNS(ns,'circle');dot.setAttribute('cx',xy[0]);dot.setAttribute('cy',xy[1]);dot.setAttribute('r','3');dot.setAttribute('fill','#e7eced');dot.setAttribute('stroke','#334c50');dot.setAttribute('stroke-width','1');dot.setAttribute('class','inspection-selectable-point');svg.append(dot);}
 for(let point of markedPoints.values()){if(!point.validCoord||!pointInTime(point))continue;let xy=project(point.lat,point.lon),dot=document.createElementNS(ns,'circle');dot.setAttribute('cx',xy[0]);dot.setAttribute('cy',xy[1]);dot.setAttribute('r','5');dot.setAttribute('fill','#e23f37');dot.setAttribute('stroke','#fff');dot.setAttribute('stroke-width','1.5');dot.setAttribute('class','inspection-marked-point');svg.append(dot);}
}
function renderPointMarks(){
 if(!map){if(fallbackSVG)drawFallback(true);return;}
 if(pointMarkLayer){map.removeLayer(pointMarkLayer);pointMarkLayer=null;}
 if(!pointSelectionActive&&!markedPoints.size)return;
 const MarkLayer=L.Layer.extend({onAdd(m){this.map=m;this.canvas=L.DomUtil.create('canvas','inspection-point-canvas');let pane=m.getPane('inspectionPointPane')||m.createPane('inspectionPointPane');pane.style.zIndex='620';pane.style.pointerEvents='none';pane.appendChild(this.canvas);this.paint=this.paint.bind(this);m.on('move zoom resize',this.paint);this.paint();},onRemove(m){m.off('move zoom resize',this.paint);this.canvas.remove();},paint(){let size=this.map.getSize(),ratio=window.devicePixelRatio||1,c=this.canvas;c.width=Math.round(size.x*ratio);c.height=Math.round(size.y*ratio);c.style.width=size.x+'px';c.style.height=size.y+'px';L.DomUtil.setPosition(c,this.map.containerPointToLayerPoint([0,0]));let ctx=c.getContext('2d');ctx.setTransform(ratio,0,0,ratio,0,0);let items=pointSelectionActive?points:markedPoints.values();for(let p of items){if(!p.validCoord||!pointInTime(p))continue;let selected=markedPoints.has(p.sourceRecord),xy=this.map.latLngToContainerPoint([p.lat,p.lon]);if(!Number.isFinite(xy.x)||!Number.isFinite(xy.y))continue;if(xy.x<-10||xy.y<-10||xy.x>size.x+10||xy.y>size.y+10)continue;ctx.beginPath();ctx.arc(xy.x,xy.y,selected?5:3,0,Math.PI*2);ctx.fillStyle=selected?'#e23f37':'#e7eced';ctx.fill();ctx.strokeStyle=selected?'#ffffff':'#334c50';ctx.lineWidth=selected?1.5:1;ctx.stroke();}}});
 pointMarkLayer=new MarkLayer().addTo(map);
}
let pointOverlay=null,selectionStart=null;
function stopPointSelection(){pointSelectionActive=false;selectionStart=null;if(pointOverlay){pointOverlay.remove();pointOverlay=null;}let button=$('rectanglePoints');if(button){button.setAttribute('aria-pressed','false');button.textContent='Select points on map';}}
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&pointSelectionActive){stopPointSelection();renderPointMarks();}});
$('rectanglePoints').addEventListener('click',()=>{
 if(pointSelectionActive){stopPointSelection();renderPointMarks();return;}
 if(!inspectMode||!inspectionLoadedDay)return;
 pointSelectionActive=true;$('rectanglePoints').setAttribute('aria-pressed','true');$('rectanglePoints').textContent='Cancel rectangle selection';
 let wrap=document.querySelector('.map-wrap');pointOverlay=document.createElement('div');pointOverlay.className='point-selection-overlay';pointOverlay.title='Drag a rectangle to select loaded points';let rectangle=document.createElement('div');rectangle.className='point-selection-box';pointOverlay.append(rectangle);wrap.append(pointOverlay);renderPointMarks();
 function relative(e){let box=pointOverlay.getBoundingClientRect();return {x:e.clientX-box.left,y:e.clientY-box.top};}
 pointOverlay.addEventListener('pointerdown',e=>{if(e.button!==0)return;e.preventDefault();selectionStart=relative(e);pointOverlay.setPointerCapture(e.pointerId);rectangle.style.display='block';rectangle.style.left=selectionStart.x+'px';rectangle.style.top=selectionStart.y+'px';rectangle.style.width='0px';rectangle.style.height='0px';});
 pointOverlay.addEventListener('pointermove',e=>{if(!selectionStart)return;let p=relative(e);rectangle.style.left=Math.min(p.x,selectionStart.x)+'px';rectangle.style.top=Math.min(p.y,selectionStart.y)+'px';rectangle.style.width=Math.abs(p.x-selectionStart.x)+'px';rectangle.style.height=Math.abs(p.y-selectionStart.y)+'px';});
 pointOverlay.addEventListener('pointerup',e=>{if(!selectionStart)return;let end=relative(e),start=selectionStart,box=pointOverlay.getBoundingClientRect();selectionStart=null;let left=Math.min(start.x,end.x),right=Math.max(start.x,end.x),top=Math.min(start.y,end.y),bottom=Math.max(start.y,end.y);if(right-left<3||bottom-top<3){$('pointSelectionStatus').textContent='Drag a rectangle around the points you want to select.';rectangle.style.display='none';return;}
  let changed=0,matched=0,mark=$('pointSelectionAction').value==='mark';for(let point of points){if(!point.validCoord||!pointInTime(point))continue;let pos;if(map){let xy=map.latLngToContainerPoint([point.lat,point.lon]);let mapBox=$('map').getBoundingClientRect();pos={x:xy.x+mapBox.left-box.left,y:xy.y+mapBox.top-box.top};}else{if(!fallbackProject||!fallbackSVG)continue;let xy=fallbackProject(point.lat,point.lon),svgPoint=fallbackSVG.createSVGPoint();svgPoint.x=xy[0];svgPoint.y=xy[1];let screen=svgPoint.matrixTransform(fallbackSVG.getScreenCTM());pos={x:screen.x-box.left,y:screen.y-box.top};}if(pos.x<left||pos.x>right||pos.y<top||pos.y>bottom)continue;matched++;if(mark&&!markedPoints.has(point.sourceRecord)){markedPoints.set(point.sourceRecord,point);changed++;}else if(!mark&&markedPoints.delete(point.sourceRecord))changed++;}
  stopPointSelection();$('pointSelectionStatus').textContent=`${matched} point(s) in rectangle; ${changed} ${mark?'marked':'unmarked'}. ${markedPoints.size} point mark(s) total. Jump marks remain separate.`;renderPointMarks();updateJumpPanel();if($('hideMarkedJumps').checked){renderMovement(true);refreshMovementOverview();}
 });
});
$('clearPointMarks').addEventListener('click',()=>{markedPoints.clear();$('pointSelectionStatus').textContent='Point marks cleared; jump marks are unchanged.';renderPointMarks();updateJumpPanel();if($('hideMarkedJumps').checked){renderMovement(true);refreshMovementOverview();}});
function inspectionPointsCsv(){requireInspectionDay();function cell(v){let x=String(v??'');if(/^[\s]*[=+@-]/.test(x))x="'"+x;return '"'+x.replace(/"/g,'""')+'"';}let lines=['source_file,record_index,step,timestamp,latitude,longitude,suspicious'];for(let p of [...markedPoints.values()].sort((a,b)=>a.sourceRecord-b.sourceRecord))lines.push([cell(currentFileName),p.sourceRecord,cell(p.step),cell(p.rawTime),p.lat,p.lon,'true'].join(','));return lines.join('\n');}
$('exportPointMarks').addEventListener('click',()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([inspectionPointsCsv()],{type:'text/csv;charset=utf-8'}));a.download='suspicious_points.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);});

// Match marks by step and original timestamp/coordinates rather than CSV row
// index: the same record may move when a retained file is filtered again.
$('importPointMarks').addEventListener('change',async e=>{
 let file=e.target.files[0],status=$('pointImportStatus');if(!file)return;
 let sourcePoints=points,sourceDay=inspectionLoadedDay;
 try{
  requireInspectionDay();
  let text=await file.text();
  if(points!==sourcePoints||inspectionLoadedDay!==sourceDay)throw Error('The selected day or loaded data changed while reading the file.');
  let imported=TrajectoryCore.parseCSV(text),headers=imported[0].originalHeaders.map(h=>h.trim().toLowerCase());
  for(let name of ['step','timestamp','latitude','longitude','suspicious'])if(headers.filter(h=>h===name).length!==1)throw Error(`CSV must have exactly one ${name} column.`);
  if(imported.some(p=>p.rawRow.length!==headers.length))throw Error('A CSV row has a different number of fields from the header.');
  let byStep=new Map();for(let p of sourcePoints){let key=String(p.step);if(!byStep.has(key))byStep.set(key,[]);byStep.get(key).push(p);}
  let planned=new Map(),unmatched=[],ignored=0,duplicates=0;
  let canonical=t=>String(t||'').trim().replace('T',' ').replace(/Z$/i,'');
  for(let p of imported){
   let flag=String(p.record.suspicious||'').trim().toLowerCase();
   if(['false','0','no'].includes(flag)){ignored++;continue;}
   if(!['true','1','yes'].includes(flag))throw Error(`Unrecognized suspicious value: ${p.record.suspicious||'(empty)'}.`);
   if(!p.record.step||!p.validCoord||!p.rawTime){unmatched.push(p.record.step||'(missing step)');continue;}
   let hits=(byStep.get(String(p.step))||[]).filter(q=>q.validCoord&&Math.abs(q.lat-p.lat)<=1e-7&&Math.abs(q.lon-p.lon)<=1e-7&&canonical(q.rawTime)===canonical(p.rawTime));
   if(hits.length>1&&p.record.record_index){let index=Number(p.record.record_index);if(Number.isInteger(index))hits=hits.filter(q=>q.sourceRecord===index);}
   if(hits.length!==1){unmatched.push(p.step);continue;}
   if(planned.has(hits[0].sourceRecord))duplicates++;else planned.set(hits[0].sourceRecord,hits[0]);
  }
  let added=0,existing=0;for(let [index,point] of planned){if(markedPoints.has(index))existing++;else{markedPoints.set(index,point);added++;}}
  status.textContent=`Imported ${added} new point mark(s); ${existing} already marked; ${unmatched.length} unmatched or ambiguous; ${ignored} unmarked row(s) ignored; ${duplicates} duplicate row(s).`+(unmatched.length?' Examples: '+unmatched.slice(0,5).join(', '):'');
  renderPointMarks();updateJumpPanel();if($('hideMarkedJumps').checked){renderMovement(true);refreshMovementOverview();}
 }catch(error){status.textContent='Could not import points: '+error.message;}
 finally{e.target.value='';}
});

$('markAllNonOverlapping').addEventListener('click',()=>{
 if(!inspectionLoadedDay||referenceActive()||$('splitDay').value!==inspectionLoadedDay)return;
 let valid=points.filter(p=>p.validCoord),added=[],already=0,unknown=0,overlap=0,invalidTime=0,longer=0,bridged=0;
 for(let i=1;i<valid.length;i++){
  let a=valid[i-1],b=valid[i],result=jumpRadiusOverlap(a,b);
  if(result==='unknown'){unknown++;continue;}if(result==='overlap'){overlap++;continue;}
  let from=pointTimestampNanoseconds(a),to=pointTimestampNanoseconds(b);
  if(from===null||to===null||to<from){invalidTime++;continue;}
  if(to-from>=1000000000n){longer++;continue;}
  if(b.sourceRecord-a.sourceRecord>1)bridged++;
  if(markedJumps.has(i)){already++;continue;}
  let pair={a,b};markedJumps.set(i,pair);added.push([i,pair]);
 }
 if(added.length)lastBulkMarks=added;
 $('bulkOverlapStatus').textContent=`${added.length} newly marked; ${already} already marked; ${unknown} jump(s) skipped for missing or invalid radiuses; ${invalidTime} non-overlapping jump(s) skipped for missing or backward timestamps; ${longer} non-overlapping jump(s) are at least one second; ${overlap} overlap. ${bridged} matching jump(s) bridge invalid-coordinate rows. This applies to the entire selected day, including filtered-out jumps.`;
 updateJumpPanel();renderMovement(true);resetPlayback();refreshMovementOverview();
});
$('undoBulkNonOverlap').addEventListener('click',()=>{
 if(!inspectionLoadedDay||referenceActive())return;let removed=0;
 for(let [i,pair] of lastBulkMarks)if(markedJumps.get(i)===pair){markedJumps.delete(i);removed++;}
 lastBulkMarks=[];$('bulkOverlapStatus').textContent=`Undid ${removed} mark(s) from the last bulk action. Other marks are unchanged.`;
 updateJumpPanel();renderMovement(true);resetPlayback();refreshMovementOverview();
});

// Draw the selected jump above the route, independently of suspicious marks.
let selectedJumpHighlightLayer=null;
function currentSelectedHighlight(){
 if(referenceActive()){
  let jump=activeReferenceJumps()[referenceCandidates[referencePosition]];
  return jump&&referenceVisible(jump)?jump:null;
 }
 let valid=points.filter(p=>p.validCoord),i=selectedJump;
 return i!==null&&valid[i-1]&&valid[i]&&!jumpHidden(valid,i)?{a:valid[i-1],b:valid[i]}:null;
}
function drawOfflineSelectedJump(svg,project,ns){
 let jump=currentSelectedHighlight();if(!jump)return;
 let a=project(jump.a.lat,jump.a.lon),b=project(jump.b.lat,jump.b.lon),dx=b[0]-a[0],dy=b[1]-a[1],length=Math.hypot(dx,dy);
 if(!Number.isFinite(length))return;
 if(length<0.2){for(let [color,r] of [['#23363b',8],['#ffffff',6],['#ffb300',4]]){let dot=document.createElementNS(ns,'circle');dot.setAttribute('class','selected-jump-highlight');dot.setAttribute('cx',b[0]);dot.setAttribute('cy',b[1]);dot.setAttribute('r',r);dot.setAttribute('fill',color);svg.append(dot);}return;}
 let curve=Math.min(length*.18,90),cx=(a[0]+b[0])/2-dy/length*curve,cy=(a[1]+b[1])/2+dx/length*curve;
 let shape=viewMode==='arcs'?`M ${a[0]} ${a[1]} Q ${cx} ${cy} ${b[0]} ${b[1]}`:`M ${a[0]} ${a[1]} L ${b[0]} ${b[1]}`;
 for(let [cls,color,width] of [['selected-jump-outline','#23363b',11],['selected-jump-halo','#ffffff',7],['selected-jump-highlight','#ffb300',4]]){
  let line=document.createElementNS(ns,'path');line.setAttribute('class',cls);line.setAttribute('d',shape);line.setAttribute('fill','none');line.setAttribute('stroke',color);line.setAttribute('stroke-width',String(width));line.setAttribute('stroke-linecap','round');svg.append(line);
 }
}
function renderSelectedJumpHighlight(){
 if(!map)return;
 if(selectedJumpHighlightLayer){map.removeLayer(selectedJumpHighlightLayer);selectedJumpHighlightLayer=null;}
 if(!currentSelectedHighlight())return;
 const HighlightLayer=L.Layer.extend({
  onAdd(m){this.map=m;this.canvas=L.DomUtil.create('canvas','selected-jump-highlight-canvas');let pane=m.getPane('selectedJumpPane')||m.createPane('selectedJumpPane');pane.style.zIndex='610';pane.style.pointerEvents='none';pane.appendChild(this.canvas);this.paint=this.paint.bind(this);m.on('move zoom resize',this.paint);this.paint();},
  onRemove(m){m.off('move zoom resize',this.paint);this.canvas.remove();},
  paint(){
   let size=this.map.getSize(),ratio=window.devicePixelRatio||1,c=this.canvas;c.width=Math.round(size.x*ratio);c.height=Math.round(size.y*ratio);c.style.width=size.x+'px';c.style.height=size.y+'px';L.DomUtil.setPosition(c,this.map.containerPointToLayerPoint([0,0]));
   let jump=currentSelectedHighlight();if(!jump)return;let a=this.map.latLngToContainerPoint([jump.a.lat,jump.a.lon]),b=this.map.latLngToContainerPoint([jump.b.lat,jump.b.lon]);if(![a.x,a.y,b.x,b.y].every(Number.isFinite))return;
   let dx=b.x-a.x,dy=b.y-a.y,length=Math.hypot(dx,dy);if(!Number.isFinite(length))return;
   let ctx=c.getContext('2d');ctx.setTransform(ratio,0,0,ratio,0,0);ctx.lineCap='round';
   if(length<.5){for(let [color,r] of [['#23363b',8],['#ffffff',6],['#ffb300',4]]){ctx.beginPath();ctx.fillStyle=color;ctx.arc(b.x,b.y,r,0,Math.PI*2);ctx.fill();}return;}
   let curve=Math.min(length*.18,120),cx=(a.x+b.x)/2-dy/length*curve,cy=(a.y+b.y)/2+dx/length*curve;
   ctx.beginPath();ctx.moveTo(a.x,a.y);if(viewMode==='arcs')ctx.quadraticCurveTo(cx,cy,b.x,b.y);else ctx.lineTo(b.x,b.y);
   for(let [color,width] of [['#23363b',11],['#ffffff',7],['#ffb300',4]]){ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();}
  }
 });
 selectedJumpHighlightLayer=new HighlightLayer().addTo(map);
}
const renderMovementBeforeSelectionHighlight=renderMovement;
renderMovement=function(preserveView=false){renderMovementBeforeSelectionHighlight(preserveView);renderSelectedJumpHighlight();};
})();
