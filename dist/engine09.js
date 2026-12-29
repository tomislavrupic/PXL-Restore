'use strict'
function unpack(buf,n){
 const dv=new DataView(buf),arr=new Uint8Array(buf);let next=0
 return Array.from({length:5},(_,lane)=>{
 let sz=dv.getUint32(next,true),p=(next+4)*8;next+=sz+8
 const x=new Float32Array(n)
 for(let j=0;j<n;j+=256){
 let code=dv.getUint16(p>>>3,true)>>(p&7)&255,k=code&31,o=code>>5;p+=8
 let a=0,b=0,c=0
 for(let i=j,end=Math.min(n,j+256);i<end;i++){
 let q=0
 while(true){let t=arr[p>>>3]>>>(p&7);if(t){let z=31-Math.clz32(t&-t);q+=z;p+=z+1;break}
 if(p>=next*8)throw Error("Bad packet")
 let skip=8-(p&7);q+=skip;p+=skip}
 let u=(q<<k)+((dv.getUint32(p>>>3,true)>>>(p&7))&((1<<k)-1));p+=k
 let val=((u>>>1)^-(u&1))+(o===0?0:o===1?a:o===2?2*a-b:3*(a-b)+c)
 c=b;b=a;a=val;x[i]=val*(lane<2?1:4)/8388608
 }}
 return x})
}
function layers(buf,n,off,packed,pair=false){
 const length=n+off
 if(!packed&&buf.byteLength!==length*5*4)throw Error('Incomplete audio')
 let [m,s,h,b,a]=packed?unpack(buf,length):Array.from({length:5},(_,k)=>new Float32Array(buf,4*k*length,length))
 if(pair){
  // Native packets carry voice, lav, ambience, late and the original boom.
  // Leave the normal mixer's side and modeled reflection lanes silent.
  const zero=new Float32Array(n)
  return [m,s,h,zero,b,zero,zero,zero,a].map(x=>x===zero?x:x.subarray(off))
 }
 let len=m.length,early=new Float32Array(len),es=new Float32Array(len),late=new Float32Array(len),ls=new Float32Array(len)
 let z=0
 for(let j=0;j<len;j++){
 s[j]*=-.5;m[j]-=s[j]
 z+=.44*(m[j]-a[j]-z);early[j]=z
 }
 function tap(i){return i<0?0:early[i]}
 for(let j=len-1;j>=0;j--){
 let l=.092*tap(j-355)-.062*tap(j-882)+.044*tap(j-1381)-.026*tap(j-1820)
 let r=.092*tap(j-465)+.062*tap(j-713)-.044*tap(j-1295)+.026*tap(j-1862)
 es[j]=(l-r)*.5;early[j]=(l+r)*.5
 }
 let tmp=new Float32Array(len)
 for(let t of [1499,1699,1867,2063,2213,2411]){
 let z=0,sign=t%3===1?-1:1
 for(let j=2256;j<len;j++){
 let x=(m[j-2256]-a[j-2256])*.045+(j<t?0:tmp[j-t]*.42)
 z+=.32*(x-z);tmp[j]=z;late[j]+=z*.63;ls[j]+=z*sign*.63
 }}
 return [m,h,a,s,early,es,late,ls,b].map(x=>x.subarray(off))
}
function mix(data,v,scale){
 let n=data[0].length,out=new Uint8Array(6*n),peak=0
 for(let j=0,i=0;j<n;j++){
 let mid=0,side=0
 for(let k=0;k<10;k++){let y=v[k]*data[k][j];if(k===3||k===5||k===7)side+=y;else mid+=y}
 peak=Math.max(peak,Math.abs(mid)+Math.abs(side))
 for(let t=1;t>=-1;t-=2){let q=Math.round((mid+side*t)*scale*8388608);out[i++]=q;out[i++]=q>>8;out[i++]=q>>16}
 }
 return {out,peak}
}
async function fetchBlock(i){
 const res=await fetch('/packet/'+i)
 if(!res.ok)throw Error('Audio unavailable')
 return res.arrayBuffer()
}
onmessage=async({data:t})=>{
 try{
 let data=layers(await fetchBlock(t.i),t.n,t.off,t.packed,t.pair)
 let delta=new Float32Array(t.n)
 if(t.correction){
  let pcm=new Int16Array(await t.correction.arrayBuffer())
  if(pcm.length!==t.n)throw Error("Guide incomplete")
  for(let i=0;i<t.n;i++)delta[i]=pcm[i]/32768
 }
 data.push(delta)
 if(t.v){let {out,peak}=mix(data,t.v,t.scale);postMessage({out,peak},[out.buffer])}
 else postMessage({data},[...new Set(data.map(x=>x.buffer))])
 }catch(e){postMessage({error:String(e)})}
}
