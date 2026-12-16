// Geometry is built once in structure coordinates. The viewer is self-contained.
function cartoon(layer, detail) {
    const V = [], faces = [], spheres = [];
    const add = (a,b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
    const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
    const mul = (a,s) => [a[0]*s, a[1]*s, a[2]*s];
    const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
    const norm = a => mul(a, 1/(Math.hypot(...a) || 1));
    const mix = (a,b,u) => add(mul(a,1-u),mul(b,u));
    const clamp = x => Math.max(0,Math.min(1,x));
    const perpendicular = t => norm(cross(t,Math.abs(t[0])<.8 ? [1,0,0] : [0,1,0]));
    const vertex = (p,n) => V.push(...p,...n)/6-1;
    const facesAt = (a, b, size, owner, tint) => {
        for (let k=0; k<size; ++k) {
            const l=(k+1)%size;
            faces.push(a+k,b+k,b+l,owner,tint, a+k,b+l,a+l,owner,tint);
        }
    };
    const sides = detail ? 16 : 8, steps = detail ? 10 : 4;
    const section = Array.from({length:sides},(_,i) => {
        const angle = 2*Math.PI*i/sides;
        return [Math.cos(angle),Math.sin(angle)];
    });
    const curve = (x,p) => Math.sign(x)*Math.pow(Math.abs(x),p);
    function ring(p,x,y,width,thick) {
        const offset=V.length/6, power=width > thick*1.4 ? .64 : 1;
        for (const [c,s] of section) {
            const v=add(mul(x,width*curve(c,power)),mul(y,thick*curve(s,power)));
            const n=add(mul(x,thick*curve(c,2-power)),mul(y,width*curve(s,2-power)));
            vertex(add(p,v),norm(n));
        }
        return offset;
    }
    function stick(a,b,r,i,tint) {
        const d=norm(sub(a,b)), x=perpendicular(d), y=cross(x,d);
        const ia=ring(a,x,y,r,r), ib=ring(b,x,y,r,r);
        facesAt(ia,ib,sides,i,tint);
    }
    function base(i,{ring:coords,sugar,edge}) {
        if (!coords.length) return;
        const start=coords.length===9 ? coords[8] : coords[0];
        if (sugar.length) {
            sugar.forEach((a,k)=>{
                stick(a,sugar[(k+1)%5],.18,i,0);
                spheres.push([a,.18,i,0]);
            });
        }
        stick(sugar[1] || P[i],start,.205,i,0);
        for(const endpoint of edge) {
            const xyz=endpoint.slice(0,3);
            stick(coords[endpoint[3]],xyz,.175,i,1);
            spheres.push([xyz,.205,i,1]);
        }
        const loops=[[0,1,2,3,4,5]];
        if (coords.length===9) loops.push([3,4,6,7,8]);
        // Two planar faces and a rounded perimeter for each observed ring.
        for (const loop of loops) {
            const pts=loop.map(j=>coords[j]);
            const n=norm(cross(sub(pts[1],pts[0]),sub(pts[2],pts[0])));
            for (const side of [n,mul(n,-1)]) {
                const idx=pts.map(p=>vertex(add(p,mul(side,.145)),side));
                for(let j=2;j<idx.length;j++) faces.push(idx[0],idx[j-1],idx[j],i,2);
            }
            pts.forEach((a,k)=>{
                if(loop.length===5 && !k) return;
                stick(a,pts[(k+1)%pts.length],.155,i,1);
                spheres.push([a,.155,i,1]);
            });
        }
    }
    const protein=layer.kind==='Protein';
    const P=layer.trace.map(p=>p.slice(0,3)), ss=i=>protein ? layer.details[i]?.[0] : 'N';
    const axis=i=>protein && layer.details[i]?.[1];
    function sweep(first,last) {
        if (first===last) {
            spheres.push([P[first],.52,first,0]);
            return;
        }
        const at=i=>Math.max(first,Math.min(i,last));
        const path=[], guides=[];
        let lastAxis;
        for(let k=first;k<=last;k++) {
            const mid=mix(P[at(k-1)],P[at(k+1)],.5);
            const amount=({E:.5, H:.07, C:.24, N:.09})[ss(k)];
            path.push(mix(P[k],mid,k===first||k===last ? 0 : amount));
            let a=axis(k);
            if (a && lastAxis && dot(lastAxis,a)<0) a=mul(a,-1);
            if (a) lastAxis=a;
            guides.push(a || null);
        }
        const point=i=>path[at(i)-first], guide=i=>guides[at(i)-first];
        function spline(t) {
            const k=Math.floor(t), u=t-k, a=point(k), b=point(k+1);
            return add(mix(a,b,u*u*(3-2*u)),
                       add(mul(sub(b,point(k-1)),.5*u*(1-u)**2),mul(sub(point(k+2),a),-.5*u*u*(1-u))));
        }
        function soft(k) {
            const a=guide(k);
            if (!a) return null;
            const prev=ss(k-1)===ss(k) && guide(k-1) || a;
            const next=ss(k+1)===ss(k) && guide(k+1) || a;
            return norm(mix(a,mix(prev,next,.5),.55));
        }
        const endRadius=protein ? .34 : .58;
        for (const i of [first,last]) spheres.push([P[i],endRadius,i,0]);
        let prior, across;
        for (let j=0; j<=(last-first)*steps; ++j) {
            const t=first+j/steps, k=Math.floor(t), f=t-k;
            const p=spline(t), tangent=norm(sub(spline(t+.01),spline(t-.01)));
            const left=soft(k), right=soft(k+1);
            let x=left&&right ? mix(left,right,f) : across || perpendicular(tangent);
            x=norm(sub(x,mul(tangent,dot(x,tangent))));
            if (dot(x,x)<.01) x=perpendicular(tangent);
            if (across && dot(x,across)<0) x=mul(x,-1);
            across=x;
            const y=norm(cross(tangent,x));
            const owner=Math.round(t);
            const helix=mixWeight('H'), sheet=mixWeight('E');
            function mixWeight(type) {return (ss(k)===type ? 1-f : 0)+(ss(at(k+1))===type ? f : 0);}
            let width=protein ? .34+1.08*helix+.82*sheet : .60;
            const thick=protein ? .34-.125*(helix+sheet) : .58;
            if (sheet) {
                const end=ss(k)==='E' ? k : k+1;
                if (ss(end+1)!=='E' || end===last) width=.34+1.52*clamp(end+1-t);
                else if (ss(end+2)!=='E') width+=.7*clamp((f-.85)/.15);
            }
            const offset=ring(p,x,y,width,thick);
            if (j) facesAt(prior,offset,sides,owner,0);
            if (j===0 || j===(last-first)*steps) {
                const n=mul(tangent,j===0?-1:1);
                const cap=vertex(p,n);
                for(let m=0;m<sides;m++) faces.push(cap,offset+m,offset+(m+1)%sides,owner,0);
            }
            prior=offset;
        }
    }
    if (layer.unit==='ions') P.forEach((p,i)=>spheres.push([p,1.3,i,0]));
    else {
        let first=0;
        for (let i=0;i<P.length;i++) {
            if (!protein) base(i,layer.details[i]);
            if (i+1===P.length || Math.hypot(...sub(P[i],P[i+1]))>(protein?4.7:8.5) ||
                    layer.trace[i+1][3]-layer.trace[i][3]>1) {
                sweep(first,i);
                first=i+1;
            }
        }
    }
    return {vertices:new Float32Array(V), faces:new Int32Array(faces), spheres};
}
