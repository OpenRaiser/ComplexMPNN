// A depth buffer keeps ribbons, rings and the picked residue in the same view.
// The software renderer also works in notebook frames with WebGL turned off.
function renderer(canvas) {
    const ctx=canvas.getContext('2d');
    const bg=-1e8;
    let W,H,depth,owner,lux,material,picture,ratio;
    const light=(x,y,z)=>{
        if(z<0) { x=-x; y=-y; z=-z; }
        const key=Math.max(0,-.38*x-.55*y+.745*z);
        const shine=Math.pow(Math.max(0,-.20*x-.30*y+.933*z),26);
        return .54+.50*key+.10*z+.21*shine;
    };
    function sphere(x,y,z,r,id,ink) {
        const left=Math.max(0, Math.ceil(x-r)), right=Math.min(W-1,Math.floor(x+r));
        const top=Math.max(0, Math.ceil(y-r)), bottom=Math.min(H-1,Math.floor(y+r));
        for(let j=top;j<=bottom;j++) {
            const d=y-j;
            for(let i=left;i<=right;i++){
                const b=i-x, k=j*W+i, u=r*r-b*b-d*d;
                if(u<=0) continue;
                const a=Math.sqrt(u);
                if(z+a<=depth[k]) continue;
                depth[k]=z+a;
                lux[k]=light(b/r,-d/r,a/r);
                ownership(k,id,ink);
            }
        }
    }
    function ownership(k,id,ink) {owner[k]=id;material[k]=ink;}
    function triangle(P,a,b,c,id,ink) {
        const x=P[a],y=P[a+1], x1=P[b],y1=P[b+1],x2=P[c],y2=P[c+1];
        const left=Math.max(0,Math.ceil(Math.min(x,x1,x2))), right=Math.min(W-1,Math.floor(Math.max(x,x1,x2)));
        const top=Math.max(0,Math.ceil(Math.min(y,y1,y2))), bottom=Math.min(H-1,Math.floor(Math.max(y,y1,y2)));
        const dx=x1-x, dy=y1-y, ex=x2-x, ey=y2-y, det=dx*ey-dy*ex;
        if (Math.abs(det)<.000001) return;
        const l=P[a+3], z=P[a+2], l1=P[b+3]-l,l2=P[c+3]-l, z1=P[b+2]-z,z2=P[c+2]-z;
        for(let j=top;j<=bottom;j++){
            let u=((left-x)*ey-(j-y)*ex)/det, v=((j-y)*dx-(left-x)*dy)/det;
            for(let i=left;i<=right;i++,u+=ey/det,v-=dy/det) {
                if(u<-.00001 || v<-.00001 || u+v>1.00001)continue;
                const d=z+z1*u+z2*v,k=j*W+i;
                if(d<=depth[k]) continue;
                depth[k]=d;
                lux[k]=l+l1*u+l2*v;
                ownership(k,id,ink);
            }
        }
    }
    function shade(colors,scale,quick,positionColors) {
        const pixel=picture.data;
        const offsets=[], weights=[];
        for(const r of [.4,1.3,2.5]){
            const s=Math.max(1.5,scale*r);
            for(let a=0;a<8;a++) {
                const dx=Math.round(s*Math.cos(.7854*a+r)),dy=Math.round(s*Math.sin(.7854*a+r));
                offsets.push(dy*W+dx);
                weights.push(1/s);
            }
        }
        for (let i=0;i<depth.length;i++){
            const z=depth[i];
            if(z===bg) {pixel[4*i+3]=0;continue;}
            let shade=0;
            if (!quick) {
                for (let j=0;j<offsets.length;j++) {
                    const gap=(depth[i+offsets[j]]-z)*weights[j];
                    if(gap>.42 && gap<16) shade+=Math.min(1,(gap-.42)*.78)*Math.min(1,5/gap);
                }
            }
            const ink=material[i];
            const residue=positionColors && positionColors[Math.floor(ink/3)]?.[owner[i]];
            const base=residue ? residue[ink%3] : colors[ink];
            const gain=lux[i]*(1-shade*.025);
            const fog=Math.max(0,Math.min(.21,.035-z/(scale*126)));
            for(let k=0;k<3;k++){
                const channel=base[k];
                const value=gain<1?channel*gain:channel+(255-channel)*Math.min(1,(gain-1)*1.48);
                pixel[4*i+k]=value*(1-fog)+fog*247;
            }
            pixel[4*i+3]=255;
        }
        ctx.putImageData(picture,0,0);
    }
    function paint({layers, atoms, palette, on, yaw, pitch, roll, zoom, view, quick, meshes, positionColors}) {
        const w=canvas.clientWidth,h=canvas.clientHeight;
        if (!w || !h) return [];
        ratio=Math.min(quick?1:2.5,Math.sqrt((quick?380000:2200000)/(w*h)));
        W=Math.round(w*ratio); H=Math.round(h*ratio);
        if (!picture || canvas.width!==W || canvas.height!==H) {
            canvas.width=W; canvas.height=H;
            picture=ctx.createImageData(W,H);
            depth=new Float32Array(W*H);
            lux=new Float32Array(W*H);
            owner=new Int32Array(W*H);
            material=new Uint16Array(W*H);
        }
        depth.fill(bg);
        const [c,s,u,v,r,t]=[Math.cos(yaw),Math.sin(yaw),Math.cos(pitch),Math.sin(pitch),Math.cos(roll),Math.sin(roll)];
        const X=(x,y,z)=>(r*c-t*v*s)*x+(r*s+t*v*c)*y+t*u*z;
        const Y=(x,y,z)=>(t*c+r*v*s)*x+(t*s-r*v*c)*y-r*u*z;
        const Z=(x,y,z)=>u*s*x-u*c*y+v*z;
        let lowX=Infinity,lowY=Infinity,highX=-Infinity,highY=-Infinity;
        for (const [x,y,z] of atoms){
            const a=X(x,y,z),b=Y(x,y,z);
            lowX=Math.min(a,lowX); lowY=Math.min(b,lowY);
            highX=Math.max(a,highX); highY=Math.max(b,highY);
        }
        const fit = view === 'atoms' ? zoom / 1.045 : zoom;
        const sc=fit*Math.min((W-52*ratio)/(highX-lowX+4),(H-24*ratio)/(highY-lowY+4));
        const ox=W/2-(lowX+highX)*sc/2, oy=H/2-(lowY+highY)*sc/2;
        const project=([x,y,z])=>[ox+sc*X(x,y,z),oy+sc*Y(x,y,z),sc*Z(x,y,z)];
        const colors=palette.flatMap(rgb=>[rgb,rgb.map(v=>v*.82+46),rgb.map(v=>v*.57+106)]);
        if(view==='atoms') {
            for(const [x,y,z,k,i] of atoms) if(on[k]) {
                sphere(ox+sc*X(x,y,z),oy+sc*Y(x,y,z),sc*Z(x,y,z),sc*(layers[k].unit==='ions'?1.48:1.26),i,3*k);
            }
        } else {
            meshes.forEach(({vertices:V, faces:F, spheres},k)=>{
                if(!on[k]) return;
                const P=new Float32Array(V.length/6*4);
                for (let j=0,i=0;j<V.length;j+=6,i+=4){
                    const x=V[j],y=V[j+1],z=V[j+2],a=V[j+3],b=V[j+4],d=V[j+5];
                    P[i]=ox+sc*X(x,y,z);P[i+1]=oy+sc*Y(x,y,z);P[i+2]=sc*Z(x,y,z);
                    P[i+3]=light(X(a,b,d),Y(a,b,d),Z(a,b,d));
                }
                for (let i=0;i<F.length;i+=5) {
                    triangle(P,F[i]*4,F[i+1]*4,F[i+2]*4,F[i+3],k*3+F[i+4]);
                }
                for (const [p,r,i,tint] of spheres) sphere(...project(p),r*sc,i,3*k+tint);
            });
        }
        shade(colors,sc,quick,positionColors);
        if (!on.some(Boolean)) {
            ctx.fillStyle='#526479';
            ctx.font=(14*ratio)+'px '+getComputedStyle(canvas).fontFamily;
            ctx.textAlign='center';
            ctx.fillText('Select a component to show it',W/2,H/2);
        }
        return layers.flatMap((layer,k)=>on[k]?layer.trace.map((point,i)=>{
            const [x,y,z]=project(point);
            return [x/ratio,y/ratio,z,sc/ratio,k,i];
        }):[]).sort((a,b)=>b[2]-a[2]);
    }
    function pick(x,y){
        const index=Math.round(y*ratio)*W+Math.round(x*ratio);
        if(depth && depth[index]>bg) return [Math.floor(material[index]/3),owner[index]];
        return null;
    }
    return {paint,pick};
}
