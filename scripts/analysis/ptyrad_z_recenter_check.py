"""PtyRAD v1 obj_z_recenter on the round-10 checkpoints: the z-shift it applies, and how far one shift changes the patterns
when the probe is moved back without the tilt (what PtyRAD does) and with it. Needs a GPU; paths are those of round 10.
"""
import glob,os,h5py,json,numpy as np,torch
B=os.path.expanduser('~/scratch/bott-bench/r10/'); dev='cuda'
def com_shift(objp,q=.95):
    c=np.quantile(objp.ravel()[::97],q); z=np.where(objp>=c,objp,0).mean((1,2)); z=np.clip(z,0,None)
    com=(np.arange(len(z))*z).sum()/z.sum(); return com, float(np.clip(.5*((len(z)-1)/2-com),-1,1)), z
def patterns(obj,P,H,pos,sh,dx):
    n=P.shape[-1]; k=torch.fft.fftfreq(n,device=dev); out=[]
    for (y,x),(sy,sx) in zip(pos,sh):
        ramp=torch.exp(-2j*np.pi*(k[:,None]*sy+k[None]*sx)); psi=torch.fft.ifft2(torch.fft.fft2(P)*ramp)
        for s in range(obj.shape[0]):
            psi=psi*obj[s,y:y+n,x:x+n]
            if s<obj.shape[0]-1: psi=torch.fft.ifft2(torch.fft.fft2(psi)*H)
        out.append((torch.fft.fft2(psi).abs()**2).sum(0))
    return torch.stack(out)
def one(path,force=None):
    with h5py.File(path) as h:
        t=h['optimizable_tensors']; m=h['model_attributes']; objp=t['objp'][0]; obja=t['obja'][0]; P=t['probe'][()]; tilt=t['obj_tilts'][0]; dx=float(m['dx'][()]); lam=float(m['lambd'][()]); dz=float(t['slice_thickness'][()]); pos=m['crop_pos'][()]; ps=t['probe_pos_shifts'][()]; idx=h['indices'][()]
    com,s,z=com_shift(objp); s0=s
    if force is not None: s=force
    P=torch.tensor(P,device=dev); n=P.shape[-1]; obj=torch.tensor(obja,device=dev)*torch.exp(1j*torch.tensor(objp,device=dev))
    k=torch.fft.fftfreq(n,dx,device=dev); KY,KX=torch.meshgrid(k,k,indexing='ij'); kz=torch.sqrt(1/lam**2-KY**2-KX**2); ty,tx=np.tan(tilt*1e-3)
    U=lambda d,tl: torch.exp(2j*np.pi*d*(kz+(KY*float(ty)+KX*float(tx) if tl else 0)))
    H=U(dz,True).to(torch.complex64)
    F=torch.fft.fft(obj,dim=0)*torch.exp(-2j*np.pi*torch.fft.fftfreq(len(obj),device=dev)*s)[:,None,None]; new=torch.fft.ifft(F,dim=0).to(torch.complex64); del F
    sel=idx[np.random.default_rng(0).choice(len(idx),12,replace=False)]; p=pos[sel]; sh=ps[sel]; Iref=patterns(obj.to(torch.complex64),P,H,p,sh,dx)
    r={}
    for nm,tl in (('untilted',False),('tilted',True)):
        Q=torch.fft.ifft2(torch.fft.fft2(P)*U(-s*dz,tl)).to(torch.complex64); I=patterns(new,Q,H,p,sh,dx)
        r[nm]=float((I.sqrt()-Iref.sqrt()).abs().sum()/Iref.sqrt().sum())
    return dict(com_A=com*dz,shift=s0,tested=s,tilt=tilt.tolist(),lateral_A=s*dz*float(np.hypot(ty,tx)),**r),z
if __name__=='__main__':
    for root,names in (('second',('1816','1817','1819','1820','1822')),('it200',('1804','1758','1835'))):
        for n in names:
            for it in (50,100):
                g=glob.glob(f'{B}{root}/s{n}/*/model_iter{it:04d}.hdf5')
                if g:
                    r,z=one(g[0],force=-1.0 if it==50 else None); print(root,n,it,{k:(np.round(v,3) if not isinstance(v,list) else np.round(v,1).tolist()) for k,v in r.items()},flush=True)
