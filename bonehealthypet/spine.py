"""Vertebral calibration against other vertebrae of the same examination."""

import numpy as np
from scipy import ndimage

from bonehealthypet.anatomy import REGIONS, masks, project
from bonehealthypet.skull import face_features


def spine_view(image, original):
    region=(REGIONS[image[3]]==2)&image[2]
    indices=original['indices']
    at=np.flatnonzero(original['reconstructed']&region.ravel()[indices])
    if not len(at):return None
    bb=ndimage.find_objects(region.astype(np.uint8),max_label=1)[0]
    crop=tuple(slice(max(0,b.start-14),min(n,b.stop+14)) for b,n in zip(bb,image[1].shape))
    pts=np.column_stack(np.unravel_index(indices[at],region.shape))-[b.start for b in crop]
    return tuple(a[crop] for a in image),pts,at


def vertebrae(view):
    ct,pet,valid,atlas=view
    out={}
    boxes=ndimage.find_objects(atlas)
    for code,b in enumerate(boxes,1):
        if b is None or REGIONS[code]!=2:continue
        member=(atlas[b]==code)&valid[b]
        if member.sum()<150:continue
        origin=np.array([s.start for s in b]);shape=np.array(member.shape)
        # PET averages contain only voxels belonging to this donor vertebra.
        weight=ndimage.uniform_filter(member.astype(np.float32),3,mode='constant')
        average=ndimage.uniform_filter(np.where(member,pet[b],0.).astype(np.float32),3,mode='constant')/weight.clip(1e-6)
        distance,nearest=ndimage.distance_transform_edt(~member,return_indices=True)
        pos=nearest.reshape(3,-1)
        out[code]=(origin,shape,float(origin[0]+np.median(np.nonzero(member)[0])),distance,
                   average[tuple(pos)].reshape(member.shape),ct[b][tuple(pos)].reshape(member.shape))
    return out


def donors(view,pts,reference):
    codes=view[3][tuple(pts.T)]
    hu=view[0][tuple(pts.T)].astype(np.float32)
    result=np.zeros((len(pts),6),np.float32)
    for code in np.unique(codes):
        if int(code) not in reference:continue
        sel=np.flatnonzero(codes==code)
        origin,shape,z,*_=reference[int(code)]
        rel=(pts[sel]-origin+.5)/shape
        values=[];weights=[]
        for other,(lo,n,mid,distance,pet,ct) in reference.items():
            if other==code or abs(mid-z)<10:continue
            at=tuple(np.minimum((rel*n).astype(int),n-1).clip(0).T)
            curve=np.abs(hu[sel]-ct[at].astype(np.float32))
            w=np.exp(-np.minimum(curve,2000.)/350.)/(1+abs(mid-z)/80.)
            values.append(pet[at]);weights.append(w*(distance[at]<=1.75))
        if len(values)<4:continue
        v=np.column_stack(values);w=np.column_stack(weights)
        order=np.argsort(v,axis=1)
        sorted_w=np.take_along_axis(w,order,1);total=sorted_w.sum(1)
        cdf=sorted_w.cumsum(1)/total.clip(1e-8)[:,None]
        ranked=np.take_along_axis(v,order,1)
        count=(w>0).sum(1);good=count>=4
        q=[ranked[np.arange(len(sel)),np.argmax(cdf>=p,axis=1)] for p in (.25,.5,.75,.9)]
        result[sel[good]]=np.column_stack((*q,(v*w).sum(1)/total.clip(1e-8),np.log1p(count)))[good]
    return result


def vertebral_predictor(weights):
    upper, typical = weights

    def apply(image,original):
        site=spine_view(image,original)
        if site is None:return original
        view,pts,loc=site
        remote=donors(view,pts,vertebrae(view))
        use=remote[:,-1]>0
        if not use.any():return original
        pts=pts[use];loc=loc[use];remote=remote[use]
        prior=original['normal'][loc].astype(np.float32)
        guard,may,must=masks(view);at=tuple(pts.T)
        x,detail,center=face_features(view,pts,prior,guard)
        cap=prior+np.maximum(0.,upper.predict(np.column_stack((x,remote))))
        free=center+typical.predict(np.column_stack((detail,remote)))
        weight=np.clip(1.+cap-free,0.,1.)
        normal=original['normal'].copy()
        candidate=project(np.minimum(free,cap).clip(0,30),may[at],must[at])
        normal[loc]=prior+weight*(candidate-prior)
        return dict(original,normal=normal)
    return apply
