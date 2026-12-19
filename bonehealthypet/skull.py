"""Skull calibration, separately for bone next to the brain and the remaining skull."""
from itertools import product

import numpy as np
from scipy import ndimage as ndi
from scipy import ndimage

from bonehealthypet.anatomy import BONE_LOOKUP, masks, project


RAYS=np.asarray([v for v in product((-1,0,1),repeat=3) if v>(0,0,0)],np.int32)


def head(image):
    ct,pet,valid,atlas=image
    box=ndi.find_objects(((atlas==91)&valid).astype(np.uint8),max_label=1)[0]
    if box is None:
        return None
    box=tuple(slice(max(0,s.start-18),min(n,s.stop+18)) for s,n in zip(box,pet.shape))
    view=tuple(a[box] for a in image)
    if not np.any((view[3]==90)&view[2]):
        return None
    return view,box


def geometry(view):
    ct,pet,valid,atlas=view
    guard,may,must=masks(view)
    distance=ndi.distance_transform_edt(~((atlas==90)&valid))
    eligible=(atlas==91)&valid&guard&(distance<=12)
    return guard,may,must,distance,eligible


def target_sites(image, prediction):
    cropped = head(image)
    if cropped is None:
        return None
    view,box = cropped
    positions = np.flatnonzero(prediction['reconstructed'] & (image[3].ravel()[prediction['indices']] == 91))
    points = np.column_stack(np.unravel_index(prediction['indices'][positions],image[1].shape))
    points -= [s.start for s in box]
    g = geometry(view)
    active = g[-1][tuple(points.T)]
    if not active.any():
        return None
    return view,g,points[active],positions[active]


def brain_features(view, g, pts, prior):
    ct,pet,valid,atlas = view
    guard,may,must,dist,_ = g
    at = tuple(pts.T)
    seen = valid & ~(BONE_LOOKUP[atlas] & guard)
    if seen[at].any():
        raise ValueError('Quantile branch saw a target')
    brain = (atlas==90) & valid
    inner = ndimage.binary_erosion(brain,iterations=2)
    scale = max(1.,float(np.median(pet[inner if inner.any() else brain])))
    obs = np.where(seen,pet,0.).astype(np.float32)
    image_cols = [prior,ct[at].clip(-300,1800)/1000.,may[at],must[at],dist[at],
                  np.full(len(pts),scale),*((pts+.5)/np.asarray(pet.shape)).T]
    for sigma in (.8,1.6,3.):
        support = ndimage.gaussian_filter(seen.astype(np.float32),sigma)[at]
        avg = ndimage.gaussian_filter(obs,sigma)[at]/support.clip(1e-5)
        squared = ndimage.gaussian_filter(obs*obs,sigma)[at]/support.clip(1e-5)
        image_cols.extend((support,avg,np.sqrt(np.maximum(0.,squared-avg*avg))))
    independent = np.column_stack(image_cols).astype(np.float32)
    pairs, weights, spreads, slopes = [], [], [], []
    shape = np.asarray(pet.shape)
    for ray in RAYS:
        near=[]; usable=[]
        for step in (-2,-1,1,2):
            around = pts + step*ray
            loc = tuple(around.clip(0,shape-1).T)
            near.append(pet[loc].astype(np.float32))
            usable.append(np.all((around>=0)&(around<shape),1)&valid[loc])
        a,b,c,d = near
        linear = (b+c)*.5
        complete = usable[0]&usable[3]
        correction = np.clip((linear-(a+d)*.5)/3.,-2.,2.)
        estimate = linear + np.where(complete,correction,0.)
        w = (usable[1]&usable[2]).astype(np.float32)/(np.sum(ray**2)**1.5)
        pairs.append(estimate)
        weights.append(w)
        spreads.append(np.abs(b-c))
        slopes.append(np.abs(correction))
    estimates,weights,spread,slopes = (np.column_stack(v) for v in (pairs,weights,spreads,slopes))
    support = weights.sum(1)
    w = weights/support.clip(1e-8)[:,None]
    mean = (estimates*w).sum(1)
    sorted_ix = np.argsort(estimates,axis=1)
    cumul = np.take_along_axis(w,sorted_ix,axis=1).cumsum(1)
    values = np.take_along_axis(estimates,sorted_ix,axis=1)
    q = [values[np.arange(len(pts)),np.argmax(cumul>=v,axis=1)] for v in (.1,.25,.5,.75,.9)]
    center = np.where(support>0,.5*(mean+q[2]),prior)
    detail = np.column_stack((independent,center,support,mean,*q,(w*spread).sum(1),(w*slopes).sum(1),
                              *[np.where(weights[:,j]>0,estimates[:,j]-center,0.) for j in range(len(RAYS))])).astype(np.float32)
    return independent,detail,center


def skull(image,original):
    mask=(image[3]==91)&image[2]
    box=ndimage.find_objects(mask.astype(np.uint8),max_label=1)[0]
    if box is None:return None
    loc=np.flatnonzero(original['reconstructed']&mask.ravel()[original['indices']])
    if not len(loc):return None
    box=tuple(slice(max(0,b.start-18),min(n,b.stop+18)) for b,n in zip(box,mask.shape))
    view=tuple(a[box] for a in image)
    pts=np.column_stack(np.unravel_index(original['indices'][loc],mask.shape))-[b.start for b in box]
    return view,pts,loc


def face_features(view,pts,prior,guard):
    ct,pet,valid,atlas=view
    at=tuple(pts.T);shape=np.asarray(pet.shape)
    visible=valid&~BONE_LOOKUP[atlas]
    observed=np.where(visible,pet,0).astype(np.float32)
    independent=[prior,ct[at].clip(-400,1800)/1000.,guard[at],*((pts+.5)/shape).T]
    for sig in (1.,2.,4.):
        support=ndimage.gaussian_filter(visible.astype(np.float32),sig)[at]
        mean=ndimage.gaussian_filter(observed,sig)[at]/support.clip(1e-5)
        second=ndimage.gaussian_filter(observed*observed,sig)[at]/support.clip(1e-5)
        independent.extend((support,mean,np.sqrt(np.maximum(second-mean*mean,0.))))
    x=np.column_stack(independent).astype(np.float32)
    pairs=[];weights=[]
    for ray in RAYS:
        values=[];visible_steps=[]
        for step in (-2,-1,1,2):
            p=pts+step*ray;idx=tuple(p.clip(0,shape-1).T)
            values.append(pet[idx].astype(np.float32))
            visible_steps.append(np.all((p>=0)&(p<shape),axis=1)&valid[idx])
        a,b,c,d=values;mu=.5*(b+c)
        correction=np.where(visible_steps[0]&visible_steps[3],((mu-.5*(a+d))/3.).clip(-2.,2.),0.)
        pairs.append(mu+correction)
        weights.append((visible_steps[1]&visible_steps[2])/np.sum(ray*ray)**1.5)
    z=np.column_stack(pairs);w=np.column_stack(weights);n=w.sum(1)
    w=w/n.clip(1e-8)[:,None];mean=(w*z).sum(1)
    order=np.argsort(z,axis=1)
    qw=np.take_along_axis(w,order,1).cumsum(1)
    ranked=np.take_along_axis(z,order,1)
    quant=[ranked[np.arange(len(pts)),np.argmax(qw>=a,axis=1)] for a in (.1,.25,.5,.75,.9)]
    center=np.where(n>0,.5*(mean+quant[2]),prior)
    data=np.column_stack((x,center,n,mean,*quant,(w*np.abs(z-center[:,None])).sum(1))).astype(np.float32)
    return x,data,center


def remote_shift(pts,center,group,error):
    yz=pts[:,1:]-center[1:]
    sector=np.floor((np.arctan2(yz[:,0],yz[:,1])+np.pi)*4/np.pi).astype(int)%8
    radial=np.linalg.norm(yz,axis=1)
    shift=np.zeros(len(pts),np.float32)
    for kind in np.unique(group):
        members=group==kind
        levels={}
        for s in range(8):
            val=error[members&(sector==s)&(radial>=6)]
            if len(val)>=60:levels[s]=float(np.quantile(val,.99))
        for s in range(8):
            # Donors separated by at least a quarter revolution and at least 18 mm in-plane.
            other=[q for k,q in levels.items() if min((k-s)%8,(s-k)%8)>=2]
            if len(other)>=3:
                shift[members&(sector==s)]=np.clip(np.median(other),0.,1.5)
    return shift


def skull_predictor(skull_weights, brain_weights):
    upper, typical = skull_weights
    brain_upper, brain_typical = brain_weights

    def apply(image,original):
        sites=skull(image,original)
        if sites is None:return original
        view,pts,loc=sites;at=tuple(pts.T)
        guard,may,must=masks(view)
        prior=original['normal'][loc].astype(np.float32)
        in_brain=np.zeros(len(loc),bool)
        near=target_sites(image,original)
        cap=np.empty(len(loc),np.float32);free=cap.copy()
        if near is not None:
            bview,g,bpts,pos=near
            idx=np.searchsorted(loc,pos)
            np.testing.assert_array_equal(loc[idx],pos)
            in_brain[idx]=True
            x,details,initial=brain_features(bview,g,bpts,prior[idx])
            cap[idx]=prior[idx]+np.maximum(0.,brain_upper.predict(x))
            free[idx]=initial+brain_typical.predict(details)
        outside=~in_brain
        if outside.any():
            x,details,initial=face_features(view,pts[outside],prior[outside],guard)
            cap[outside]=prior[outside]+np.maximum(0.,upper.predict(x))
            free[outside]=initial+typical.predict(details)
        skull_center=np.mean(np.argwhere((view[3]==91)&view[2]),axis=0)
        shift=remote_shift(pts,skull_center,in_brain,view[1][at].astype(np.float32)-cap)
        values=np.minimum(free,cap+shift).clip(0,30)
        normal=original['normal'].copy()
        normal[loc]=project(values,may[at],must[at])
        return dict(original,normal=normal)
    return apply
