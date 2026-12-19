"""Fusion of the higher and the lower estimate into the expected map."""

import numpy as np
from scipy import ndimage

from bonehealthypet.anatomy import BONE_LOOKUP, REGIONS


DIRECTIONS=np.array([d for d in np.ndindex(3,3,3) if d!=(1,1,1)],dtype=float)-1
DIRECTIONS/=np.linalg.norm(DIRECTIONS,axis=1)[:,None]
SHELLS=[np.rint(DIRECTIONS*r).astype(int) for r in (3,6,10)]


def context(image):
    ct,pet,valid,named=image
    boxes=ndimage.find_objects(named,max_label=255)
    origins=np.zeros((256,3),int)
    spans=np.ones((256,3),int)
    for code,box in enumerate(boxes,1):
        if box is not None:
            origins[code]=[s.start for s in box]
            spans[code]=[s.stop-s.start for s in box]
    # These are robust scan descriptors, distinct from the clinical spherical reference VOIs.
    refs=[]
    for code in (5,52):
        box=boxes[code-1]
        values=[] if box is None else pet[box][(named[box]==code)&valid[box]]
        refs.extend([float(np.median(values)) if len(values) else 0.,float(len(values)>0)])
    return origins,spans,refs


def summaries(values,mask):
    count=mask.sum(1)
    ordered=np.sort(np.where(mask,values,np.inf),axis=1)
    which=np.arange(len(mask))
    out=[count/mask.shape[1]]
    for p in (.25,.5,.85):
        position=(np.maximum(count-1,0)*p).astype(int)
        out.append(np.where(count,ordered[which,position],0.))
    return out


def features(image,position,parent,prepared):
    ct,pet,valid,named=image
    origins,spans,refs=prepared
    code=named.ravel()[position]
    if not np.all(BONE_LOOKUP[code]&valid.ravel()[position]):
        raise ValueError('Requested correction outside a valid CT bone')
    xyz=np.column_stack(np.unravel_index(position,pet.shape))
    rel=(xyz-origins[code]+.5)/spans[code]
    group=np.eye(5,dtype=np.float32)[REGIONS[code]]
    cols=[parent,ct.ravel()[position].astype(np.float32)/500.,code/100.,group,rel,
          np.broadcast_to(refs,(len(code),len(refs)))]
    for offsets in SHELLS:
        q=xyz[:,None,:]+offsets[None,:,:]
        good=np.all((q>=0)&(q<pet.shape),axis=-1)
        q=np.minimum(np.maximum(q,0),np.array(pet.shape)-1)
        at=tuple(q.transpose(2,0,1))
        good&=valid[at]
        labels=named[at]
        values=pet[at].astype(np.float32)
        cols.extend(summaries(values,good&(labels==code[:,None])))
        cols.extend(summaries(values,good&~BONE_LOOKUP[labels]))
        organ=good&((labels==90)|(labels==21))
        cols.extend(summaries(values,organ))
    x=np.column_stack(cols).astype(np.float32)
    if not np.isfinite(x).all():raise ValueError('Nonfinite distant PET features')
    return x


def select(source, points, measured):
    ix = source['indices']
    if len(ix) and np.any(np.diff(ix)<=0):
        raise ValueError('Reference field has nonunique or unordered points')
    val = measured.ravel()[points].astype(np.float32)
    loc, target, orig = np.intersect1d(points, ix, assume_unique=True, return_indices=True)
    actual = source.get('reconstructed')
    if actual is not None:
        active = actual[orig]
        target, orig = target[active], orig[active]
    support = np.zeros(len(points),bool)
    support[target] = True
    val[target] = source['normal'][orig]
    return val, support


def corrected(image, source, blind, model, context):
    ix = source['indices'][source['reconstructed']]
    a = source['normal'][source['reconstructed']].astype(np.float32)
    b, both = select(blind,ix,image[1])
    gap = np.where(both,np.maximum(a-b,0.),0.)
    corrected = a.copy()
    moving = np.flatnonzero(gap>0)
    for start in range(0,len(moving),8192):
        take = moving[start:start+8192]
        x = np.column_stack((features(image,ix[take],a[take],context),gap[take]))
        corrected[take] -= model.predict(x).clip(0,1)*gap[take]
    if not np.all(np.isfinite(corrected)) or np.any(corrected<0) or np.any(corrected>a):
        raise ValueError('Invalid convex combination of normal SUVs')
    result = source['normal'].copy()
    result[source['reconstructed']] = corrected
    return dict(source,normal=result)
