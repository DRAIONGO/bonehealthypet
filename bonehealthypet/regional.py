"""Regional predictor for bone next to the brain and the bladder."""

import numpy as np
from scipy import ndimage as ndi
from scipy import ndimage
import torch

from bonehealthypet.anatomy import BONE_LOOKUP, ORGANS, bounds, masks, project
from bonehealthypet.unet import estimate


SHAPE_FEATURES = 8


def visible_features(ct, pet, valid, atlas, hidden, points, organ, triggered):
    at = tuple(points.T)
    if not np.all(hidden[at]) or np.any(~valid[at]):
        raise ValueError('An estimation point is visible or invalid')
    seen = valid & ~hidden
    image = np.where(seen, pet, 0).astype(np.float32)
    tissue = (atlas == organ) & valid
    known_tissue = tissue & seen
    if not seen.any() or not known_tissue.any():
        return None, None
    distance = ndi.distance_transform_edt(~tissue)
    keep = np.flatnonzero(distance[at] <= 12)
    if not len(keep):
        return None, None
    pts = points[keep]
    at = tuple(pts.T)
    def nearest(mask):
        d, index = ndi.distance_transform_edt(~mask, return_indices=True)
        neighbor = tuple(axis[at] for axis in index)
        return d[at], image[neighbor], (index[(slice(None), *at)].T - pts).T
    nearest_dist, organ_suv, direction = nearest(known_tissue)
    any_dist, any_value, _ = nearest(seen)
    cols = [np.full(len(pts), organ), np.full(len(pts), triggered), ct[at], atlas[at], distance[at],
            nearest_dist, organ_suv, *direction, any_dist, any_value]
    for q in np.percentile(image[known_tissue], [25, 50, 80]):
        cols.append(np.full(len(pts), q))
    # One-dimensional rays record asymmetry around the guarded region without sampling inside it.
    for axis in range(3):
        for sign in (-1, 1):
            for start, stop in ((1, 4), (4, 8), (8, 14)):
                total = np.zeros(len(pts), np.float32)
                count = np.zeros(len(pts), np.float32)
                for step in range(start, stop):
                    axis_point = pts[:, axis] + sign*step
                    ok = (axis_point >= 0) & (axis_point < image.shape[axis])
                    loc = list(at)
                    loc[axis] = np.clip(axis_point, 0, image.shape[axis]-1)
                    obs = seen[tuple(loc)] & ok
                    total += np.where(obs, image[tuple(loc)], 0)
                    count += obs
                cols.extend([total / np.maximum(count, 1), count/(stop-start)])
    for scale in (1.5, 3.5):
        for support in (seen, known_tissue):
            weight = ndi.gaussian_filter(support.astype(np.float32), scale, mode='constant')[at]
            average = ndi.gaussian_filter(image*support, scale, mode='constant')[at] / np.maximum(weight, 1e-5)
            cols.extend([weight, average])
    if triggered:
        bone = BONE_LOOKUP[atlas] & valid
        possible, required = bounds(hidden, bone, valid)
        cols.extend([possible[at], required[at], ndi.distance_transform_edt(~possible)[at] if possible.any() else np.full(len(pts), 99),
                     ndi.distance_transform_edt(possible)[at]])
        for scale in (1., 2.5):
            for grid in (possible, required):
                cols.append(ndi.gaussian_filter(grid.astype(np.float32), scale, mode='constant')[at])
    else:
        cols.extend([np.zeros(len(pts))]*SHAPE_FEATURES)
    x = np.column_stack(cols).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite masked-context feature')
    return keep, x


def descriptors(ct, pet, valid, atlas, hidden, ix, triggered, rng=None):
    records = []
    for organ, codes, cap in ORGANS:
        eligible = np.flatnonzero(np.isin(atlas.ravel()[ix], codes))
        if rng is not None and len(eligible) > cap:
            eligible = np.sort(rng.choice(eligible, cap, replace=False))
        if not len(eligible):
            continue
        pts = np.stack(np.unravel_index(ix[eligible], pet.shape), axis=1)
        # Include the complete local organ for its visible uptake distribution.
        organ_box = ndi.find_objects(((atlas == organ) & valid).view(np.uint8), max_label=1)[0]
        if organ_box is None:
            continue
        if organ == 21:
            near = np.all((pts >= np.array([s.start for s in organ_box])-12) & (pts < np.array([s.stop for s in organ_box])+12), axis=1)
            eligible, pts = eligible[near], pts[near]
            if not len(eligible):
                continue
        lo = np.maximum(0, np.minimum(pts.min(0)-16, [s.start for s in organ_box]))
        hi = np.minimum(pet.shape, np.maximum(pts.max(0)+17, [s.stop for s in organ_box]))
        box = tuple(slice(a,b) for a,b in zip(lo,hi))
        which, x = visible_features(ct[box],pet[box],valid[box],atlas[box],hidden[box],pts-lo,organ,triggered)
        if x is not None:
            records.append((eligible[which], x))
    return records


MODES = ('halo','organ','nonbone')
AXES = np.array([a for a in np.ndindex(3,3,3) if tuple(i-1 for i in a)>(0,0,0)])-1


def sites(image, mask, rng=None, allowed=None):
    _,_,valid,atlas = image
    for organ,codes,cap in ORGANS:
        tissue = (atlas==organ)&valid
        bbox = ndi.find_objects(tissue.view(np.uint8),max_label=1)[0]
        if bbox is None:
            continue
        lo = np.maximum(0,[b.start-22 for b in bbox])
        hi = np.minimum(valid.shape,[b.stop+22 for b in bbox])
        box = tuple(slice(a,b) for a,b in zip(lo,hi))
        distance = ndi.distance_transform_edt(~tissue[box])
        target = mask[box]&valid[box]&np.isin(atlas[box],codes)&(distance<=12)
        if allowed is not None:
            target &= allowed[box]
        points = np.argwhere(target)
        if rng is not None and len(points)>cap:
            points = points[np.sort(rng.choice(len(points),cap,replace=False))]
        if len(points):
            yield organ,box,points,lo,distance[tuple(points.T)].astype(np.float32)


def describe(image, geom, site, modes=MODES):
    ct,pet,valid,atlas = image
    guard,possible,necessary = geom
    organ,box,p,lo,dist = site
    idx = tuple(p.T)
    # Padding ensures lines terminate as unobserved at both FOV and cropped-volume boundaries.
    pv = np.pad(pet[box].astype(np.float32),8)
    ct_here = ct[box]
    bone = BONE_LOOKUP[atlas[box]]
    v = valid[box]
    tissue = atlas[box]==organ
    mask = guard[box]
    at = np.ravel_multi_index((p+8).T,pv.shape)
    step = AXES@np.array([pv.shape[1]*pv.shape[2],pv.shape[2],1])
    base = [np.full(len(p),organ),atlas[box][idx],ct_here[idx],dist,possible[box][idx],necessary[box][idx],
            *((p+lo)/np.asarray(pet.shape)).T]
    # The geometry and the supervised bone input hole are identical across all arms.
    for binary in (mask,possible[box],necessary[box],bone,tissue):
        for sigma in (1.,2.):
            base.append(ndi.gaussian_filter(binary.astype(np.float32),sigma)[idx])
    result = []
    for mode in modes:
        visible = v & (~mask if mode=='halo' else (~mask | tissue) if mode=='organ' else (~mask | ~bone))
        view = np.pad(visible,8).ravel()
        if np.any(visible & mask & bone):
            raise ValueError('Target bone SUV is observable')
        data = np.where(visible, pet[box], 0.).astype(np.float32)
        feat = list(base)
        for sigma in (.7,1.3,2.3):
            w = ndi.gaussian_filter(visible.astype(np.float32),sigma,mode='constant')[idx]
            mu = ndi.gaussian_filter(data,sigma,mode='constant')[idx]/np.maximum(w,1e-6)
            v2 = ndi.gaussian_filter(data*data,sigma,mode='constant')[idx]/np.maximum(w,1e-6)
            feat.extend((w,mu,np.sqrt(np.maximum(v2-mu*mu,0))))
        sizes,values,far_step,far_value = [],[],[],[]
        for sign in (-1,1):
            shape = (len(p),len(step))
            first = np.zeros(shape,np.int8)
            second = np.zeros_like(first)
            val = np.zeros(shape,np.float32)
            far = np.zeros_like(val)
            for k in range(1,9):
                loc = at[:,None]+(k*sign)*step
                seen = view[loc]
                s2 = seen & (first>0) & (second==0)
                s1 = seen & (first==0)
                second[s2] = k
                far[s2] = pv.ravel()[loc[s2]]
                first[s1] = k
                val[s1] = pv.ravel()[loc[s1]]
            sizes.append(first.astype(np.float32))
            values.append(val)
            far_step.append(second.astype(np.float32))
            far_value.append(far)
        a,b = sizes
        left,right = values
        span = a+b
        opposed = (a>0)&(b>0)
        t = a/np.maximum(span,1)
        linear = (1-t)*left+t*right
        # Derivatives measured farther outside the gap distinguish a smooth gradient from a peak.
        dl = (left-far_value[0])/np.maximum(far_step[0]-a,1)
        dr = (far_value[1]-right)/np.maximum(far_step[1]-b,1)
        dl = np.where(far_step[0]>a,dl,0)
        dr = np.where(far_step[1]>b,dr,0)
        cubic = ((1+2*t)*(1-t)**2*left + t*(1-t)**2*span*dl
                 +t*t*(3-2*t)*right - t*t*(1-t)*span*dr).clip(0,40)
        norm = np.linalg.norm(AXES,axis=1)
        weight = opposed/np.maximum(span*norm,1)**2
        den = np.maximum(weight.sum(1),1e-8)
        shortest = np.argsort(np.where(opposed,span*norm,1000.),axis=1,kind='stable')
        feat.extend((opposed.sum(1),weight.sum(1)))
        for field in (linear,cubic,np.abs(left-right)):
            feat.append((field*weight).sum(1)/den)
        for j in range(3):
            axis = shortest[:,j]
            rr = np.arange(len(p))
            ok = opposed[rr,axis]
            for field in (a,b,left,right,linear,cubic,dl,dr):
                feat.append(np.where(ok,field[rr,axis],0))
        # Preserve each anatomically oriented line so a lateral skull surface need not share a through-plane response.
        for j in range(len(AXES)):
            feat.extend((a[:,j],b[:,j],left[:,j],right[:,j]))
        x = np.column_stack(feat).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError('Invalid contact features')
        result.append(x)
    return result


def midpoint(low,high):
    if low.shape!=high.shape or not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValueError('Invalid pair of healthy reference fields')
    return (low.astype(np.float32)+high.astype(np.float32))*.5


def interface_zone(atlas,valid):
    region=np.zeros(atlas.shape,bool)
    for organ,codes,_ in ORGANS:
        organ_area=(atlas==organ)&valid
        bbox=ndimage.find_objects(organ_area.astype(np.uint8),max_label=1)[0]
        if bbox is None:continue
        box=tuple(slice(max(q.start-12,0),min(q.stop+12,n)) for q,n in zip(bbox,atlas.shape))
        dist=ndimage.distance_transform_edt(~organ_area[box])
        region[box]|=np.isin(atlas[box],codes)&valid[box]&(dist<=12)
    return region


def compose(zone,left,right):
    li,lv=left;ri,rv=right
    use1=~zone.ravel()[li];use2=zone.ravel()[ri]
    ix=np.concatenate((li[use1],ri[use2]));values=np.concatenate((lv[use1],rv[use2])).astype(np.float32)
    order=np.argsort(ix,kind='stable');ix=ix[order]
    if np.any(np.diff(ix)<=0):raise ValueError('Incorrect region assignment')
    return ix,values[order]


class RegionalPredictor:
    def __init__(self, device, baseline, scaled, geometry, trees):
        self.device = torch.device(device)
        self.baseline = baseline
        self.scaled = scaled
        self.geometry = geometry
        self.trees = trees

    def __call__(self,case,image):
        ct,pet,valid,atlas = image
        bone = BONE_LOOKUP[atlas] & valid
        guard,may,must = masks(image)
        ix = np.flatnonzero(bone & guard).astype(np.int32)
        baseline = estimate(self.baseline,self.device,pet,ct,valid,bone,valid & ~guard,ix) if len(ix) else np.empty(0,np.float16)
        zone = interface_zone(atlas,valid).ravel()[ix]
        local = np.full(len(ix),np.nan,np.float32)
        for selected,x in descriptors(ct,pet,valid,atlas,guard,ix,True):
            local[selected] = np.expm1(self.geometry.predict(x)).clip(0,30)
        missing = zone & ~np.isfinite(local)
        if missing.any():
            whole = self.scaled.whole(case,image,2.5)
            if not np.array_equal(whole['indices'],ix):
                raise ValueError('Scaled U-Net did not reproduce the guarded support')
            local[missing] = whole['normal'][missing]
        prior = baseline.astype(np.float32)
        prior[zone] = project(local[zone],may.ravel()[ix[zone]],must.ravel()[ix[zone]])
        result = prior.copy()
        for site in sites(image,guard):
            _,_,pts,lo,_ = site
            flat = np.ravel_multi_index((pts+lo).T,pet.shape)
            pos = np.searchsorted(ix,flat)
            if not np.array_equal(ix[pos],flat) or not zone[pos].all():
                raise ValueError('Incorrect regional composition support')
            x, = describe(image,(guard,may,must),site,('nonbone',))
            fields = [project(.15*prior[pos]+.85*t.predict(x).astype(np.float32).clip(0,30),
                              may.ravel()[flat],must.ravel()[flat]) for t in self.trees]
            result[pos] = midpoint(*fields)
        if not np.isfinite(result).all():
            raise ValueError('Invalid reconstructed target SUV')
        return ix,(baseline,result)
