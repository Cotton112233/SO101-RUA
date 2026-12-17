"""Geometric checks in the wrist image, invoked only after the arm settles.
Pixel observations do not supply depth or certify contact.
"""
import cv2 as cv
import numpy as np


def tips(opening_pct):
    # Same empirical 640x480 inner-tip model as LiteVLA/red_start_heading.py.
    if not np.isfinite(opening_pct) or not 0 <= opening_pct <= 36.5:
        return None
    g=min(36.,opening_pct)
    return np.array([[311.,308.],[324.+8.14*g,316.-.31*g]])


def observe(frame, opening_pct, color="red", *, held=False, allow_edge=False):
    if frame.shape != (480,640,3):
        raise ValueError("Expected 640 x 480 BGR")
    h,s,v=cv.split(cv.cvtColor(frame,cv.COLOR_BGR2HSV))
    mask={"red":((h<11)|(h>169))&(s>105)&(v>65),
          "green":(h>=35)&(h<=92)&(s>50)&(v>12),
          "blue":(h>=95)&(h<=135)&(s>45)&(v>18)}[color]
    if color=="green":
        b,g,r=cv.split(frame.astype(np.int16))
        mask &= (g-np.maximum(b,r)>=10)
    if held and color=="red":
        # After contact the white jaw reflects a connected, faint red patch.
        # Measure the strong core only for the held-object diagnostic.
        b,g,r=cv.split(frame.astype(np.int16))
        mask &= (r-np.maximum(b,g)>=55)&(s>=155)
    bw=cv.morphologyEx(mask.astype('uint8'),cv.MORPH_CLOSE,np.ones((9,9),np.uint8))
    bw=cv.morphologyEx(bw,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours=cv.findContours(bw,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    items=[]
    for c in contours:
        area=cv.contourArea(c)
        if not 800<area<65000:
            continue
        x,y,w,height=cv.boundingRect(c)
        on_edge=x<3 or y<3 or x+w>637 or y+height>477
        min_fill=.21 if color=="green" else .34
        if on_edge:
            if not allow_edge or area<1200:
                continue
            if not .25<w/height<3.5 or area/(w*height)<min(.30,min_fill):
                continue
        else:
            if not .38<w/height<2.4 or area/(w*height)<min_fill:
                continue
        if color=="red":
            # Brown tape can form a large red-hue component near the right jaw.
            # Keep shaded red faces, but require a saturated red core in this
            # component, independent of where the block appears in the image.
            roi=np.zeros((height,w),np.uint8)
            cv.drawContours(roi,[c-[x,y]],-1,1,-1)
            valid=(roi>0)&(bw[y:y+height,x:x+w]>0)
            b,g,r=cv.split(frame[y:y+height,x:x+w].astype(np.int16))
            core=(r-np.maximum(b,g)>=55)&(s[y:y+height,x:x+w]>=155)
            if np.count_nonzero(valid&core)<.3*np.count_nonzero(valid):
                continue
        m=cv.moments(c)
        items.append((c,dict(uv=[m['m10']/area,m['m01']/area],area=area,box=[x,y,w,height],on_edge=on_edge)))
    projected=tips(opening_pct)
    if not items:
        return {"state":"unknown"}
    if len(items)>1:
        items.sort(key=lambda it: it[1]["area"], reverse=True)
        # Keep dominant block contour if secondary fragment is small reflection/shadow (< 30% of main area)
        if items[0][1]["area"] >= 3.2 * items[1][1]["area"]:
            items=[items[0]]
        else:
            return {"state":"ambiguous"}
    contour,result=items[0]
    result["state"]="edge_visible" if result.pop("on_edge",False) else "visible"
    if projected is None or result["state"]=="edge_visible":
        return result
    a,b=projected
    axis=(b-a)/np.linalg.norm(b-a)
    normal=np.array([-axis[1],axis[0]])
    pts=contour[:,0,:]-(a+b)/2
    result.update(tips=projected.tolist(),offset_px=((np.array(result["uv"])-(a+b)/2)@np.stack([axis,normal]).T).tolist())
    if opening_pct<12:
        return result
    # Only consider a contour that crosses the contact band. A high view
    # may see the entire object without any overlap with the current gap.
    lo,hi=np.min(pts@normal),np.max(pts@normal)
    if lo>=-8 or hi<=8:
        return result
    mask=np.zeros_like(bw)
    cv.drawContours(mask,[contour],-1,1,-1)
    y,x=np.nonzero(mask)
    rel=np.column_stack([x,y])-(a+b)/2
    along=(rel@axis)[abs(rel@normal)<=38]
    if len(along)<250:return result
    l,r=np.quantile(along,[.05,.95])
    gap=np.linalg.norm(b-a)
    result.update(band_limits_px=[float(l),float(r)],gap_px=float(gap))
    margin_px=24.0 if held else 12.0
    if held:
        in_gap = (l < 0 < r) and (l >= -gap / 2 - margin_px) and (r <= gap / 2 + margin_px)
    else:
        # Single-moving-jaw open state: block sits closer to fixed jaw (left, -gap/2) so closing moving jaw
        # meets it with minimal push; require contour strictly inside jaw span and overlapping grasp zone.
        in_gap = (
            (l >= -gap / 2 - margin_px)
            and (r <= gap / 2 + margin_px)
            and (r - l >= 45.0)
            and (l < 0.25 * gap)
            and (r > -0.35 * gap)
        )
    result["state"]="between" if in_gap else "offset"
    return result


def summarize(hits):
    valid=[h for h in hits if "uv" in h]
    if len(valid)<max(4,.7*len(hits)):
        return {"state":"unknown","count":len(valid)}
    uv=np.array([h["uv"] for h in valid])
    med=np.median(uv,axis=0)
    err=np.linalg.norm(uv-med,axis=1)
    if np.quantile(err,.9)>5:
        return {"state":"unstable","count":len(valid)}
    res=valid[int(np.argmin(err))].copy()
    res["count"]=len(valid)
    res["uv"]=med.tolist()
    if sum(h["state"]==res["state"] for h in valid)<.8*len(valid):
        res["state"]="unstable"
    return res


def same_carried_contour(before, after):
    """A held contour stays fixed in the wrist view while the arm rises."""
    if any((hit or {}).get("count", 0) < 4 or "uv" not in hit
           or hit.get("state") not in ("visible", "offset", "between") for hit in (before, after)):
        return False
    return bool(np.linalg.norm(np.subtract(before["uv"], after["uv"])) <= 22.0
                and .65 <= after["area"] / before["area"] <= 1.55)


def overlay(image, hit, opening):
    frame=image.copy()
    proj=tips(opening)
    if proj is not None:
        a,b=np.rint(proj).astype(int)
        cv.line(frame,tuple(a),tuple(b),(250,210,40),2)
        for p in (a,b):
            cv.circle(frame,tuple(p),5,(250,210,40),2)
    if "box" in hit:
        x,y,w,h=hit["box"]
        cv.rectangle(frame,(x,y),(x+w,y+h),(40,230,80),2)
        cv.circle(frame,tuple(np.rint(hit["uv"]).astype(int)),4,(0,240,255),-1)
    cv.putText(frame,"Wrist / "+hit["state"],(14,29),cv.FONT_HERSHEY_SIMPLEX,.7,(10,235,210),2)
    return frame


def terminal_check(cap,read_obs6,color,folder):
    """Only called at the stationary, open, pre-close waypoint."""
    folder.mkdir(parents=True,exist_ok=True)
    for _ in range(6):
        if not cap.read()[0]:
            return {"state":"unknown","reason":"flush"}
    hits=[]
    observations=[]
    for i in range(10):
        ok,im=cap.read()
        if not ok or im is None:
            return {"state":"unknown","reason":"missing_frame"}
        q=np.asarray(read_obs6(),float)
        observations.append(q)
        hits.append(observe(im,q[5],color))
        cv.imwrite(str(folder/f"preclose_{i:02d}.png"),im)
    summary=summarize(hits)
    span=np.ptp(observations,axis=0)
    if not np.isfinite(observations).all() or np.max(span[:5])>.8 or span[5]>1.5:
        summary={"state":"unstable"}
    summary["opening_pct"]=float(np.median(np.array(observations)[:,5]))
    cv.imwrite(str(folder/"preclose_check.png"),overlay(im,summary,summary["opening_pct"]))
    return summary


def evaluate_bbox(bbox, opening_pct, *, held=False, allow_edge=False, source="florence2"):
    """Evaluate a semantic detector bounding box [x1, y1, x2, y2] against calibrated jaw tips."""
    if bbox is None or len(bbox) < 4:
        return {"state": "unknown", "source": source}
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    w, h = x2 - x1, y2 - y1
    area = w * h
    if w < 18.0 or h < 18.0 or not (800.0 < area < 95000.0):
        return {"state": "unknown", "source": source}
    on_edge = x1 < 3.0 or y1 < 3.0 or x2 > 637.0 or y2 > 477.0
    if on_edge and not allow_edge:
        # Close-range blocks at dz=0 can occasionally kiss the bottom border; allow bottom touch if well inside X span
        if x1 < 3.0 or x2 > 637.0 or y1 < 3.0:
            return {"state": "unknown", "source": source}
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    result = {
        "uv": [cx, cy],
        "area": round(area, 1),
        "box": [int(round(x1)), int(round(y1)), int(round(w)), int(round(h))],
        "state": "visible",
        "source": source,
    }
    projected = tips(opening_pct)
    if projected is None:
        return result
    a, b = projected
    mid = 0.5 * (a + b)
    axis = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-axis[1], axis[0]])
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float) - mid
    result["tips"] = projected.tolist()
    result["offset_px"] = ((np.array([cx, cy]) - mid) @ np.stack([axis, normal]).T).tolist()
    if opening_pct < 12.0:
        return result
    along = corners @ axis
    perp = corners @ normal
    if float(np.min(perp)) >= -8.0 or float(np.max(perp)) <= 8.0:
        return result
    l, r = float(np.min(along)), float(np.max(along))
    gap = float(np.linalg.norm(b - a))
    result.update(band_limits_px=[l, r], gap_px=gap)
    margin_px = 26.0 if held else 16.0
    if held:
        in_gap = (l < 0 < r) and (l >= -gap / 2 - margin_px) and (r <= gap / 2 + margin_px)
    else:
        in_gap = (
            (l >= -gap / 2 - margin_px)
            and (r <= gap / 2 + margin_px)
            and (r - l >= 45.0)
            and (l < 0.25 * gap)
            and (r > -0.35 * gap)
        )
    result["state"] = "between" if in_gap else "offset"
    return result


def observe_with_detector(frame, opening_pct, color="red", detector=None, *, label=None, held=False, allow_edge=False):
    """Apply the same calibrated jaw checks to either detector's wrist boxes."""
    source = getattr(detector, "source", "florence2_stereo").removesuffix("_stereo")
    if detector is None or frame is None or frame.shape != (480, 640, 3):
        return {"state": "unknown", "source": f"{source}_unavailable"}
    phrase = str(label or f"{color} cube").strip()
    try:
        if hasattr(detector, "detect_boxes"):
            bboxes = detector.detect_boxes(frame, phrase)
        else:
            task = "<CAPTION_TO_PHRASE_GROUNDING>"
            bboxes = detector.infer_image(frame, task, phrase).get("result", {}).get(task, {}).get("bboxes", [])
    except Exception:
        return {"state": "unknown", "source": f"{source}_error"}
    if not bboxes:
        return {"state": "unknown", "source": f"{source}_empty"}
    # Evaluate all returned boxes and prefer one cleanly inside the jaw span
    evaluated = [
        evaluate_bbox(bb, opening_pct, held=held, allow_edge=allow_edge, source=f"{source}_fallback")
        for bb in bboxes
    ]
    for ev in evaluated:
        if ev.get("state") == "between":
            ev["count"] = 6
            return ev
    for ev in evaluated:
        if ev.get("state") in ("visible", "offset"):
            ev["count"] = 6
            return ev
    return {"state": "unknown", "source": f"{source}_rejected"}


def observe_with_florence(frame, opening_pct, color="red", florence_client=None, **kwargs):
    return observe_with_detector(frame, opening_pct, color, florence_client, **kwargs)


def can_close(check, *, settled, tag_error_mm=None):
    # Unknown marker depth is expected near contact. An inconsistent fresh
    # stereo reading or an unverified jaw gap is grounds to abort this attempt.
    return bool(settled and check.get("state")=="between" and
                (tag_error_mm is None or 0<=tag_error_mm<=5.0))
