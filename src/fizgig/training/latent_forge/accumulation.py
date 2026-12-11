"""Exploratory acceptance policy for a bounded four-cycle head experiment."""
import math
from collections import defaultdict


def source_summary(cases):
    """Average draws within source, then weight every source equally."""
    groups=defaultdict(list)
    for case in cases:
        before,after=float(case["baseline"]),float(case["edited"])
        if not math.isfinite(before) or not math.isfinite(after) or before<0 or after<0:
            raise ValueError("invalid paired losses")
        groups[case["source"]].append((before,after))
    if not groups:
        raise ValueError("empty paired bank")
    rows=[]
    for key,values in sorted(groups.items()):
        before=sum(x[0] for x in values)/len(values)
        after=sum(x[1] for x in values)/len(values)
        rows.append(dict(source=key,draws=len(values),baseline=before,edited=after,
                         relative_gain=(before-after)/max(before,1e-30)))
    before=sum(x["baseline"] for x in rows)/len(rows)
    after=sum(x["edited"] for x in rows)/len(rows)
    return dict(baseline=before,edited=after,relative_gain=(before-after)/max(before,1e-30),
                positive_sources=sum(x["relative_gain"]>0 for x in rows),
                worst_source_gain=min(x["relative_gain"] for x in rows),sources=rows)


def provisional_gate(cases, *, min_gain=.0001, max_source_regression=.01):
    """Fixed descriptive development gate, not a statistical confidence test."""
    result=source_summary(cases)
    needed=math.ceil(len(result["sources"])*2/3)
    result["passed"]=(result["relative_gain"]>=min_gain
                      and result["positive_sources"]>=needed
                      and result["worst_source_gain"]>=-max_source_regression)
    result["required_positive_sources"]=needed
    return result


def next_radius(radius, predicted, actual, clipped):
    """Only selection feedback; never alter the confirmation gate."""
    if predicted<=1e-6 or actual<=0 or actual/predicted<.5:
        return max(.025,radius*.5)
    if clipped and actual/predicted>=.75:
        return min(.25,radius*1.25)
    return radius
