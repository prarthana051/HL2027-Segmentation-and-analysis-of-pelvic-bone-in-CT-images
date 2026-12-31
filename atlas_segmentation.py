import SimpleITK as sitk
import numpy as np
from utils import resample_image,create_registration_mask,clip_HU_values
from registration import est_lin_transf,est_nl_transf,apply_nl_transf
def majority_vote(moved_segs,labels=(2,4)):

    masks=[]
    for seg in moved_segs:
        masks.append(sitk.GetArrayFromImage(seg))
    result=np.zeros_like(masks[0])
    for label in labels:
        count=0
        for mask in masks:
            count=count+(mask==label)
        result[count>=2]=label
    voted_seg=sitk.GetImageFromArray(result)
    voted_seg.CopyInformation(moved_segs[0])
    return voted_seg


def seg_atlas(im,atlas_ct_list,atlas_seg_list):
    fixed_resampled=resample_image(im,new_spacing=[2.0,2.0,2.0])
    fixed_mask=create_registration_mask(fixed_resampled)
    fixed_scan=clip_HU_values(fixed_resampled)
    moved_segs = []
    for ct,seg in zip(atlas_ct_list,atlas_seg_list):
        moving_resampled=resample_image(ct,new_spacing=[2.0,2.0,2.0])
        moving_mask=create_registration_mask(moving_resampled)
        moving_scan=clip_HU_values(moving_resampled)
        lin=est_lin_transf(fixed_scan,moving_scan,fixed_mask,moving_mask,transform="Affine",metric="Correlation")
        nl=est_nl_transf(fixed_scan,moving_scan,fixed_mask,moving_mask,lin)
        moved_seg=apply_nl_transf(fixed_scan,seg,nl,is_mask=True)
        moved_segs.append(moved_seg)
    return majority_vote(moved_segs)
